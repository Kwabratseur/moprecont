"""What if: a copy of a house lives a number of days at full speed, with something changed.

The copy starts from a real house (``bench.real_house``: the last days HeatMind saw, and what it expects of the
coming week) or from a house of the app. It goes on from now, or lives the past days again. The building is the
model HeatMind learned plus what that model cannot explain: the heat, per room and quarter, that was needed to
follow the measured temperatures. So the copy as it is does what the real house did, and a change shows what that
change does.

``trust`` says how far to believe it: the copy runs a day freely from several moments in the past, knowing only
what was known at that moment, and is laid next to what was measured.

One process does one run; the server starts several of them next to each other.
"""
import argparse
import copy
import json
import os
import sys
import threading
import time

import numpy as np

from bench import engines
if __name__ == "__main__" or os.environ.get(engines.VARIABLE):
    engines.from_environment()                # another version of the controller, before anything of it is loaded
import moprecont  # noqa: E402
from bench import houses, local_house as L, real_house, replay as R, weather  # noqa: E402
from bench.scenarios import list_scenarios  # noqa: E402
from moprecont.core import mpc_core as mc  # noqa: E402

STEP, DAY = real_house.STEP, real_house.DAY
SETTLE = 24                              # quarters the copy needs to find the heat in floors and walls
MAX_DAYS = {"ahead": real_house.AHEAD, "back": 30, "free": 30}
FIELDS = set(houses.LIMITS) | {"type"}
CONTRACTS = ("same", "fixed", "day_night", "dynamic")
TAX, MARKUP = 1.21, .11                  # of a Dutch dynamic contract, as the simulated house pays it
CLOUDY = .45                             # of a clear sky, when nothing tells what the sun does


class WhatIfError(ValueError):
    pass


def number(raw, key, lo, hi, default=None):
    value = raw.get(key, default)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise WhatIfError(f"{key} must be a number from {lo:g} to {hi:g}")
    return float(value)


# ------------------------------------------------------------------ what can change
def check_change(raw):
    """The change of a run, complete and checked: {house, controls, wish_k, contract, engine}."""
    if not isinstance(raw, dict) or set(raw) - {"house", "controls", "wish_k", "contract", "engine"}:
        raise WhatIfError("unknown change")
    engine = raw.get("engine")
    if engine is not None and (not isinstance(engine, str) or not engines.OWN.fullmatch(engine)):
        raise WhatIfError("unknown version of the controller")
    fields, controls, deal = raw.get("house") or {}, raw.get("controls") or {}, raw.get("contract") or {"kind": "same"}
    if not isinstance(fields, dict) or set(fields) - FIELDS:
        raise WhatIfError("this cannot change in a house")
    if not isinstance(controls, dict) or not isinstance(deal, dict) or deal.get("kind", "same") not in CONTRACTS:
        raise WhatIfError("unknown contract")
    apply_settings(copy.deepcopy({**L.CONTROLS, **L.HOT_WATER}), controls)
    out = {"house": dict(fields), "controls": dict(controls), "wish_k": number(raw, "wish_k", -5, 5, 0.0), "contract": {"kind": deal.get("kind", "same")}}
    kind = out["contract"]["kind"]
    for key, needed in {"buy": kind in ("fixed", "day_night"), "low": kind == "day_night", "sell": kind in ("fixed", "day_night")}.items():
        if needed:
            out["contract"][key] = number(deal, key, -1, 2)
    if not isinstance(deal.get("net", False), bool):
        raise WhatIfError("net must be true or false")
    if deal.get("net"):
        out["contract"]["net"] = True
    if engine:
        out["engine"] = engine
    return out


def apply_settings(controls, values):
    """Put {entity: value} into the controls of a simulated house."""
    for entity, value in values.items():
        kind = entity.split(".")[0]
        service, key = {"select": ("select_option", "option"), "number": ("set_value", "value"), "time": ("set_value", "time")}.get(kind, (f"turn_{value}", "_"))
        try:
            L.apply_call(controls, kind, service, {"entity_id": entity, key: value})
        except L.CallError as exc:
            raise WhatIfError(str(exc)) from None


def changed_house(house, fields):
    """The house with something else in it, or better insulated."""
    kept = {k: v for k, v in fields.items() if k not in ("insulation", "type")}
    if kept.get("battery_kwh") and not house["battery_kwh"]:
        kept.setdefault("battery_kw", kept["battery_kwh"] / 2)
    if house["battery_kwh"] and kept.get("battery_kwh") and "battery_kw" not in kept:       # a larger battery has a larger inverter
        kept["battery_kw"] = round(min(house["battery_kw"] * kept["battery_kwh"] / house["battery_kwh"], houses.LIMITS["battery_kw"][1]), 1)
    house = houses.normalize({**house, **kept})
    if set(fields) - set(kept):
        house = houses.renovate(house, fields.get("insulation"), fields.get("type"))
    return house


def prices(t, buy, sell, deal):
    """What buying and delivering back costs under another contract, on the moments ``t``."""
    kind = deal["kind"]
    if kind == "fixed":
        buy, sell = np.full(len(t), deal["buy"]), np.full(len(t), deal["sell"])
    elif kind == "day_night":
        clock = [time.localtime(float(s)) for s in t]
        day = np.array([c.tm_wday < 5 and 7 <= c.tm_hour < 23 for c in clock])
        buy, sell = np.where(day, deal["buy"], deal["low"]), np.full(len(t), deal["sell"])
    elif kind == "dynamic":
        with open(os.path.join(R.BENCH_DATA, "nl_dayahead_weeks.json"), encoding="utf-8") as fh:
            weeks = json.load(fh)
        clock = [time.localtime(float(s)) for s in t]
        season = {12: "autumn", 1: "autumn", 2: "autumn"}                # the winter week in the file is one with extreme prices
        names = ("winter", "winter", "spring", "spring", "spring", "summer", "summer", "summer", "autumn", "autumn", "autumn", "winter")
        market = np.array([weeks[season.get(c.tm_mon, names[c.tm_mon - 1])][c.tm_wday * 24 + c.tm_hour] for c in clock], float)
        buy, sell = (market + MARKUP) * TAX, market
    return buy, buy.copy() if deal.get("net") else sell


# ------------------------------------------------------------------ the past of a real house
class Building(L.House):
    """The house as HeatMind learned it, without the few percent a made-up house differs from its model."""

    def __init__(self, eng, step_s):
        super().__init__(eng, step_s)
        g = self.p["g"]
        self.p, self.plant = copy.deepcopy(eng._p), copy.deepcopy(eng._plant)
        self.p["g"], self.sys = g, mc.build_system({**self.p, "g": g})
        self.extra = None

    def unexplained(self, i):
        return super().unexplained(i) if self.extra is None else self.extra[min(i, len(self.extra) - 1)]

    def quarter(self, x, extra, Y, i, wish, supply, plant=None):
        """One quarter with thermostats and water as they were: the result of ``mc.simulate``."""
        one = lambda v: np.array([float(v)])
        inp = {"T_o": one(Y["t_out"][i]), "T_att": one(Y["t_out"][i] + 5.0), "S": one(Y["window_sun"][i]),
               "I": one(min(Y["indoors"][i], 2000.0)), "Qv": one(self.home["vent_m3h"])}
        return mc.simulate(self.sys, self.p, plant or self.plant, x, extra, inp, wish[i][None, :], one(supply[i]))


class Past:
    """What happened in the real house, with the state of the building that belongs to it."""

    def __init__(self, doc):
        self.doc, self.now, self.house = doc, doc["now"], doc["house"]
        self.Y = series(doc, self.house, self.house)
        eng = R.ReplayEngine({**R.DATA}, house=self.house)
        self.b = Building(eng, STEP)
        self.names = self.b.room_names
        get = lambda name, key: np.array([np.nan if v is None else float(v) for v in doc["rooms"][name][key]], float)
        self.T = np.column_stack([get(n, "T") for n in self.names])
        self.set = np.column_stack([get(n, "sp") for n in self.b.zone_names])
        self.wish = np.column_stack([get(n, "wish") for n in self.b.zone_names])
        self.supply = np.full(self.now + 1, doc["supply_normal"]) if doc.get("supply") is None else np.asarray(doc["supply"], float)
        self.follow()

    def follow(self):
        """A Kalman filter forward and a smoother back, with the heat that came into every room beside the sun, the
        people and the ventilation. The heat pump's meter tells which part of that came from the radiators; the
        rest is what the model cannot explain. ``*_then``: with only what was measured before that moment."""
        est, nx, n = mc.Estimator(self.b.p), mc.NX, self.now + 1
        dry = {**self.b.plant, "UA": 0.0 * np.asarray(self.b.plant["UA"], float), "UA_p": np.zeros(mc.NZ - mc.NC)}
        est.init(self.T[0] if np.isfinite(self.T[0]).any() else np.nanmean(self.T[:DAY], axis=0))
        F, x, P = est.F, est.x, est.P
        xs, Ps, xp, Pp = [x], [P], [], []
        for i in range(n - 1):
            nxt = x.copy()
            nxt[:nx] = self.b.quarter(x[:nx], x[nx:], self.Y, i, self.set, self.supply, dry)["T"][-1]
            cov = F @ P @ F.T + est.Qn
            xp.append(nxt)
            Pp.append(cov)
            ok = np.isfinite(self.T[i + 1]) & np.asarray(mc.MEASURED, bool)
            x, P = nxt, cov
            if ok.any():
                H = est.H[ok]
                K = cov @ H.T @ np.linalg.inv(H @ cov @ H.T + est.R[np.ix_(ok, ok)])
                x, P = nxt + K @ (self.T[i + 1][ok] - H @ nxt), (np.eye(len(nxt)) - K @ H) @ cov
            xs.append(x)
            Ps.append(P)
        best = [xs[-1]]
        for i in range(n - 2, -1, -1):
            G = Ps[i] @ F.T @ np.linalg.pinv(Pp[i], hermitian=True)
            best.append(xs[i] + G @ (best[-1] - xp[i]))
        then, best = np.array(xs), np.array(best[::-1])
        self.x, self.x_then = best[:, :nx], then[:, :nx]
        self.radiators = self.from_radiators(self.x, best[:, nx:], ahead=True)
        self.extra = best[:, nx:] - self.radiators
        self.extra_then = then[:, nx:] - self.from_radiators(self.x_then, then[:, nx:], ahead=False)
        # where the thermostats really hold a room, while its radiator is warm
        gap = np.where(self.radiators[:, :mc.NC] > 50, self.set - self.x[:, :mc.NC], np.nan)[SETTLE:]
        usual = np.asarray(self.b.plant.get("th_offset") or [mc.THERMOSTAT_OFFSET] * mc.NC, float)
        enough = np.isfinite(gap).sum(axis=0) >= DAY // 3
        self.offset = np.array([float(np.clip(np.nanmedian(gap[:, z]), -1, 2)) if enough[z] else usual[z] for z in range(mc.NC)])

    def from_radiators(self, x, heat, ahead):
        """The part of ``heat`` (W per room) that the heating gave, for every quarter."""
        water = np.asarray(mc.water_temp(self.b.plant, self.supply, self.Y["t_out"][:self.now + 1]), float)
        room = np.clip(water[:, None] - x[:, :mc.NZ], 0, None) * np.concatenate([self.b.plant["UA"], mc.passive_ua(self.b.plant)])
        asked = np.clip(heat, 0, room)
        real = (self.doc.get("seen") or {}).get("heat_pump")
        real = np.array([np.nan if v is None else v for v in real], float) if real else None
        self.metered = real is not None and real_house.known(real) > .5
        if not self.metered:                                    # no meter: whatever the radiators could have given, they gave
            most = np.clip(self.b.plant["q_max"] / np.maximum(asked.sum(axis=1), 1.0), None, 1.0)
            return asked * most[:, None]
        cop = mc.cop(self.b.plant, water, self.Y["t_out"][:self.now + 1])
        given = np.clip((np.nan_to_num(real) - self.b.plant["standby"]) * cop - self.b.plant["q_loss"], 0, self.b.plant["q_max"])
        # radiators and floors stay warm between two runs of the heat pump
        wide = 8
        calm = np.array([given[max(0, i - wide):i + 1 + (wide if ahead else 0)].mean() for i in range(len(given))])
        total = np.maximum(asked.sum(axis=1), 1.0)
        share = np.where(asked.sum(axis=1, keepdims=True) > 50, asked / total[:, None], room / np.maximum(room.sum(axis=1, keepdims=True), 1.0))
        return share * calm[:, None]

    def usual(self, extra, at, n):
        """The unexplained heat of the ``n`` quarters after ``at``: that of the same quarter of the day, or without a
        whole day of past its mean."""
        seen = extra[min(SETTLE, at // 2):at]
        if len(seen) < DAY:
            return np.tile(seen.mean(axis=0) if len(seen) else np.zeros(extra.shape[1]), (n, 1))
        quarter = real_house.quarters(self.Y["t"][:at + n])
        days = np.column_stack([real_house.usual_day(col, quarter[at - len(seen):at]) for col in seen.T])
        return days[quarter[at:at + n]]

    def trust(self, every=16, hours=24):
        """Days the copy runs freely, next to what was measured: how many degrees it is off, and its heat pump."""
        n, wide = self.now + 1, hours * 4
        heated = [self.names.index(z) for z in self.b.zone_names]
        plant = {**self.b.plant, "th_offset": list(self.offset)}
        error, power = [], []
        for begin in range(2 * SETTLE, n - wide, every):
            x, extra = self.x_then[begin], self.usual(self.extra_then, begin, wide)
            T, P = [], []
            for i in range(wide):
                res = self.b.quarter(x, extra[i], self.Y, begin + i, self.set, self.supply, plant)
                x = res["T"][-1]
                T.append(x[:mc.NZ])
                P.append(float(res["P"][0]))
            error.append(np.array(T) - self.T[begin + 1:begin + 1 + wide])
            power.append((begin, np.array(P)))
        if not error:
            return None
        error = np.array(error)
        off = np.abs(error)
        rooms = {self.names[j]: round(float(np.nanmean(off[:, :, j])), 2) for j in range(len(self.names)) if np.isfinite(off[:, :, j]).any()}
        out = {"runs": len(error), "hours": hours, "off_k": round(float(np.nanmean(off[:, :, heated])), 2),
               "end_k": round(float(np.nanmean(off[:, -8:, heated])), 2), "worst_k": round(float(np.nanpercentile(off[:, :, heated], 95)), 2),
               "bias_k": round(float(np.nanmean(error[:, :, heated])), 2), "rooms": rooms}
        real = (self.doc.get("seen") or {}).get("heat_pump")
        if real:
            real = np.array([np.nan if v is None else v for v in real], float)
            both = [(np.nansum(real[b:b + wide]), p[np.isfinite(real[b:b + wide])].sum()) for b, p in power if real_house.known(real[b:b + wide]) > .8]
            if both:
                out["heat_pump_kwh"] = [round(float(np.mean([v[k] for v in both])) * STEP / 3.6e6, 2) for k in (0, 1)]       # measured, simulated
        return out


def series(doc, house, original):
    """The world around the copy, in the form the simulated house reads it."""
    s = {k: np.asarray(v, float) for k, v in doc["series"].items()}
    n = len(s["t_out"])
    t = doc["t0"] + STEP * np.arange(n, dtype=float)
    pv, windows = s["pv"], original["window_sun_w"] / (original["pv_kwp"] * 1000.0) if original["pv_kwp"] else 0.0
    if original["pv_kwp"]:
        panels = pv * house["pv_kwp"] / original["pv_kwp"]
    else:
        clock = [time.localtime(float(v)) for v in t]
        panels = house["pv_kwp"] * 850.0 * CLOUDY * houses.sun_curves([24.0 * (c.tm_yday - 1) + c.tm_hour + c.tm_min / 60 for c in clock])[0]
    zeros = lambda: np.zeros(n)
    return {"n": n, "t": t, "t_out": s["t_out"], "price": s["price"], "sell": s["sell"], "solar": panels, "window_sun": pv * windows,
            "base": s["base"] + s["water"], "indoors": s["base"], "ev": zeros(), "hp_off": np.zeros(n, bool), "hp_w": zeros(),
            "hp_out": np.full(n, 30.0), "ev_soc": np.full(n, .5), "bat_soc": np.full(n, .5), "bat_p": zeros(), "grid": zeros(),
            "co2": np.full(n, 600.0), "rh_delta": zeros(), "indoor_temp": np.full(n, 21.0), "indoor_rh": np.full(n, 50.0)}


# ------------------------------------------------------------------ the copy
class Copy(L.LocalHouse):
    """A simulated house that begins where the real one is, or was."""

    def __init__(self, past, change, begin, days, seed=1):
        doc = past.doc
        house = changed_house(doc["house"], change["house"]) if change["house"] else doc["house"]
        shown = house
        if not doc["house"]["pv_kwp"] and house["pv_kwp"]:
            house = {**house, "window_sun_w": 0.0}            # the sun through the windows is in the unexplained heat
        Y = series(doc, house, doc["house"])
        Y["price"], Y["sell"] = prices(Y["t"], Y["price"], Y["sell"], change["contract"])
        super().__init__(seed=seed, history=begin, house=house, start=doc["t0"], Y=Y, building=Building)
        self.shown, self.past, self.end = shown, past, begin + int(round(days * DAY))
        if self.end + 4 > Y["n"]:
            raise WhatIfError("this is further than the real house was seen or expected")
        apply_settings(self.controls, {k: v for k, v in {**doc.get("controls", {}), **change["controls"]}.items() if k in self.controls})
        self.wish = past.wish + change["wish_k"]
        self.goals["hp_supply"] = doc["supply_normal"]
        self.thermal.extra = np.vstack([past.extra[:past.now], past.usual(past.extra, past.now, Y["n"] - past.now)])
        soc = doc.get("soc") or {}
        self.mpc.soc, self.mpc.ev = soc.get("battery", 55.0) / 100.0, soc.get("car", 55.0) / 100.0
        def there(key, otherwise):                            # how full it was at the start
            near = [v for v in ((doc.get("seen") or {}).get(key) or [])[max(0, begin - 8):begin + 1] if v is not None]
            return near[-1] / 100.0 if near else otherwise
        # In the past the car drove what its battery meter says; after that it leaves at the usual hours of the simulation.
        car = np.array([np.nan if v is None else v for v in (doc.get("seen") or {}).get("car_soc") or []], float)
        self.car = np.diff(real_house.fill(car)) / 100.0 if len(car) and real_house.known(car) > .5 else None
        if self.car is not None and len(self.car) >= 5 * DAY:
            self.trips[:] = -self.car[self.car < 0].sum() * house["car_kwh"] * DAY / len(self.car)
        self.full = (float(np.clip(there("battery_soc", self.mpc.soc), L.BAT_MIN, 1.0)), float(np.clip(there("car_soc", self.mpc.ev), .05, 1.0)))

    def _states(self):
        self.goals["setpoints"] = {z: float(v) for z, v in zip(self.thermal.zone_names, self.wish[min(self.k, len(self.wish) - 1)])}
        super()._states()
        self.eng.table["sensor.internal_heat_input"].state = f"{self.Y['indoors'][self.k]:.0f}"

    def car_home(self, k=None):
        k = self.k if k is None else k
        if self.car is None or k >= len(self.car) or not self.house["car_kwh"]:
            return super().car_home(k)
        return bool(self.car[k] > 0 or self.car[k] == 0 and super().car_home(k))              # a fuller battery is a car at home, an emptier one is on the road

    def driven(self, k, home):
        return super().driven(k, home) if self.car is None or k >= len(self.car) else max(0.0, -float(self.car[k]))

    def here(self):
        """Put the rooms on the temperatures of this moment in the real house."""
        self.thermal.x = {kind: self.past.x[min(self.k, self.past.now)].copy() for kind in ("base", "mpc")}

    def warm_up(self, clk, tell=lambda: None):
        """Everything before the start was measured: the engine reads it, the copy does not have to live it."""
        self.here()
        self.eng.scout = True
        while self.k < self.history:
            clk["t"] = self.now()
            self.plan()
            self.record()
            self.advance()
            self.here()
            tell()
        self.eng.scout = False
        self.mpc.soc, self.mpc.ev = self.full
        self.part()

    def measured(self):
        """The same days in the real house, when it has lived them: for the graph and the totals."""
        a, b = self.history, min(self.end, self.past.now)
        if a >= b:
            return None
        seen, heated = self.past.doc.get("seen") or {}, [self.past.names.index(z) for z in self.thermal.zone_names]
        get = lambda key: np.array([np.nan if v is None else v for v in seen.get(key) or [None] * (b + 1)], float)[a:b]
        temp, grid, hp = np.nanmean(self.past.T[a + 1:b + 1][:, heated], axis=1), get("grid"), get("heat_pump")
        out = {"t": [round(float(v)) for v in self.Y["t"][a:b]], "temp": temp, "grid": grid, "hp": hp, "soc": get("battery_soc")}
        if real_house.known(grid) > .9:
            grid = real_house.fill(grid)
            price, sell = (np.asarray(self.past.doc["series"][k], float)[a:b] for k in ("price", "sell"))
            out.update(kwh=round(float(grid.sum()) * STEP / 3.6e6, 2), cost=round(float((grid * np.where(grid > 0, price, sell)).sum()) * STEP / 3.6e6, 3))
            kept = 0.0                                       # what battery and car then held more than at the start, counted as in the copy
            for key, size in (("battery_soc", self.past.doc["house"]["battery_kwh"] * L.BAT_ETA), ("car_soc", self.past.doc["house"]["car_kwh"])):
                soc = np.array([np.nan if v is None else v for v in seen.get(key) or [None] * (b + 1)], float)[a:b + 1]
                kept += float(real_house.fill(soc)[-1] - real_house.fill(soc)[0]) / 100.0 * size if size and real_house.known(soc) > .8 else np.nan if size else 0.0
            if np.isfinite(kept):
                out["kept"] = round(kept * float(price.mean()), 3)
        if real_house.known(hp) > .8:
            out["hp_kwh"] = round(float(np.nansum(hp)) * STEP / 3.6e6, 2)
        return L.clean(out)


class Free(L.LocalHouse):
    """The simulated house of the app for a fixed number of days, with the same choices as a copy."""

    def __init__(self, house, change, days, seed, scenario, lang="en", controls=None, month=1, spell=None):
        house = changed_house(house, change["house"]) if change["house"] else house
        warm = L.HISTORY // 2
        super().__init__(seed=seed, scenario=scenario, lang=lang, days=int(np.ceil(days)) + 4, history=warm, house=house, month=month, spell=spell)
        apply_settings(self.controls, {k: v for k, v in {**(controls or {}), **change["controls"]}.items() if k in self.controls})
        t = self.start + STEP * np.arange(self.Y["n"], dtype=float)
        self.Y["price"], self.Y["sell"] = prices(t, self.Y["price"], self.Y["sell"], change["contract"])
        self.goals["setpoints"] = {k: v + change["wish_k"] for k, v in self.goals["setpoints"].items()}
        self.end = warm + int(round(days * DAY))

    def warm_up(self, clk, tell=lambda: None):
        super().warm_up(clk)

    def measured(self):
        return None


# ------------------------------------------------------------------ one run
def check(raw):
    """A complete order for one run, or WhatIfError."""
    if not isinstance(raw, dict):
        raise WhatIfError("JSON object required")
    way = raw.get("way", "ahead")
    if way not in MAX_DAYS:
        raise WhatIfError("way must be ahead, back or free")
    out = {"way": way, "days": number(raw, "days", .25, MAX_DAYS[way], 2.0), "change": check_change({} if raw.get("change") is None else raw["change"]),
           "seed": int(number(raw, "seed", 0, 2**31 - 1, 1)), "scenario": raw.get("scenario") or None}
    if raw.get("month") is not None:
        out["month"] = int(number(raw, "month", 1, 12, 1))
        out["spell"] = raw.get("spell") or None
        if out["spell"] not in (None, *weather.SPELL_K):
            raise WhatIfError("spell must be heat or cold")
        if way != "free":
            raise WhatIfError("the month of your real house is the month it is")
    if out["scenario"] is not None and (way != "free" or out["scenario"] not in list_scenarios()):
        raise WhatIfError("unknown scenario")
    return out


def prepare(spec, start=None, house=None, lang="en", controls=None):
    """The simulated house of an order, not started yet."""
    if spec["way"] == "free":
        out = Free(house or houses.example(lang), spec["change"], spec["days"], spec["seed"], spec["scenario"], lang, controls, spec.get("month", 1), spec.get("spell"))
    else:
        past = Past(real_house.check(start))
        begin = past.now if spec["way"] == "ahead" else past.now - int(round(spec["days"] * DAY))
        if begin < SETTLE:
            raise WhatIfError("the past that was kept is too short for this")
        out = Copy(past, spec["change"], begin, spec["days"], spec["seed"])
    return out


def run(spec, out_dir, start=None, house=None, lang="en", controls=None):
    """Do one run and write what the library keeps of it; ``progress.json`` tells how far it is."""
    os.makedirs(out_dir, exist_ok=True)
    began, told = time.monotonic(), 0.0
    copy_ = prepare(spec, start, house, lang, controls)
    warm = .06 * copy_.history                              # a quarter of the warm-up against one with a plan
    total = warm + copy_.end - copy_.history

    def tell(force=False):
        nonlocal told
        if not force and time.monotonic() - told < .5:
            return
        told = time.monotonic()
        done = .06 * min(copy_.k, copy_.history) + max(0, copy_.k - copy_.history)
        part = min(1.0, done / total)
        spent = told - began
        L.write_json(os.path.join(out_dir, "progress.json"), {"part": round(part, 4), "left_s": round(spent / part * (1 - part)) if part > .02 else None})
    tell(True)
    with R.sim_clock() as clk:
        copy_.warm_up(clk, tell)
        copy_.log = []
        rows = []
        while copy_.k < copy_.end:
            clk["t"] = copy_.now()
            copy_.plan()
            copy_.record()
            copy_.advance()
            rows.append(copy_.log[-1])
            tell()
    twin = copy_.twin_file()
    twin["rows"] = rows
    status = {"twin": copy_.twin(), "t": copy_.now(), "step_s": STEP, "seed": copy_.seed, "scenario": copy_.scenario, "month": copy_.month, "spell": copy_.spell}
    result = {"twin": twin, "status": status, "house": getattr(copy_, "shown", copy_.house), "controls": {k: v[0] for k, v in copy_.controls.items()}, "measured": copy_.measured(),
              "engine": moprecont.__version__}
    L.write_json(os.path.join(out_dir, "result.json"), L.clean(result))
    tell(True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(prog="moprecont-what-if", description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True, help="JSON file with the order: {spec, start, house, lang, controls}, start may be a path")
    ap.add_argument("--out", required=True, help="directory for the result")
    ap.add_argument("--trust", action="store_true", help="only tell how well the starting point follows its own past")
    ap.add_argument("--with-parent", action="store_true", help="stop when standard input closes")
    args = ap.parse_args(argv)
    if args.with_parent:
        threading.Thread(target=lambda: (sys.stdin.read(), os._exit(3)), daemon=True).start()
    with open(args.spec, encoding="utf-8") as fh:
        order = json.load(fh)
    if isinstance(order.get("start"), str):
        with open(order["start"], encoding="utf-8") as fh:
            order["start"] = json.load(fh)
    if args.trust:
        L.write_json(os.path.join(args.out, "trust.json"), L.clean({"trust": Past(real_house.check(order["start"])).trust()}))
        return 0
    run(check(order.get("spec")), args.out, order.get("start"), order.get("house") and houses.normalize(order["house"]), order.get("lang", "en"), order.get("controls"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
