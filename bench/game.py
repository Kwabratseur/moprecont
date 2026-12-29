"""The game: somebody runs the simulated house by hand, next to the same house with an ordinary thermostat.

    python -m bench.game --out DIR [--lang nl]          the house of the tab Game (commands on standard input)
    python -m bench.game --try 1.1 night_k=3 night_to=5   one attempt from start to end, printed

The simulator itself does not change: ``GameHouse`` is a ``LocalHouse`` in which HeatMind only measures along and
the player's values become the setpoints, and ``Building`` is its building, for which the wish of the residents
stays the measure. A mission is data (``bench/data/missions.json``): house, weather, price, controls, limits, texts.
See docs/game-plan.md."""
import argparse
import copy
import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np

from bench import houses, local_house as L, replay as R
from bench.run_pages import clean
from moprecont import simcase

HERE = os.path.dirname(os.path.abspath(__file__))
MISSIONS = os.path.join(HERE, "data", "missions.json")
STEP_S, DAY = L.STEP_S, 86400 // L.STEP_S
HISTORY = 96                             # quarters before the start: a day to look back on
HOME = ((7, 23),)                        # the hours in which comfort counts, unless the mission says when people are home
COLD_K = .5                              # a room this much below the wish is too cold
HEAT_COP = 3.0                           # what heat left in the house is worth: the power a heat pump needs for it
DAY_S = (100, 50, 25, 12, 6)              # seconds that a day takes: the steps of the slider; the last one is as fast as most computers can
SPEEDS = (0.0, *(86400.0 / s for s in DAY_S))        # simulated seconds per second
SHOW_EVERY = 2                           # quarters between two pictures while the days run fast; every quarter when there is time for it
RULES = ("use", "charge", "sell", "wait")  # what the battery does: own use, from the grid, empty into the grid, nothing
PARTS = (0, 6, 11, 17)                   # the hours at which the four parts of a day begin, each with its own rule
DEAR_H = 5                               # the dearest hours of a day, counted apart


class GameError(ValueError):
    pass


# ------------------------------------------------------------------ missions
def load(path=MISSIONS):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def mission(name, book=None):
    for chapter in (book or load())["chapters"]:
        for one in chapter.get("missions", []):
            if one["id"] == name and "limits" in one:
                return one
    raise GameError(f"unknown mission: {name}")


def check_values(one, raw, before=None):
    """The complete values of a plan: every control of the mission, inside its range."""
    if not isinstance(raw, dict) or set(raw) - set(one["controls"]):
        raise GameError("this mission does not have that control")
    out = {**one.get("fixed", {}), **{key: c["start"] for key, c in one["controls"].items()}, **(before or {})}
    for key, value in raw.items():
        c = one["controls"][key]
        if c.get("kind") == "hours":
            if not isinstance(value, list) or len(value) != 24 or any(isinstance(v, bool) or v not in (-1, 0, 1) for v in value):
                raise GameError(f"{key} must be 24 hours: 1 warmer, -1 cooler, 0 as usual")
            out[key] = [int(v) for v in value]
            continue
        if c.get("kind") == "battery":
            if not isinstance(value, list) or len(value) != len(PARTS) or any(v not in RULES for v in value):
                raise GameError(f"{key} must be {len(PARTS)} times one of: {', '.join(RULES)}")
            out[key] = list(value)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not c["min"] <= value <= c["max"]:
            raise GameError(f"{key} must be a number from {c['min']:g} to {c['max']:g}")
        out[key] = float(value)
    return out


def in_night(hour, begin, end):
    """Is this hour of the day inside a night that may begin before midnight?"""
    begin, end = begin % 24, end % 24
    return begin <= hour < end if begin <= end else hour >= begin or hour < end


def offset(values, hour):
    """How far (K) the thermostats stand from the wish at this hour of the day."""
    if "hours" in values:                # painted hour by hour
        what = values["hours"][int(hour) % 24]
        return values["early_k"] if what > 0 else -values["late_k"] if what < 0 else 0.0
    night = values.get("night_k", 0.0)
    if night and in_night(hour, values.get("night_from", 23.0), values.get("night_to", 6.0)):
        return -night
    if night and "away_to" in values and in_night(hour, values.get("away_from", 9.0), values["away_to"]):
        return -night                    # nobody home: as low as at night
    return values.get("day_k", 0.0)


def rule(values, hour):
    """What the battery has to do at this hour of the day."""
    return values["battery"][sum(hour >= begin for begin in PARTS) - 1]


# ------------------------------------------------------------------ the house
class Store(L.Meter):
    """The meter of the player's house: the battery follows the rule of this part of the day."""
    rule = "use"

    def battery(self, want):
        return super().battery({"charge": 1e6, "sell": -1e6, "wait": 0.0}.get(self.rule, want))


class Building(L.House):
    """The thermostats stand where the player put them; the wish of the residents stays the measure."""
    decided = None

    def _decisions(self, out):
        if self.decided is None:
            return super()._decisions(out)
        wish, sp, supply = self.decided
        rows = lambda v: np.tile(v, (self.n_sub, 1))
        water = np.full(self.n_sub, supply)
        return wish, rows(wish), rows(sp), water, water


class GameHouse(L.LocalHouse):
    unseen = False                       # nobody watches: no picture to draw, which is much faster with the same result

    def __init__(self, one, lang="en"):
        self.mission, self.values, self.days = one, None, one["days"]
        house = next(h for h in houses.standard(lang) if h["id"] == one["house"])
        if one.get("without"):                              # this chapter has no panels, battery or car yet
            house = houses.normalize({**house, **{key: 0 for key in one["without"]}})
        super().__init__(seed=one.get("seed", 20261213), scenario=one.get("scenario"), lang=lang, days=self.days + 5, history=HISTORY,
                         house=house, building=Building, month=one.get("month", 1), spell=one.get("spell"))
        if one.get("price"):                                # one price all day
            self.Y["price"] = np.full(self.Y["n"], float(one["price"]))
            self.Y["sell"] = self.Y["price"] / 1.21 - .11
        self.home_hours = one.get("home") or HOME
        self.stores = "battery" in one["controls"] or "battery" in one.get("fixed", {})
        self.rows, self.spent, self.dear = [], {"mpc": 0.0, "base": 0.0}, {"mpc": 0.0, "base": 0.0}

    @property
    def wish(self):
        return np.array([self.goals["setpoints"][zone["name"]] for zone in self.eng.house["zones"]], float)

    def day_prices(self):
        """The price in each hour of the day that is being lived."""
        begin = self.first + min(self.k - self.first, self.days * DAY - 1) // DAY * DAY
        return [round(float(v), 4) for v in self.Y["price"][begin:begin + DAY:DAY // 24]]

    def plan(self):
        """HeatMind reads the sensors and draws the picture, but does not search; what happens is the player's."""
        self.eng.scout = True
        out = self.out if self.unseen and self.values is not None else super().plan()
        if self.values is not None:
            t = self._local()
            if self.stores:
                self.mpc.rule = rule(self.values, t.tm_hour)
            supply = simcase.curve_supply(self.case, float(self.Y["t_out"][self.k])) or 36.5
            self.thermal.decided = (self.wish, self.wish + offset(self.values, t.tm_hour + t.tm_min / 60), float(supply))
        return out

    def files(self, *args):
        """The picture of the board. What HeatMind expects of the rooms stays out: it does not know the plan of the player, who has to find
        out what that does. The weather and the prices ahead stay."""
        out = super().files(*args)
        mpc = out.get("mpc.json")
        if mpc and self.values is not None:
            ahead, first = mpc["n_future"], self._local()
            hours = [first.tm_hour + first.tm_min / 60 + i * STEP_S / 3600 for i in range(ahead)]
            for zone in [*mpc.get("zones", []), *mpc.get("uncontrolled", [])]:
                for key in ("T_plan", "T_base"):
                    if zone.get(key):    # the first one is now
                        zone[key] = zone[key][:1] + [None] * (ahead - 1)
                if not any(v is not None for v in zone["T"]) and zone.get("T_plan"):          # no sensor: what HeatMind thinks it is
                    zone["T"], zone["T_plan"][1:4] = zone["pred1"], zone["T_plan"][:1] * 3
                wish = self.goals["setpoints"].get(zone["name"])
                if zone.get("sp_plan") and wish is not None:
                    zone["sp_plan"] = [round(wish + offset(self.values, h % 24), 2) for h in hours]
            for key in ("P", "P_base", "sup", "sup_base", "Tw", "heating", "Qv", "cop"):
                if key in mpc["future"]:
                    mpc["future"][key] = mpc["future"][key][:1] + [None] * (ahead - 1)
            if self.stores:
                mpc["battery"] |= self.charge_ahead([v or 0.0 for v in mpc["past"]["P"][-DAY:]])
        return out

    def charge_ahead(self, heat_pump):
        """What the battery will hold when the player's rules meet the sun of the forecast and a heat pump that does as in the day before."""
        meter, t, rows = copy.copy(self.mpc), self._local(), []
        for i, k in enumerate(range(self.k, self.first + self.days * DAY)):
            meter.rule = rule(self.values, (t.tm_hour + (t.tm_min / 60 + i / 4)) % 24)
            net = float(self.Y["base"][k]) + heat_pump[i % len(heat_pump)] - float(self.Y["solar"][k])
            bat = meter.battery(-net)
            rows.append([meter.soc, bat, net + bat])
        return self.by_hour(rows, self.k)

    def by_hour(self, rows, k):
        """Quarters of [content 0-1, W into the battery, W from the grid] from ``k`` on, as the plan the pages read."""
        at = k - (k - self.first) % 4                       # the hour that is going on
        hours = [rows[max(i, 0):i + 4] for i in range(at - k, len(rows), 4)]
        return {"plan_t0": self.start + at * STEP_S, "plan": {
            "soc_kwh": [round(q[-1][0] * self.mpc.bat_kwh, 2) for q in hours], "plan_w": [round(sum(r[1] for r in q) / len(q)) for q in hours],
            "grid_w": [round(sum(r[2] for r in q) / len(q)) for q in hours],
            "buy_h": [round(float(v), 4) for v in self.Y["price"][at:at + 4 * len(hours):4]], "sell_h": [round(float(v), 4) for v in self.Y["sell"][at:at + 4 * len(hours):4]]}}

    def review(self):
        """The last two days as the board shows them afterwards: everything is measured, on both sides of the white line, which stands
        at noon of the first day. {"from": hours since the start, "doc": mpc.json}"""
        doc = clean(super().files()["mpc.json"])
        n, at = doc["n_past"], 12 * 3600 // STEP_S - 1       # the first value is that of the end of the first quarter
        rows, wish = self.rows[-n:], dict(zip([z["name"] for z in self.eng.house["zones"]], self.wish))
        for zone in [*doc["zones"], *doc["uncontrolled"]]:
            if not any(v is not None for v in zone["T"]):
                zone["T"] = zone["pred1"]
            if zone["name"] in wish and len(rows) == n:
                zone["sp"] = [round(wish[zone["name"]] + r[self.ROWS.index("set")], 2) for r in [*rows[1:], rows[-1]]]
            for key in ("T_plan", "T_base", "sp_plan", "sp_base", "lower", "upper"):
                zone[key] = []
        past = doc["past"]
        doc |= {"t_now": doc["t_past0"] + at * STEP_S, "future": {}, "n_future": 0, "now_values": {
            "t_out": past["To"][at], "price": past["price"][at], "hp_power_w": past["P"][at],
            "zones": {z["id"]: {"t": z["T"][at], "sp": (z.get("sp") or [None] * n)[at]} for z in [*doc["zones"], *doc["uncontrolled"]]}}}
        begin = self.k - n
        load = np.array([r[self.ROWS.index("hp")] for r in rows]) + self.Y["base"][begin:self.k]
        doc["outlook"] = {"t0": self.start + begin * STEP_S, "battery": {"load_h": [round(float(v)) for v in load.reshape(-1, 4).mean(axis=1)]}}
        if self.stores:                                     # what the battery did, in the place of its plan
            col = [self.ROWS.index(key) for key in ("soc", "bat", "grid")]
            doc["battery"] |= {**self.by_hour([[r[col[0]] / 100, r[col[1]], r[col[2]]] for r in rows], begin), "value": {}, "soc_kwh": None}
            doc["now_values"]["bat_soc"] = rows[at][col[0]]
        doc["energy"] = {"hist": (doc.get("energy") or {}).get("hist")}
        for edge in (doc.get("network") or {}).get("edges", []):
            edge["flow"] = None                              # that was the flow at the end
        return {"from": (self.k - self.first - n) * STEP_S / 3600, "doc": doc}

    def weather(self):
        """The temperature outside in every hour of the mission, and at its end: behind now measured, ahead the forecast, which is right here."""
        end = self.first + self.days * DAY
        return [round(float(v), 1) for v in self.Y["t_out"][self.first:end + 1:DAY // 24]]

    def sun(self):
        """kW from the panels in every hour of the mission, ahead as well; None without panels."""
        if not self.house["pv_kwp"]:
            return None
        return [round(float(np.mean(self.Y["solar"][i:i + 4])) / 1000, 2) for i in range(self.first, self.first + self.days * DAY, DAY // 24)]

    def begin(self, clk):
        """The day before, then the player's turn."""
        self.warm_up(clk)
        self.values, self.first = check_values(self.mission, {}), self.k
        if self.stores:                                     # the player's battery, next to the same house without one; both bills from zero
            self.controls["switch.mpc_heating_battery_control"][0] = "off"
            self.mpc = Store(self.house, self.mpc.soc, self.mpc.ev)
            self.base = L.Meter({**self.house, "battery_kwh": 0.0, "battery_kw": 0.0}, ev=self.base.ev)
        clk["t"] = self.now()
        self.plan()

    @property
    def done(self):
        return self.k >= self.first + self.days * DAY

    def quarter(self, clk):
        """Carry out this quarter and note what it did."""
        price, t = float(self.Y["price"][self.k]), self._local()
        dear = price >= sorted(self.day_prices())[-DEAR_H]
        self.advance()
        for kind in self.spent:
            kwh = self.realized[kind]["hp_el_w"] * STEP_S / 3.6e6
            self.spent[kind] += kwh * price
            self.dear[kind] += kwh * dear
        if self.stores:                                     # the whole bill, not only that of the heating
            self.spent = {"mpc": self.mpc.cost, "base": self.base.cost}
        zones = self.thermal.zone_names
        low = {kind: min(self.realized[kind]["T"][z] - w for z, w in zip(zones, self.wish)) for kind in self.spent}
        self.rows.append([round(self.now() - STEP_S), any(a <= t.tm_hour < b for a, b in self.home_hours), round(float(low["mpc"]), 2), round(float(low["base"]), 2),
                          round(self.realized["mpc"]["hp_el_w"]), round(self.realized["base"]["hp_el_w"]), round(offset(self.values, t.tm_hour + t.tm_min / 60), 2),
                          round(price, 4), round(float(self.Y["t_out"][self.k - 1]), 1), round(self.spent["mpc"], 3), round(self.spent["base"], 3), t.tm_hour,
                          round(self.mpc.soc * 100, 1), round(self.mpc.bat_w), round(self.mpc.grid_w), round(self.base.grid_w)])
        clk["t"] = self.now()
        self.plan()

    ROWS = ("t", "home", "low", "low_ref", "hp", "hp_ref", "set", "price", "t_out", "cost", "cost_ref", "hour", "soc", "bat", "grid", "grid_ref")

    def _heat(self, kind):
        """kWh in rooms, floors and walls, seen from 0 degrees."""
        heat = np.concatenate([self.thermal.p["Cz"], self.thermal.p["Cm"]])      # not mc.NX: that is the size of the house made last
        return float(np.sum(heat * self.thermal.x[kind][:len(heat)]) / 3.6e6)

    def score(self):
        """What counts so far. A house that ends colder than the other has to pay for the heat it still needs, at the average price;
        heat that is left over is worth what it costs in the cheapest hours, or filling the floor at the end would win."""
        rows, prices = self.rows, self.day_prices()
        short = (self._heat("base") - self._heat("mpc")) / HEAT_COP
        owed = short * float(np.mean(prices if short > 0 else sorted(prices)[:DEAR_H]))
        more = self.mpc.kept(1.0) if self.stores else 0.0     # kWh in the battery, more than at the start: worth the same two prices
        owed -= more * float(np.mean(sorted(prices)[:DEAR_H] if more > 0 else prices))
        cost, ref = self.spent["mpc"] + owed, self.spent["base"]
        cold = lambda i: sum(bool(r[1] and r[i] < -COLD_K) for r in rows) * STEP_S / 3600.0
        return {"cost": round(cost, 3), "cost_ref": round(ref, 3), "owed": round(owed, 3), "saved_eur": round(ref - cost, 2), "sold_kwh": round(self.mpc.sold if self.stores else 0.0, 2),
                "saved_pct": round(100 * (ref - cost) / ref, 2) if ref > .01 else 0.0,
                "dear_pct": round(100 * (1 - self.dear["mpc"] / self.dear["base"]), 1) if self.dear["base"] > .01 else 0.0,
                "cold_h": round(cold(2), 2), "cold_h_ref": round(cold(3), 2),
                "coldest": round(min((r[2] for r in rows if r[1]), default=0.0), 2), "coldest_ref": round(min((r[3] for r in rows if r[1]), default=0.0), 2)}


def meets(score, limits):
    """Is every limit kept? {"cold_h_max": 2, "saved_pct_min": 4}"""
    return all(score[key[:-4]] <= value if key.endswith("_max") else score[key[:-4]] >= value for key, value in limits.items())


def stars(one, score):
    """0 to 3: each star has its own limits and needs the one before."""
    n = 0
    for limits in one["limits"]:
        if not meets(score, limits):
            break
        n += 1
    return n


def hint(one, score):
    """The number of the first hint that fits this result."""
    return next((i for i, h in enumerate(one.get("hints", [])) if meets(score, h["if"])), None)


def live(one, values, clk, lang="en", unseen=True):
    """A house that lived all its days with this plan."""
    house = GameHouse(one, lang)
    house.unseen = unseen
    house.begin(clk)
    house.values = values
    house.plan()
    while not house.done:
        if not unseen:
            house.record()
        house.quarter(clk)
    return house


def play(one, values, lang="en", unseen=True):
    """One attempt from start to end: (score, stars, house)."""
    with R.sim_clock() as clk:
        house = live(one, check_values(one, values), clk, lang, unseen)
    score = house.score()
    return score, stars(one, score), house


# ------------------------------------------------------------------ the worker of the tab
def serve(out_dir, lang="en", stdin=sys.stdin, book=None):
    """Play missions until ``stdin`` closes. Commands: start (mission), set (values), speed (x), finish."""
    os.makedirs(out_dir, exist_ok=True)
    inbox = queue.Queue()

    def listen():
        for line in stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                inbox.put(msg)
        inbox.put(None)

    threading.Thread(target=listen, daemon=True).start()
    house, state, speed, error, rev, attempt, due, other, reviews = None, "empty", 0.0, None, int(L.REAL_TIME() * 1000), 0, 0.0, None, []

    def status():
        nonlocal rev
        rev += 1
        now = {"state": state, "rev": rev, "attempt": attempt, "speed": speed, "error": error, "step_s": STEP_S, "at": L.REAL_TIME(), "lang": lang}
        if house:
            score = house.score()
            now |= {"mission": house.mission["id"], "t": house.now() + house.again, "begin": house.start + house.first * STEP_S, "part": (house.k - house.first) / (house.days * DAY),
                    "values": house.values, "score": score, "stars": stars(house.mission, score) if house.done else None, "hint": hint(house.mission, score) if house.done else None,
                    "keys": GameHouse.ROWS, "rows": house.rows, "prices": house.day_prices(), "weather": house.weather(), "sun": house.sun(), "outside": float(house.Y["t_out"][house.k]), "other": other, "wish": float(np.mean(house.wish))}
        L.write_json(os.path.join(out_dir, "status.json"), clean(now))

    def show():
        for name, obj in house.files().items():
            L.write_json(os.path.join(out_dir, name), obj)

    with R.sim_clock() as clk:
        status()
        while True:
            running = state == "running" and speed
            try:
                msg = inbox.get(timeout=max(0.0, due - time.monotonic()) if running else None)
            except queue.Empty:
                house.record()
                house.quarter(clk)
                if house.done or (house.k - house.first) % (2 * DAY) == 0:
                    reviews.append(house.review())
                if house.done or speed < 5000 or (house.k - house.first) % SHOW_EVERY == 0:
                    show()
                    if house.done:
                        L.write_json(os.path.join(out_dir, "review.json"), {"attempt": attempt, "windows": reviews})
                        if house.mission.get("other"):      # the same plan in another house, to compare; the engine is of that house from here on,
                            other = live({**house.mission, "house": house.mission["other"]}, house.values, clk, lang).score()      # so this comes last
                        state = "done"
                    status()
                due = max(due + STEP_S / speed, time.monotonic())
                continue
            if msg is None:
                return
            error, what = None, msg.get("cmd")
            try:
                if what == "start":
                    one, state, house, other = mission(msg.get("mission"), book), "starting", None, None
                    attempt = int(msg.get("attempt") or attempt + 1)
                    status()
                    fresh, reviews = GameHouse(one, lang), []
                    fresh.begin(clk)
                    house, state, speed = fresh, "ready", 0.0
                    show()
                elif house is None:
                    raise GameError("choose a mission first")
                elif what == "set":
                    house.values = check_values(house.mission, msg.get("values") or {}, house.values)
                    if not house.done:
                        house.replan()
                elif what == "speed" and state != "done":
                    speed = float(np.clip(float(msg.get("x") or 0.0), 0.0, SPEEDS[-1]))
                    state = "running" if speed else "paused" if house.rows else "ready"
                    due = time.monotonic() + (STEP_S / speed if speed else 0.0)
            except (GameError, TypeError, ValueError) as exc:
                error = str(exc)
                if state == "starting":
                    state = "empty"
            status()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="moprecont-game", description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="directory for the page data")
    ap.add_argument("--lang", choices=sorted(houses.LANGS), default="en")
    ap.add_argument("--try", dest="attempt", nargs="+", metavar=("MISSION", "KEY=VALUE"), help="one attempt, printed")
    args = ap.parse_args(argv)
    if args.attempt:                     # hours=+++---..: warmer, cooler or as usual, 24 times; battery=charge,use,charge,use
        values = {k: ["-.+".index(c) - 1 for c in v] if k == "hours" else v.split(",") if k == "battery" else float(v) for k, v in (pair.split("=", 1) for pair in args.attempt[1:])}
        score, n, _ = play(mission(args.attempt[0]), values, args.lang)
        print(json.dumps({"stars": n, **score}))
        return 0
    if not args.out:
        ap.error("--out is needed")
    serve(args.out, args.lang)
    return 0


if __name__ == "__main__":
    sys.exit(main())
