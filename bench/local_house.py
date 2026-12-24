"""A simulated house that HeatMind runs by itself, without Home Assistant.

    python -m bench.local_house --out DIR [--speed 900] [--lang nl]

The same engine as in Home Assistant plans every quarter of an hour for a synthetic house. The house
answers: rooms warm up and cool down (``ThermalReplay``), the battery and the car follow the commands,
the car leaves in the morning and comes back empty. Next to it runs a twin with the same weather, the
same people and the same prices but the normal schedule: heating on the setpoints, the battery on own
use, the car charging as soon as it is plugged in.

Everything a page needs is written to DIR: ``mpc.json`` and ``live.json`` (see
``moprecont.publish``), ``states.json`` (the entities the pages read and change) and ``status.json``
(clock, speed, twin) and ``twin.json`` (both houses over the last seven days). Commands arrive on standard input, one JSON object per line:

    {"cmd": "call", "domain": "select", "service": "select_option", "data": {...}}
    {"cmd": "speed", "x": 900}            simulated seconds per second, 0 = paused
    {"cmd": "reset", "seed": 7, "scenario": "official_winter_peak"}

``--house FILE`` names the house to live in (see ``bench.houses``); every new start reads that file again,
and without the file it is the example house.

The process stops when standard input closes, so it never outlives the program that started it.
"""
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

from bench import houses, replay as R
from bench.thermal_replay import ThermalReplay
from moprecont import publish, simcase

STEP_S = 900
HISTORY = 192                 # two days before the start, so the pages open with a past
DAYS = 120                    # winter to spring; after that the house starts over
SOURCE = "moprecont (simulated house)"
MAX_SPEED = 3600.0
BAT_ETA, BAT_MIN = 0.95, 0.10
REAL_TIME = time.time         # sim_clock replaces time.time while the house runs


def _number(value, lo, hi, step, unit=None):
    return [value, {"min": lo, "max": hi, "step": step, **({"unit_of_measurement": unit} if unit else {})}]


def _select(value, *options):
    return [value, {"options": list(options)}]


# What HeatMind creates in Home Assistant, with the values it starts with.
CONTROLS = {
    "switch.mpc_heating_active": ["on", {}],
    "select.mpc_heating_profiel": _select("Balans", "Comfort", "Balans", "Zuinig", "Goedkoop", "Gezonde lucht", "Zon", "Eigen"),
    "select.mpc_heating_cv_modus": _select("Auto", "Auto", "Verwarmen", "Koelen", "Uit"),
    "select.mpc_heating_lucht": _select("Normaal", "Ruim", "Normaal", "Zuinig"),
    "select.mpc_heating_comfortklasse": _select("II", "I", "II", "III"),
    "switch.mpc_heating_nachtverlaging": ["on", {}],
    "switch.mpc_heating_presence_override": ["on", {}],
    "switch.mpc_heating_lowest_supply": ["on", {}],
    "switch.mpc_heating_leermodus_auto": ["off", {}],
    "switch.mpc_heating_preheat": ["off", {}],
    "switch.mpc_heating_precool": ["off", {}],
    "switch.mpc_heating_anticipate_cold_snap": ["on", {}],
    "switch.mpc_heating_anticipate_heatwave": ["on", {}],
    "number.mpc_heating_anticipation_hours": _number(120, 0, 120, 6, "h"),
    "time.mpc_heating_nacht_start": ["23:00:00", {}],
    "time.mpc_heating_nacht_end": ["07:00:00", {}],
    "number.mpc_heating_nacht_min": _number(18.5, 15, 22, .5, "°C"),
    "number.mpc_heating_offset": _number(0, -2, 2, .5),
    "number.mpc_heating_bezoekers": _number(0, 0, 20, 1),
    "number.mpc_heating_away_k": _number(2, 0, 10, .5),
    "number.mpc_heating_away_hours": _number(8, .5, 720, .5),
    "number.mpc_heating_band": _number(1, 0, 3, .25),
    "number.mpc_heating_w_comfort": _number(6, 0, 20, .5),
    "number.mpc_heating_w_air": _number(.05, 0, 1, .05),
    "number.mpc_heating_w_price": _number(.7, 0, 1, .05),
    "number.mpc_heating_w_calm": _number(.02, 0, .2, .01),
    "number.mpc_heating_w_sun": _number(0, 0, 1, .05),
    "number.mpc_heating_felt_weight": _number(.5, 0, 1, .1),
    "switch.mpc_heating_battery_control": ["on", {}],
    "select.mpc_heating_battery_mode": _select("bill", "own_use", "bill", "arbitrage"),
    "number.mpc_heating_battery_trading": _number(.5, 0, 1, .05),
    "number.mpc_heating_battery_safety": _number(20, 0, 100, 5, "%"),
    "number.mpc_heating_battery_backup_hours": _number(0, 0, 72, 1, "h"),
    "number.mpc_heating_battery_reserve_ev": _number(0, 0, 100, .5, "kWh"),
    "number.mpc_heating_battery_reserve_flex": _number(0, 0, 100, .5, "kWh"),
    "switch.mpc_heating_ev_control": ["on", {}],
    "select.mpc_heating_ev_mode": _select("cheapest", "cheapest", "solar", "now", "off"),
    "number.mpc_heating_ev_target": _number(80, 20, 100, 5, "%"),
    "number.mpc_heating_ev_min": _number(30, 0, 100, 5, "%"),
    "number.mpc_heating_ev_opportunistic": _number(70, 0, 100, 5, "%"),
    "number.mpc_heating_ev_cheap_price": _number(.16, -.5, 1, .01, "€/kWh"),
    "time.mpc_heating_ev_ready": ["07:30:00", {}],
    **{f"switch.mpc_heating_ev_day_{d}": ["on" if d not in ("sat", "sun") else "off", {}]
       for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")},
}
PREF = "number.mpc_heating_voorkeur_"


class CallError(ValueError):
    """A control that does not exist or a value it cannot have."""


def apply_call(controls, domain, service, data):
    """Change ``controls`` the way Home Assistant would; returns the entities that changed."""
    if domain == "mpc_heating":
        return []                       # "plan again": the caller does that anyway
    if not isinstance(data, dict):
        raise CallError("data must be an object")
    ids = data.get("entity_id")
    ids = [ids] if isinstance(ids, str) else ids
    if not isinstance(ids, list) or not ids:
        raise CallError("entity_id is missing")
    changed = []
    for entity in ids:
        kind = entity.split(".")[0] if isinstance(entity, str) else ""
        if entity not in controls or domain not in (kind, "homeassistant") and (kind, domain) != ("switch", "input_boolean"):
            raise CallError(f"{entity} is not a {domain} of this house")
        old, attrs = controls[entity]
        if kind == "select" and service == "select_option":
            new = data.get("option")
            if new not in attrs["options"]:
                raise CallError(f"{entity} has no option {new!r}")
        elif kind == "number" and service == "set_value":
            try:
                new = float(data.get("value"))
            except (TypeError, ValueError):
                raise CallError(f"{entity} needs a number") from None
            if not attrs["min"] <= new <= attrs["max"]:
                raise CallError(f"{entity} must be between {attrs['min']} and {attrs['max']}")
        elif kind == "switch" and service in ("turn_on", "turn_off", "toggle"):
            new = {"turn_on": "on", "turn_off": "off"}.get(service, "off" if old == "on" else "on")
        elif kind == "time" and service == "set_value":
            new = str(data.get("time"))
            try:
                time.strptime(new, "%H:%M:%S" if new.count(":") == 2 else "%H:%M")
            except ValueError:
                raise CallError(f"{entity} needs a time like 07:30") from None
        else:
            raise CallError(f"{domain}.{service} is not possible here")
        controls[entity] = [new, attrs]
        changed.append(entity)
    return changed


def clean(o):
    """NaN and infinity are not JSON: a page gets null instead."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def world(days, seed, scenario=None, house=None):
    """The replay's synthetic series with weather that moves like weather and, without a scenario,
    real Dutch market prices (bench/data, one week per season) plus tax and supplier costs."""
    house = house or houses.example()
    profile, _ = R.scenario_settings(scenario)
    Y = R.synthetic_year(days, STEP_S, seed, price_profile=profile, house=house)
    rng, n = np.random.default_rng(seed + 7), Y["n"]
    hour = np.arange(n) * STEP_S / 3600.0
    hod, doy = hour % 24, hour / 24.0

    def drift(points, keep, spread):                       # a slow random walk around zero
        v = np.zeros(points)
        for i in range(1, points):
            v[i] = keep * v[i - 1] + rng.normal(0, spread * math.sqrt(1 - keep * keep))
        return v
    mean = 10.0 - 7.5 * np.cos((doy - 18) / 365.0 * 2 * np.pi) + np.interp(doy, np.arange(days + 2), drift(days + 2, .8, 3.0))
    cloud = np.interp(hour, np.arange(days * 24 + 25), np.clip(.5 + drift(days * 24 + 25, .97, .32), .08, 1.0))
    Y["t_out"] = mean + (1.2 + 2.6 * cloud) * np.cos((hod - 14.5) / 24.0 * 2 * np.pi)
    panels, windows = houses.sun_curves(hour)
    Y["solar"] = house["pv_kwp"] * 850.0 * panels * cloud           # 15 % is lost in heat, dirt and the inverter
    Y["window_sun"] = house["window_sun_w"] / .6 * windows * cloud    # an upright window gets at most 0.6 kW per m2
    if profile is None:
        with open(os.path.join(R.BENCH_DATA, "nl_dayahead_weeks.json"), encoding="utf-8") as fh:
            weeks = json.load(fh)
        at = hour.astype(int) % 168
        # the winter week in that file is one with extreme prices (the "price peak" scenario); the autumn
        # week is the more ordinary cold-season one
        market = np.where(doy < 70, np.asarray(weeks["autumn"])[at], np.asarray(weeks["spring"])[at])
        Y["price"] = (market + .11) * 1.21
    Y["sell"] = Y["price"] / 1.21 - .11                 # delivering back pays the bare market price, without the taxes
    return Y


class House(ThermalReplay):
    """The simulated building. It differs a little from the model HeatMind starts with, as a real one would."""

    def __init__(self, eng, step_s):
        super().__init__(eng, step_s)
        self.passive = False

    def _decisions(self, out):
        pref, base_sp, mpc_sp, base_sup, mpc_sup = super()._decisions(out)
        return (pref, base_sp, base_sp, base_sup, base_sup) if self.passive else (pref, base_sp, mpc_sp, base_sup, mpc_sup)


class Meter:
    """What one of the twins used and paid since the start, with its own battery and car."""

    def __init__(self, house, soc=.55, ev=.55):
        self.bat_kwh, self.bat_max = house["battery_kwh"], house["battery_kw"] * 1000.0
        self.ev_kwh, self.ev_max = house["car_kwh"], house["car_kw"] * 1000.0
        self.soc, self.ev, self.cost, self.kwh, self.bat_w, self.ev_w, self.grid_w = soc, ev, 0.0, 0.0, 0.0, 0.0, 0.0
        self.sold = 0.0
        self.begin = (soc, ev)

    def kept(self, price):
        """What is in the battery and the car now, more than at the start, in euros: energy to use later."""
        return ((self.soc - self.begin[0]) * self.bat_kwh * BAT_ETA + (self.ev - self.begin[1]) * self.ev_kwh) * price

    def battery(self, want):
        """Power (W, + is charging) that the battery can really do this quarter."""
        if not self.bat_kwh:
            return 0.0
        h = STEP_S / 3600.0
        up = max(0.0, (1.0 - self.soc) * self.bat_kwh / BAT_ETA / h * 1000.0)
        down = max(0.0, (self.soc - BAT_MIN) * self.bat_kwh * BAT_ETA / h * 1000.0)
        self.bat_w = float(np.clip(want, -min(down, self.bat_max), min(up, self.bat_max)))
        self.soc += self.bat_w / 1000.0 * h * (BAT_ETA if self.bat_w > 0 else 1 / BAT_ETA) / self.bat_kwh
        return self.bat_w

    def car(self, want):
        if not self.ev_kwh:
            return 0.0
        h = STEP_S / 3600.0
        self.ev_w = float(np.clip(want, 0.0, min(self.ev_max, max(0.0, 1.0 - self.ev) * self.ev_kwh / h * 1000.0)))
        self.ev += self.ev_w / 1000.0 * h / self.ev_kwh
        return self.ev_w

    def pay(self, grid_w, price, sell):
        """Buying and delivering back have their own price, the same two HeatMind plans with."""
        self.grid_w = grid_w
        kwh = grid_w * STEP_S / 3.6e6
        self.kwh += kwh
        self.sold += max(-kwh, 0.0)
        self.cost += kwh * (price if kwh > 0 else sell)


class LocalHouse:
    def __init__(self, seed=20261213, scenario=None, lang="en", days=DAYS, history=HISTORY, controls=None, house=None,
                 start=None, Y=None, building=House):
        self.house = house = house or houses.example(lang)
        # midnight on 1 January where the user is, so that noon in the simulation is noon on the clock
        self.start = time.mktime((2026, 1, 1, 0, 0, 0, 0, 0, -1)) if start is None else float(start)
        self.seed, self.scenario, self.lang = int(seed), scenario, lang
        self.case = simcase.normalize_case({"scenario": scenario, "goals": {"setpoints": {
            r["name"]: r["wish"] for r in house["rooms"] if r["heated"]}}})
        self.goals = simcase.legacy_goals(self.case)
        self.Y = world(days, self.seed, scenario, house) if Y is None else Y
        self.trips = np.random.default_rng(self.seed + 1).uniform(9.0, 19.0, self.Y["n"] * STEP_S // 86400 + 2)      # kWh per day out
        sensors = {**R.DATA, "feed_in_entity": "sensor.feed_in_price", **({"pv_actual": "sensor.pv_power"} if house["pv_kwp"] else {}),
                   **({"battery_actual": "sensor.battery_power"} if house["battery_kwh"] else {})}
        if not house["pv_kwp"]:
            sensors.pop("solcast_now")
        self.eng = R.ReplayEngine(sensors, outlook=True, house=house)
        self.eng.t0 = self.start
        self.thermal = building(self.eng, STEP_S)
        # The model HeatMind starts with is this house a few percent off, as after a nightly fit. Without
        # this mark the engine would (rightly) refuse to steer on a model that was never fitted.
        self.eng._track["fitted"] = True
        self.eng.last_fit = {"time": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.start)), "epoch": self.start,
                             "reason": "simulated house"}
        self.controls = {e: v for e, v in copy.deepcopy({**CONTROLS, **(controls or {})}).items() if not (
            e.startswith(PREF) or "_battery_" in e and not house["battery_kwh"] or "_ev_" in e and not house["car_kwh"])}
        for zone in self.eng.house["zones"]:
            self.controls[PREF + zone["id"]] = (controls or {}).get(PREF + zone["id"]) or _number(0, 0, 25, .5, "°C")   # 0 = no preference
        self.phases = houses.car_wiring(house)[0]
        self.mpc, self.base = Meter(house), Meter(house)
        self.k, self.out, self.history, self.cycle_s = 0, None, history, 0.0
        self.zero = {kind: dict(self.thermal.cumulative[kind]) for kind in ("base", "mpc")}
        self.realized, self.again, self.log = None, 0, []

    # ------------------------------------------------------------------ the world outside
    def now(self):
        return self.start + self.k * STEP_S

    def _local(self, k=None):
        return time.localtime(self.start + (self.k if k is None else k) * STEP_S)

    def car_home(self, k=None):
        """On weekdays away from 8 to 18, on Saturday from 11 to 15."""
        if not self.house["car_kwh"]:
            return False
        t = self._local(k)
        out = (8, 18) if t.tm_wday < 5 else (11, 15) if t.tm_wday == 5 else None
        return not (out and out[0] <= t.tm_hour < out[1])

    def driven(self, k, home):
        """The part of the car's battery that this quarter takes: a whole trip at the moment the car leaves."""
        return float(self.trips[k * STEP_S // 86400]) / self.house["car_kwh"] if home and not self.car_home(k + 1) else 0.0

    def _states(self):
        k, Y, m = self.k, self.Y, self.mpc
        R.states_at(self.eng, self.now(), Y, k, STEP_S, self.goals, self.case)
        self.thermal.update_states(Y, k)
        table = self.eng.table
        for entity, (value, attrs) in self.controls.items():
            table[entity] = R.S(entity, str(value), **attrs)
        pv, home = float(Y["solar"][k]), self.car_home()
        forecast = table["sensor.price_with_forecast"].attributes["forecast"]
        begin = k - int(round(self.now() % 3600 / STEP_S))
        table["sensor.feed_in_price"] = R.S("sensor.feed_in_price", f"{Y['sell'][k]:.3f}", forecast=[
            {"time": f["time"], "value": round(float(Y["sell"][min(max(begin + 4 * h, 0), Y["n"] - 1)]), 4)} for h, f in enumerate(forecast)])
        if self.house["pv_kwp"]:
            table["sensor.pv_power"] = R.S("sensor.pv_power", f"{pv:.0f}", unit_of_measurement="W")
        if self.house["battery_kwh"]:
            table["sensor.battery_power"] = R.S("sensor.battery_power", f"{m.bat_w:.0f}", unit_of_measurement="W")
            table["sensor.battery_soc"] = R.S("sensor.battery_soc", f"{m.soc * 100:.1f}", unit_of_measurement="%")
        if self.house["car_kwh"]:
            table["sensor.ev_soc"] = R.S("sensor.ev_soc", f"{m.ev * 100:.1f}", unit_of_measurement="%")
            table["sensor.ev_charger_power"] = R.S("sensor.ev_charger_power", f"{m.ev_w if home else 0:.0f}", unit_of_measurement="W")
            table["binary_sensor.ev_connected"] = R.S("binary_sensor.ev_connected", "on" if home else "off")
        if self.realized:
            table["sensor.heat_pump_capacity"].state = f"{max(self.realized['mpc']['q'], 0.0) / 1000:.2f}"      # kW it gives now
            grid = self.realized["mpc"]["hp_el_w"] + float(Y["base"][k]) + (m.ev_w if home else 0.0) + m.bat_w - pv
            table["sensor.grid_import_power"].state = f"{grid:.0f}"
        self.eng.set_states(table)

    # ------------------------------------------------------------------ one quarter of an hour
    def plan(self):
        """Read the sensors and plan; can be done again for the same moment after a change."""
        begin = time.perf_counter()
        self._states()
        out = self.eng.run_cycle()
        self.cycle_s = time.perf_counter() - begin
        if "error" in out:
            raise RuntimeError(out["error"])
        self.out = out
        return out

    def _on(self, entity):
        return self.controls.get(entity, ["off"])[0] == "on"

    def advance(self):
        """Carry the plan out for a quarter and let the house and its twin answer."""
        k, Y, out = self.k, self.Y, self.out
        active, home, price = self._on("switch.mpc_heating_active"), self.car_home(), float(Y["price"][k])
        self.thermal.passive = not active                     # switched off: the normal schedule, as the twin has
        self.realized = real = self.thermal.step(out, Y, k, price)
        load, pv = float(Y["base"][k]), float(Y["solar"][k])
        for who, kind in ((self.base, "base"), (self.mpc, "mpc")):
            hp = real[kind]["hp_el_w"]
            follow = active and kind == "mpc"
            ev = (out.get("extras") or {}).get("ev") or {}
            if not home:
                who.ev_w = 0.0
            elif follow and self._on("switch.mpc_heating_ev_control"):
                who.car(float((ev.get("cmd") or {}).get("amps") or 0.0) * self.phases * 230.0)
            else:
                target = float(self.controls["number.mpc_heating_ev_target"][0]) / 100.0
                who.car(max(0.0, target - who.ev) * who.ev_kwh * 3.6e6 / STEP_S)
            surplus = pv - load - hp - who.ev_w
            cmd = (out.get("battery") or {}).get("cmd") or {}
            if follow and self._on("switch.mpc_heating_battery_control") and cmd.get("power_w") is not None:
                who.battery(float(cmd["power_w"]))
            else:
                who.battery(surplus)                          # own use: store what is left, give what is short
            who.pay(hp + load + who.ev_w + who.bat_w - pv, price, float(Y["sell"][k]))
        if self.house["car_kwh"]:
            trip = self.driven(k, home)
            self.mpc.ev, self.base.ev = (max(min(.05, w.ev), w.ev - trip) for w in (self.mpc, self.base))
        self.k, self.again = self.k + 1, 0
        self._log(price, float(Y["t_out"][k]))

    def _log(self, price, t_out):
        """One row per quarter for the comparison, the last seven days."""
        zones = self.thermal.zone_names
        row = [round(self.now()), round(price, 4), round(t_out, 1)]
        for m, kind in ((self.mpc, "mpc"), (self.base, "base")):
            r = self.realized[kind]
            row += [round(m.cost, 3), round(m.grid_w), round(r["hp_el_w"]), round(m.soc * 100, 1), round(m.ev * 100, 1),
                    round(sum(r["T"][z] for z in zones) / len(zones), 2)]
        self.log = self.log[-(7 * 96 - 1):] + [row]

    def replan(self):
        """Plan again for the same moment; the pages see a newer plan by its time, a second later."""
        self.again = min(self.again + 1, STEP_S - 60)
        return self.plan()

    def record(self):
        """Put this moment into the 48 hours the pages show as the past."""
        active = self._on("switch.mpc_heating_active")
        self.eng.append_ring(extra={**(self.eng._cycle_ring or {}), "applied": 1 if active else 0,
                                    "mode": "active" if active else "shadow"})

    def part(self):
        """The twins go their own way from here: the same rooms, battery and car, and nothing paid yet."""
        self.mpc.cost = self.mpc.kwh = self.mpc.sold = 0.0
        self.mpc.begin = (self.mpc.soc, self.mpc.ev)
        self.base = copy.copy(self.mpc)
        for what in (self.thermal.x, self.thermal.last):
            what["base"] = copy.deepcopy(what["mpc"])
        self.zero = {kind: dict(self.thermal.cumulative[kind]) for kind in ("base", "mpc")}
        self.log = []

    def warm_up(self, clk):
        """The two days before the start: the same house and engine, without searching for plans."""
        self.eng.scout = True
        for _ in range(self.history):
            clk["t"] = self.now()
            self.plan()
            self.record()
            self.advance()
        self.eng.scout = False
        self.part()

    @property
    def over(self):
        return self.k + 4 >= self.Y["n"]

    # ------------------------------------------------------------------ what the pages read
    def files(self, next_in_s=STEP_S):
        """{file name: contents} for this moment."""
        eng, out, active, at = self.eng, self.out, self._on("switch.mpc_heating_active"), self.now() + self.again
        live = eng.build_live(active, next_cycle_in_s=next_in_s) or {}
        measured = out.get("measured") or {}
        sensor = {u["id"]: u.get("sensor") for u in eng.house.get("uncontrolled", [])}
        layout = [{"id": r["id"], "name": r["name"], "floor": r["floor"], "controlled": r["controlled"],
                   "temp": measured.get(r["name"]), "entity": r.get("climate") or sensor.get(r["id"])}
                  for r in eng.house["rooms"]]
        data = {"plan": out, "live": live, "layout": layout, "wrote": {"wrote": active}, "cycles": None}
        mpc = publish.mpc_json_payload(data, eng.cfg, active, now=at, params=eng._p, track=eng._track,
                                       ring=eng._act.get("past_ring"), events=eng._act.get("events"), source=SOURCE)
        states = {e: {"entity_id": e, "state": s.state, "attributes": s.attributes} for e, s in eng.table.items()}
        states["sensor.mpc_heating_status"] = {
            "entity_id": "sensor.mpc_heating_status", "state": "active" if active else "shadow",
            "attributes": {"api": mpc["api"], "health": out.get("health"), "layout": layout, "source": SOURCE}}
        return {"mpc.json": clean(mpc), "live.json": clean(publish.live_json_payload(data, active, now=at, source=SOURCE)),
                "states.json": clean(states), "twin.json": clean(self.twin_file())}

    def twin(self):
        """With and without HeatMind since the start: the same weather, people and prices.

        What is still in the battery and the car is worth money too: ``stored_eur`` values the
        difference at the mean price, so a full battery does not look like a loss."""
        price = float(np.mean(self.Y["price"][self.history:self.k])) if self.k > self.history else 0.0

        def one(m, kind):
            r, cum = (self.realized or {}).get(kind) or {}, self.thermal.cumulative[kind]
            return {"cost": round(m.cost, 3), "kwh": round(m.kwh, 2), "kept": round(m.kept(price), 3), "sold_kwh": round(m.sold, 2), "soc_pct": round(m.soc * 100, 1),
                    "ev_pct": round(m.ev * 100, 1), "T": r.get("T"), "hp_w": r.get("hp_el_w"), "grid_w": round(m.grid_w),
                    "battery_w": round(m.bat_w), "ev_w": round(m.ev_w),
                    "hp_kwh": round(cum["hp_kwh"] - self.zero[kind]["hp_kwh"], 2),
                    "cold_kh": round(cum["kh_under"] - self.zero[kind]["kh_under"], 2)}
        stored = self.mpc.kept(price) - self.base.kept(price)
        return {"since": self.start + self.history * STEP_S, "with": one(self.mpc, "mpc"), "without": one(self.base, "base"),
                "stored_eur": round(stored, 3), "saved_eur": round(self.base.cost - self.mpc.cost + stored, 3)}

    def twin_file(self):
        keys = ["t", "price", "t_out"] + [f"{k}_{w}" for w in ("with", "without")
                                          for k in ("cost", "grid", "hp", "soc", "ev", "temp")]
        return {"since": self.start + self.history * STEP_S, "keys": keys, "rows": self.log}


def write_json(path, obj):
    """Replace a file in one step: a reader sees the old or the new one, never half of it."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, allow_nan=False)
    for attempt in range(20):
        try:
            return os.replace(tmp, path)
        except PermissionError:           # Windows: the server is reading it right now
            time.sleep(.01 * (attempt + 1))
    os.replace(tmp, path)


def serve(out_dir, speed=900.0, lang="en", seed=20261213, scenario=None, stdin=sys.stdin, days=DAYS, history=HISTORY,
          house_file=None):
    """Run the house until ``stdin`` closes."""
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
    rev, error = int(REAL_TIME() * 1000), None

    def status(state):
        nonlocal rev
        rev += 1
        write_json(os.path.join(out_dir, "status.json"), clean({
            "state": state, "rev": rev, "t": house.now() + house.again, "at": REAL_TIME(), "speed": speed, "step_s": STEP_S,
            "cycle_s": round(house.cycle_s, 2), "seed": house.seed, "scenario": house.scenario, "lang": lang,
            "born": born, "twin": house.twin(), "error": error,
            "house": {"id": house.house["id"], "name": house.house["name"], "source": house.house["source"],
                      "battery": bool(house.house["battery_kwh"]), "car": bool(house.house["car_kwh"])}}))

    def publish_now():
        for name, obj in house.files().items():
            write_json(os.path.join(out_dir, name), obj)
        status("running" if speed else "paused")

    house, born = None, 0                                    # ``born`` counts the houses: a new one starts over
    with R.sim_clock() as clk:
        def build(controls=None):
            nonlocal house, born
            born += 1
            chosen = houses.load(house_file) if house_file else None
            house = LocalHouse(seed, scenario, lang, days, history, controls, chosen)
            write_json(os.path.join(out_dir, "house_now.json"), house.house)     # for the library: the chosen one can change meanwhile
            status("starting")
            house.warm_up(clk)
            clk["t"] = house.now()
            house.plan()
            publish_now()

        build()
        due = time.monotonic() + (STEP_S / speed if speed else 0.0)
        while True:
            try:
                msg = inbox.get(timeout=max(0.0, due - time.monotonic()) if speed else None)
            except queue.Empty:
                house.record()
                house.advance()
                if house.over:
                    build(house.controls)
                clk["t"] = house.now()
                house.plan()
                publish_now()
                due = max(due + STEP_S / speed, time.monotonic())        # never pile up when planning is slower
                continue
            replan, start = False, None
            while True:                                      # everything that is waiting, then plan once
                if msg is None:
                    return
                error = None
                if msg.get("cmd") == "call":
                    try:
                        apply_call(house.controls, str(msg.get("domain")), str(msg.get("service")), msg.get("data") or {})
                        replan = True
                    except CallError as err:
                        error = str(err)
                elif msg.get("cmd") == "speed":
                    speed = float(np.clip(float(msg.get("x") or 0.0), 0.0, MAX_SPEED))
                    due = time.monotonic() + (STEP_S / speed if speed else 0.0)
                elif msg.get("cmd") == "reset":
                    start = msg
                try:
                    msg = inbox.get_nowait()
                except queue.Empty:
                    break
            if start is not None:
                seed, scenario = int(start.get("seed", seed)), start.get("scenario", scenario)
                build()
                due = time.monotonic() + (STEP_S / speed if speed else 0.0)
            elif replan:
                house.replan()
                publish_now()
            else:
                status("running" if speed else "paused")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="moprecont-house", description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="directory for the page data")
    ap.add_argument("--speed", type=float, default=900.0, help="simulated seconds per second, 0 = paused")
    ap.add_argument("--lang", choices=sorted(houses.LANGS), default="en", help="names of the rooms in the example house")
    ap.add_argument("--house", default=None, help="JSON file with the house; read again at every new start")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--scenario", default=None)
    args = ap.parse_args(argv)
    if not 0 <= args.speed <= MAX_SPEED:
        ap.error(f"--speed must be between 0 and {MAX_SPEED:.0f}")
    serve(args.out, args.speed, args.lang, args.seed, args.scenario, house_file=args.house)
    return 0


if __name__ == "__main__":
    sys.exit(main())
