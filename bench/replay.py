"""Offline replay: a seeded, fully synthetic (anonymised) history replayed through the engine,
cycle by cycle, with production invariants asserted and a report written.

No network, no FMU, no real household data — every series is generated from the seed and all
config constants (room areas, device capacities, fuse, tariffs, location) are synthetic
placeholders. The synthetic year includes logical device
profiles — heat pump (4.3 kW thermal, weather curve), EV (75 kWh, weekday-evening sessions)
and a 10 kWh home battery (PV-surplus charging, evening discharge) — so the battery/EV/HP
control paths are exercised for the whole year. Missing device data (sensor outages) is
still emitted on some stretches: the engine's no_reading/fallback paths cover those, and the
invariants are only asserted where the data exists.

Run on your own hardware, e.g. a full year at hourly steps (8760 cycles):

    python -m bench.replay --days 365 --step-s 3600 --out /tmp/replay_year.json
    python -m bench.replay --days 14  --step-s 900  --out /tmp/replay_14d.json   # quick check
    python -m bench.replay --days 365 --step-s 3600 --workers 24 --live bench/live.jsonl \
        --out /tmp/replay_year.json                                        # parallel, live feed

With --workers > 1 the days are replayed on several processes and published in chronological order.
One pass without the plan search finds the engine state every day starts from, so the results are
the same for any number of workers (see replay_days).

Report: per-cycle invariants + window KPIs (cost plan vs baseline, comfort Kh, fuse headroom,
backup incidents).

The engine runs on a simulated clock (``sim_clock``) starting 1 January: every cycle sees its own
replay time, so a replay is deterministic and the forecasts line up with the engine's "now". The
hourly 7-day outlook is off unless --outlook. By default room temperatures are fixed readings: this
is an invariant and robustness harness, not a performance benchmark. Opt-in --thermal instead runs
independent baseline/MPC RC-plant states and reports realized electric cost and comfort; it requires
one worker and a step size that is a multiple of 900 seconds. Run from the repo root with
PYTHONPATH=src, or install moprecont[replay] and use the moprecont-replay command.
"""
import argparse
import json
import multiprocessing
import os
import pickle
import threading
import time
from collections import deque
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np

from bench import houses, run_pages
from bench.house_memory import Learner
from bench import weather
from bench.thermal_replay import TRUE_PLANT, ThermalReplay
from moprecont import controls, simcase
from moprecont.core import mpc_core as mc
from moprecont.engine import EngineCore
from moprecont.house import StatesView, effective_config


class S:
    def __init__(self, entity_id, state, **attrs):
        self.entity_id, self.state, self.attributes = entity_id, state, attrs


class Entry:
    entry_id = "REPLAY"

    def __init__(self, data):
        self.data, self.options = data, {}


ROOMS = [
    ("Living room", 0, "climate.livingroom", 14.8, 80, ["kitchen"]),
    ("kitchen", 0, "climate.kitchen", 11.6, 60, ["Living room"]),
    ("bedroom", 1, "climate.bedroom", 10.0, 45, ["study"]),
    ("study", 1, "climate.study", 9.0, 40, ["bedroom"]),
    ("bathroom", 1, "sensor.bathroom_temperature", None, None, ["study"]),
]

DATA = {
    "rooms": [{"name": n, "floor": f, "controlled": e.startswith("climate."),
               **({"climate": e, "envelope": env, "emitter": em} if e.startswith("climate.") else {"sensor": e}),
               "neighbours": nb} for n, f, e, env, em, nb in ROOMS],
    "house": {"floor_envelope": 2.9, "calibration": 1.0},
    "t_out": "sensor.garden_temperature",
    "weather": "weather.forecast_home",
    "price": "sensor.price_with_forecast",
    "hp_power": "sensor.heat_pump_power",
    "hp_capacity_kw": "sensor.heat_pump_capacity",
    "hp_outlet": "sensor.heat_pump_outlet_temperature",
    "supply_setpoint": "number.heat_pump_supply_setpoint",
    "supply_baseline": "sensor.boiler_setpoint",
    "dhw_tank": "sensor.heat_pump_tank_temperature",
    "dhw": "binary_sensor.heat_pump_producing_hot_water",
    "master": "climate.master",
    "ventilation": "sensor.ventilation_rate",
    "solcast_now": "sensor.solcast_power_now",
    "internal_gains": ["sensor.internal_heat_input"],
    "presence": ["person.resident_1"],
    "presence_away_k": 2.0, "presence_away_hours": 8.0,
    "grid_status": "binary_sensor.grid_status",
    "grid_power": "sensor.grid_import_power",
    "extras": {"ev": {
        "power": "sensor.ev_charger_power", "soc": "sensor.ev_soc",
        "current": "number.ev_charger_current", "connected": "binary_sensor.ev_connected",
        "capacity_kwh": 75.0, "phases": 3, "volt": 230.0, "min_a": 6.0, "max_a": 16.0,
    }},
    "battery_capacity_kwh": 10.0,
    "battery_max_w": 5000.0,
    "battery_soc": "sensor.battery_soc",
    "main_fuse_a": 25.0, "main_phases": 3, "main_volt": 230.0,
}

DEVICE_ENTITIES = {
    "dhw": {
        "entity": "number.synthetic_dhw_setpoint",
        "toggle": "switch.mpc_heating_boiler_actief",
        "tank": "sensor.heat_pump_tank_temperature",
        "plan": "switch.mpc_heating_tapwater_plan",
        "ready_by": "time.mpc_heating_tapwater_klaar",
        "until": "time.mpc_heating_tapwater_tot",
        "ready_by_weekend": "time.mpc_heating_tapwater_klaar_weekend",
        "until_weekend": "time.mpc_heating_tapwater_tot_weekend",
        "showers": "number.mpc_heating_tapwater_douches",
        "minutes": "number.mpc_heating_tapwater_minuten",
        "hp_max_c": "number.mpc_heating_tapwater_max",
        "floor_c": "number.mpc_heating_tapwater_grens",
    },
    "ventilation": {
        "entity": "fan.synthetic_ventilation",
        "toggle": "switch.mpc_heating_fan_control",
        "co2": "sensor.synthetic_co2",
        "co2_guard": ["sensor.synthetic_co2"],
        "rh_guard": "sensor.synthetic_rh_delta",
        "air_mode": "select.mpc_heating_lucht",
    },
    "cooling": {
        "climate": "climate.synthetic_hp",
        "setpoint": "number.synthetic_cooling_supply",
        "t_indoor": "sensor.synthetic_indoor_temperature",
        "rh_indoor": "sensor.synthetic_indoor_rh",
        "cv_modus": "select.mpc_heating_cv_modus",
    },
    "blinds": {
        "entity": "cover.synthetic_blinds",
        "toggle": "switch.mpc_heating_blinds_control",
    },
}

FUSE_W = 25.0 * 3 * 230.0
BATTERY_MAX_W = 5000.0
START = float(weather.FIRST)        # 2026-01-01 00:00 UTC: a replay starts on 1 January, unless its case names a month


@contextmanager
def sim_clock():
    """Patch time.time / time.localtime() so the engine runs on replay time; set clk["t"] per cycle."""
    clk = {"t": None}
    real_time, real_local = time.time, time.localtime
    time.time = lambda: real_time() if clk["t"] is None else clk["t"]
    time.localtime = lambda t=None: real_local(time.time() if t is None else t)
    try:
        yield clk
    finally:
        time.time, time.localtime = real_time, real_local

BENCH_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GOALS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goals.json")
DEFAULT_GOALS = simcase.DEFAULT_GOALS


def load_case():
    try:
        with open(os.environ.get("MOPRECONT_REPLAY_GOALS", GOALS_PATH)) as f:
            raw = json.load(f)
    except FileNotFoundError:
        return simcase.default_case()
    return simcase.normalize_case(raw)


def load_during(first):
    """The case as it is now, with the weather the run began with: a calendar cannot jump."""
    case = {**load_case(), "weather": first.get("weather")}
    if case["weather"] is None:
        del case["weather"]
    return case


def load_goals():
    return simcase.legacy_goals(load_case())


def scenario_settings(name):
    if not name:
        return None, None
    from bench.scenarios import get_scenario, price_profile
    scenario = get_scenario(name)
    return price_profile(scenario), {"name": name, "tags": scenario.get("tags", [])}


def year_sizes(house=None):
    """What stands in the house and how much it needs; without a house the sizes this replay always had."""
    if house is None:
        return {"pv": 3900.0, "use": 1.0, "car": 75.0, "car_w": 7200.0, "ua": 170.0, "hp_w": 4300.0, "bat": 10.0, "bat_w": 5000.0}
    return {"pv": house["pv_kwp"] * 1000.0, "use": house["use_kwh"] / houses.DEMO_USE_KWH, "car": house["car_kwh"],
            "car_w": house["car_kw"] * 1000.0, "ua": houses.loss(house), "hp_w": house["heat_pump_kw"] * 1000.0,
            "bat": house["battery_kwh"], "bat_w": house["battery_kw"] * 1000.0}


def synthetic_year(days, step_s, seed=20261213, price_profile=None, house=None, case=None):
    """Seeded synthetic series for a full year: seasonal weather (cold winters, warm summers),
    dynamic tariffs with a daily peak, 3.9 kWp solar by season, base load with peaks, and
    logical device profiles — heat pump (4.3 kW th, weather curve, morning DHW), EV (75 kWh,
    weekday-evening 7.2 kW sessions) and a 10 kWh home battery (PV-surplus charge, evening
    discharge, 10 % floor). Deliberate sensor-outage stretches exercise the fallback paths.
    ``house`` (bench.houses) replaces those sizes by its own; the weather and the people stay. A ``case``
    with a ``weather`` starts in that month, with weather that has clouds, afternoons and perhaps a spell."""
    chosen = (case or {}).get("weather")
    size = year_sizes(house)
    rng = np.random.default_rng(seed)
    n = int(days * 86400 / step_s)
    hour = weather.first_day(case) * 24.0 + np.arange(n) * step_s / 3600.0
    hod = hour % 24
    doy = (hour / 24.0) % 365.0
    # seasonal outdoor temperature: cold in Jan, warm in Jul
    t_out = 9.0 + 9.0 * np.cos((doy - 15) / 365.0 * 2 * np.pi) * -1.0
    t_out += rng.normal(0, 1.5, n)
    t_out += -3.0 * np.exp(-(((doy - 350) % 365) ** 2) / 8.0)      # cold snap late Dec
    price = np.where((hod >= 17) & (hod < 21), 0.60, np.where((hod >= 7) & (hod < 23), 0.30, 0.15))
    price = np.where((hod >= 11) & (hod < 16) & (doy > 120) & (doy < 250), 0.02, price)  # cheap solar spring/summer
    price += rng.normal(0, 0.01, n)
    if price_profile is not None:   # scenario price (bench/data/days.json): tile the 24 h profile, no noise
        prof = np.asarray(price_profile, float)
        price = prof[(np.arange(n) * int(step_s) // 3600) % len(prof)]
    sun_elev = np.clip(np.sin((hod - 6) / 12 * np.pi), 0, None) * (hod >= 6) * (hod < 18)
    sun = sun_elev * np.clip(np.sin((doy - 80) / 365.0 * np.pi), 0.15, 1.0) * (1 + rng.normal(0, 0.05, n))
    solar = size["pv"] * sun
    air = weather.series(days, step_s, seed, weather.first_day(case), chosen["spell"]) if chosen else None
    if air:
        t_out = air["t_out"]
        solar, window_sun = weather.sun(hour, air["cloud"], house or {"pv_kwp": size["pv"] / 1000.0, "window_sun_w": 0.0})
    base = 400 + 500 * ((hod >= 7) & (hod < 9)) + 900 * ((hod >= 18) & (hod < 22)) + rng.normal(0, 40, n)
    base = base * size["use"]

    # --- EV: 75 kWh pack, ~3x/week a 14-24 kWh session at 7.2 kW (weekday evenings, some weekend midday)
    ev = np.zeros(n)
    per_day = int(86400 / step_s)
    cap_ev = size["car"] or 75.0
    for d in range(int(days)):
        k0 = d * per_day
        dow = d % 7
        if dow < 5 and rng.random() < 0.75:
            start_h = int(rng.integers(18, 21))
        elif dow >= 5 and rng.random() < 0.4:
            start_h = int(rng.integers(11, 15))
        else:
            continue
        energy = float(rng.uniform(14.0, 24.0))                   # kWh per session
        delivered = 0.0
        k = k0 + int(start_h * 3600 / step_s)
        while k < n and delivered < energy - 1e-9:
            ev[k] = size["car_w"]
            delivered += size["car_w"] / 1000.0 * step_s / 3600.0
            k += 1
    ev_soc = np.full(n, 0.35)
    soc = 0.35
    for k in range(n):                                            # SoC: rises while charging, drains slowly (driving)
        if ev[k] > 0:
            soc = min(0.95, soc + ev[k] * step_s / 3600.0 / cap_ev)
        else:
            soc = max(0.25, soc - 0.002 * step_s / 3600.0)
        ev_soc[k] = soc
    ev_off = (doy > 70) & (doy < 73)                              # charger offline 3 days in March
    ev = np.where(ev_off, 0.0, ev) if size["car"] else np.zeros(n)

    # --- heat pump: 4.3 kW thermal max, weather curve 35-47 C, COP ~ Carnot*0.42, morning DHW
    hp_off = (doy > 160) & (doy < 162)                            # HP sensors down 2 days in June
    ua = size["ua"]                                               # W/K whole-house loss coefficient
    q_th = np.clip(ua * (21.0 - t_out), 0.0, None) + np.where((hod >= 6) & (hod < 7), 900.0, 0.0)
    q_th = np.minimum(q_th, size["hp_w"])
    tw = 35.0 + np.clip(12.0 * (21.0 - t_out) / 26.0, 0.0, 12.0)
    cop = np.clip(0.42 * (tw + 273.15) / np.maximum(tw - t_out + 6.0, 1.0), 1.3, 8.0)
    hp_w = q_th / cop + 25.0                                      # + standby
    hp_out = tw + 3.0

    # --- home battery: 10 kWh, charge from PV surplus, discharge against the load, 10 % floor
    cap_b, eta_b, pmax_b = size["bat"], 0.95, size["bat_w"]
    load = base + hp_w + ev
    bat_p = np.zeros(n)
    bat_soc = np.zeros(n)
    soc_b = 0.60
    for k in range(n if cap_b else 0):
        net = load[k] - solar[k]                                  # >0: import needed from the grid
        if net <= 0.0 and soc_b < 0.98:
            p = min(pmax_b, -net)
            soc_b = min(0.98, soc_b + p * eta_b * step_s / 3600.0 / cap_b)
            bat_p[k] = p                                           # positive = charging (grid import)
        elif net > 0.0 and soc_b > 0.10:
            p = min(pmax_b, net)
            soc_b = max(0.10, soc_b - p * step_s / 3600.0 / (cap_b * eta_b))
            bat_p[k] = -p                                          # negative = discharging
        bat_soc[k] = soc_b
    grid = load - solar + bat_p                                     # grid import (negative = export)
    occupied = ((hod >= 7) & (hod < 9)) | ((hod >= 17) & (hod < 23))
    co2 = 700 + 500 * occupied + 120 * np.sin(hour / 24 * 2 * np.pi) \
        + 250 * np.exp(-((hod - 8) / 1.5) ** 2)
    rh_delta = 3 + 14 * np.exp(-((hod - 7.5) / 1.0) ** 2)
    indoor_temp = 21 + np.clip(t_out - 10, 0, 12) * 0.8
    indoor_rh = np.clip(45 + 4 * (t_out <= 15) + 4 * np.sin(hour / 24 * 2 * np.pi), 30, 70)

    more = {} if house is None else {"window_sun": np.clip(house["window_sun_w"] * sun if air is None else window_sun, 0, None)}
    return {**more, "n": n, "t_out": t_out, "price": price, "solar": np.clip(solar, 0, None),
            "base": np.clip(base, 0, None), "ev": ev, "hp_off": hp_off, "hp_w": hp_w,
            "hp_out": hp_out, "ev_soc": ev_soc, "bat_soc": bat_soc, "bat_p": bat_p, "grid": grid,
            "co2": co2, "rh_delta": rh_delta, "indoor_temp": indoor_temp, "indoor_rh": indoor_rh}


SOURCE = "moprecont (replay)"


class ReplayEngine(EngineCore):
    device_entities = DEVICE_ENTITIES
    scout = False       # run cycles without the plan search: the same state for a fraction of the time

    def __init__(self, data=None, outlook=False, house=None):
        # location is a generic NL grid point, not a real coordinate; all constants below are
        # synthetic placeholders (house geometry, device sizes, tariffs), not real household data
        data = data or DATA
        super().__init__(effective_config(Entry(data if house is None else houses.engine_config(house, data))), location=(52.0, 7.0))
        self.home, self.bat_w, self.fuse_w = house, BATTERY_MAX_W, FUSE_W
        if house is not None:
            houses.apply_model(self, house)
            self.bat_w, self.fuse_w = house["battery_kw"] * 1000.0, house["fuse_a"] * house["phases"] * 230.0
        self.table, self.past = {}, {}
        # the model is the building a few percent off, as after a nightly fit; unmarked, the pages would say that nothing steers
        self._track["fitted"], self.last_fit = True, {"time": time.strftime("%Y-%m-%d %H:%M", time.localtime(START)), "epoch": START, "reason": "start of the run"}
        self.outlook = outlook
        self.set_states(self.table)

    def _live_states(self):
        return StatesView(self.table)

    @property
    def plan_passes(self):
        return 0 if self.scout else super().plan_passes

    @property
    def outlook_seed(self):
        return int(time.time())     # the replayed moment: another draw every hour, the same in every run

    def new_day(self):
        """Forget the previous plan and outlook, so a day can be replayed on its own."""
        self._prev_dec = None
        self._act.update(outlook=None, outlook_t=0.0)
        self._track.pop("outlook_state", None)

    def snapshot(self):
        """The engine as it is now, to continue from in another process (searching plans again)."""
        scout, self.scout = self.scout, False
        try:
            return pickle.dumps(self, pickle.HIGHEST_PROTOCOL)
        finally:
            self.scout = scout

    def _network_block(self, out, inp, summary, cfg):
        return None if self.scout else super()._network_block(out, inp, summary, cfg)

    def _maybe_outlook(self, cfg, summary):
        # the 7-day outlook (ensemble + profile comparison) takes a second or more; off unless asked for
        if self.outlook and not self.scout:
            super()._maybe_outlook(cfg, summary)
        else:
            summary["outlook"] = None


def check(out, bat_w=BATTERY_MAX_W, fuse_w=FUSE_W):
    """The production invariants on one cycle's output; returns the names that failed."""
    bad = []
    bat = out.get("battery") or {}
    pw = (bat.get("now") or {}).get("power_w")
    if pw is not None and abs(float(pw)) > bat_w + 1e-6:
        bad.append("battery_power")
    if pw is not None and float(pw) > fuse_w:
        bad.append("fuse")
    s = out.get("series") or {}
    sp, lo = s.get("sp"), s.get("lower")
    if sp is not None and lo is not None and out.get("setpoints"):
        sp, lo = np.asarray(sp, float), np.asarray(lo, float)
        pref = np.array([out["setpoints"][z] for z in out["setpoints"]], float)
        if (sp < lo - 1e-6).any():
            bad.append("comfort_lo")
        if sp.shape[0] == pref.shape[0] and (sp > pref[:, None] + 0.9 + 1e-6).any():
            bad.append("comfort_hi")     # raise_max 0.5 + learning headroom 0.4
    return bad


def replay(days, step_s, seed=20261213, outlook=False, progress=None, goals=None, thermal=False, house=None):
    """Replay ``days`` of synthetic history on a simulated clock with fixed goals (default
    DEFAULT_GOALS, not the configured goals file); returns (engine, outputs, series)."""
    case = simcase.normalize_case(goals)
    profile, _ = scenario_settings(case.get("scenario"))
    Y = synthetic_year(days, step_s, seed, price_profile=profile, house=house, case=case)
    began = weather.start(case)
    g = simcase.legacy_goals(case)
    eng = ReplayEngine(outlook=outlook, house=house)
    eng.t0 = began
    thermal_run = ThermalReplay(eng, step_s, seed) if thermal else None
    eng.thermal_replay = thermal_run
    outs = []
    with sim_clock() as clk:
        for k in range(Y["n"]):
            now = began + k * step_s
            clk["t"] = now
            states_at(eng, now, Y, k, step_s, g, case)
            if thermal_run is not None:
                thermal_run.update_states(Y, k, case, now)
                in_charge(eng, thermal_run.answers)
            out = eng.run_cycle()
            if thermal_run is not None and "error" not in out:
                try:
                    out["realized"] = thermal_run.step(out, Y, k, float(Y["price"][k]))
                    out["thermal_mode"] = "independent"
                except Exception as err:
                    out = {"error": f"thermal replay: {err}"}
            outs.append(out)
            if progress:
                progress(k, Y["n"], outs[-1])
    return eng, outs, Y


def device_states_at(case, Y, i):
    devices = case["devices"]
    states = {}
    dhw = devices["dhw"]
    if dhw["enabled"]:
        m = DEVICE_ENTITIES["dhw"]
        measured = min(max(50.0, dhw["min_c"]), dhw["max_c"])
        states.update({
            m["entity"]: S(m["entity"], str(measured), min=dhw["min_c"], max=dhw["max_c"]),
            m["toggle"]: S(m["toggle"], "on"),
            m["plan"]: S(m["plan"], "on" if dhw["plan_enabled"] else "off"),
            m["ready_by"]: S(m["ready_by"], dhw["ready_by"]),
            m["until"]: S(m["until"], dhw["until"]),
            m["ready_by_weekend"]: S(m["ready_by_weekend"], dhw["ready_by_weekend"] or "unknown"),
            m["until_weekend"]: S(m["until_weekend"], dhw["until_weekend"] or "unknown"),
            m["showers"]: S(m["showers"], str(dhw["showers"])),
            m["minutes"]: S(m["minutes"], str(dhw["minutes"])),
            m["hp_max_c"]: S(m["hp_max_c"], str(dhw["hp_max_c"])),
            m["floor_c"]: S(m["floor_c"], str(dhw["floor_c"])),
        })
    ventilation = devices["ventilation"]
    if ventilation["enabled"]:
        m = DEVICE_ENTITIES["ventilation"]
        states.update({
            m["entity"]: S(m["entity"], "on", percentage=35),
            m["toggle"]: S(m["toggle"], "on"),
            m["co2"]: S(m["co2"], f"{Y['co2'][i]:.0f}", unit_of_measurement="ppm"),
            m["rh_guard"]: S(m["rh_guard"], f"{Y['rh_delta'][i]:.1f}", unit_of_measurement="%"),
            m["air_mode"]: S(m["air_mode"], ventilation["air_mode"]),
        })
    cooling = devices["cooling"]
    if cooling["enabled"]:
        m = DEVICE_ENTITIES["cooling"]
        measured = min(max(18.0, cooling["supply_min"]), cooling["supply_max"])
        states.update({
            m["climate"]: S(m["climate"], "heat"),
            m["setpoint"]: S(m["setpoint"], str(measured), min=cooling["supply_min"], max=cooling["supply_max"]),
            m["t_indoor"]: S(m["t_indoor"], f"{Y['indoor_temp'][i]:.1f}", unit_of_measurement="°C"),
            m["rh_indoor"]: S(m["rh_indoor"], f"{Y['indoor_rh'][i]:.1f}", unit_of_measurement="%"),
            m["cv_modus"]: S(m["cv_modus"], cooling["cv_mode"]),
        })
    blinds = devices["blinds"]
    if blinds["enabled"]:
        m = DEVICE_ENTITIES["blinds"]
        states.update({
            m["entity"]: S(m["entity"], "open", current_position=100),
            m["toggle"]: S(m["toggle"], "on"),
        })
    return states


def room_states(eng, wanted):
    """The rooms of the chosen house, near the temperature people want until a simulated building answers."""
    out = {}
    for j, r in enumerate(houses.ordered(eng.home)):
        entity = next(x for x in eng.house["rooms"] if x["name"] == r["name"])
        temp = r["wish"] - (0.0, 0.5, 0.2, 0.8)[j % 4]
        if entity.get("climate"):
            out[entity["climate"]] = S(entity["climate"], "heat", current_temperature=temp,
                                       temperature=float(wanted.get(r["name"], r["wish"])))
        elif entity.get("sensor"):
            out[entity["sensor"]] = S(entity["sensor"], f"{temp:.1f}")
    first = houses.ordered(eng.home)[0]
    out["climate.master"] = S("climate.master", "heat", current_temperature=first["wish"] - .4,
                              temperature=float(wanted.get(first["name"], first["wish"])))
    return out


def sun_forecast(Y, i, step_s, now):
    """The Solcast sensors of the coming week (half-hourly, kW) as {entity: State}.

    A forecast is not the truth: the further ahead, the more it leans on what is usual at that hour (the
    mean of the days around it), with a wider band. Tomorrow is three quarters right, next week is a guess."""
    per_day = max(1, int(round(86400 / step_s)))
    if "solar_usual" not in Y:
        days = int(np.ceil(Y["n"] / per_day))
        table = np.pad(np.asarray(Y["solar"], float), (0, days * per_day - Y["n"]), mode="edge").reshape(days, per_day)
        Y["solar_usual"] = np.stack([table[max(0, d - 5):d + 6].mean(axis=0) for d in range(days)]).reshape(-1)
    local = time.localtime(now)
    midnight = int(now - (local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec))
    names = ["forecast_today", "forecast_tomorrow", *(f"forecast_day_{d}" for d in range(3, 8))]
    ends = Y["n"] - 1
    out = {}
    for d, name in enumerate(names):
        rows = []
        for h in range(48):
            t = midnight + d * 86400 + h * 1800
            k = int(np.clip(i + (t - now) // step_s, 0, ends))
            sure = float(np.exp(-max(t - now, 0.0) / (3.5 * 86400)))
            usual, real = float(Y["solar_usual"][k]), float(Y["solar"][k])
            mid = sure * real + (1 - sure) * usual
            rows.append({"period_start": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(t)), "pv_estimate": round(mid / 1000, 4),
                         "pv_estimate10": round(mid * (.35 + .5 * sure) / 1000, 4), "pv_estimate90": round(mid * (1.5 - .4 * sure) / 1000, 4)})
        out["sensor.solcast_" + name] = S("sensor.solcast_" + name, f"{sum(r['pv_estimate'] for r in rows) / 2:.2f}", detailedForecast=rows)
    return out


def states_at(eng, now, Y, i, step_s, goals, case=None):
    case = case or simcase.normalize_case(goals)
    battery = case["devices"]["battery"]
    ev = case["devices"]["ev"]
    blinds = case["devices"]["blinds"]
    if blinds["enabled"]:
        zone_ids = {room["id"] for room in eng.house.get("rooms", [])}
        if blinds["zone"] not in zone_ids:
            raise ValueError(f"unknown blinds.zone {blinds['zone']}; expected one of {', '.join(sorted(zone_ids))}")
    config = simcase.engine_config(case, DEVICE_ENTITIES)
    extras = config.pop("extras", {})
    eng.cfg.update(config)
    for device in ("fan", "blinds", "cooling", "boiler"):
        eng.cfg.setdefault("extras", {}).pop(device, None)
    for device, values in extras.items():
        eng.cfg.setdefault("extras", {}).setdefault(device, {}).update(values)
    home = eng.home
    if home is not None:                      # the size of the battery belongs to the house, how to use it to the case
        if home["battery_kwh"]:
            eng.cfg.update(battery_capacity_kwh=home["battery_kwh"],
                           # a case that says nothing about the power has the standard 5 kW in it: then the house decides
                           **{k: eng.bat_w if eng.cfg[k] == BATTERY_MAX_W else min(eng.cfg[k], eng.bat_w)
                              for k in ("battery_max_w", "battery_max_discharge_w")})
        else:
            for key in [k for k in eng.cfg if k.startswith("battery_")]:
                eng.cfg.pop(key)
        if not home["car_kwh"]:
            eng.cfg["extras"].pop("ev", None)
    ev_config = eng.cfg["extras"].get("ev") or {"volt": 230.0, "phases": 3, "max_a": 16.0}
    hours = [time.strftime("%Y-%m-%dT%H:00:00+00:00", time.gmtime(now + 3600 * k)) for k in range(48)]
    # the step in which each of those hours begins (the present hour began up to three quarters ago)
    first = i - int(round(now % 3600 / step_s))
    at = [min(max(first + int(round(3600 * k / step_s)), 0), len(Y["price"]) - 1) for k in range(len(hours))]
    pf = [{"time": h, "value": round(float(Y["price"][j]), 4)} for j, h in zip(at, hours)]
    wf = [{"datetime": h, "temperature": round(float(Y["t_out"][j]), 2), "wind_speed": 12} for j, h in zip(at, hours)]
    hp_off = bool(Y["hp_off"][i])
    local = time.localtime(now)
    sp = {room: simcase.scheduled(case, room, wish, local.tm_wday, local.tm_hour * 60 + local.tm_min)
          for room, wish in {**({r["name"]: r["wish"] for r in home["rooms"] if r["heated"]} if home else {}), **goals["setpoints"]}.items()}
    indoor = float(Y["indoor_temp"][i]) if case["devices"]["cooling"]["enabled"] else 21.0
    current = {"Living room": indoor, "kitchen": indoor - 0.5,
               "bedroom": indoor - 0.2, "study": indoor - 0.8}
    rooms = room_states(eng, sp) if home is not None else {
        "climate.livingroom": S("climate.livingroom", "heat", current_temperature=current["Living room"], temperature=sp["Living room"]),
        "climate.kitchen": S("climate.kitchen", "heat", current_temperature=current["kitchen"], temperature=sp["kitchen"]),
        "climate.bedroom": S("climate.bedroom", "heat", current_temperature=current["bedroom"], temperature=sp["bedroom"]),
        "climate.study": S("climate.study", "heat", current_temperature=current["study"], temperature=sp["study"]),
        "climate.master": S("climate.master", "heat", current_temperature=20.6, temperature=sp["Living room"]),
        "sensor.bathroom_temperature": S("sensor.bathroom_temperature", "20.2"),
    }
    eng.table = {
        **rooms,
        "sensor.garden_temperature": S("sensor.garden_temperature", "unavailable" if hp_off else f"{Y['t_out'][i]:.1f}"),
        "weather.forecast_home": S("weather.forecast_home", "cloudy", temperature=round(float(Y["t_out"][i]), 1), forecast=wf),
        "sensor.price_with_forecast": S("sensor.price_with_forecast", f"{Y['price'][i]:.3f}", forecast=pf),
        "sensor.heat_pump_power": S("sensor.heat_pump_power", "unavailable" if hp_off else f"{Y['hp_w'][i]:.0f}"),
        "sensor.heat_pump_capacity": S("sensor.heat_pump_capacity", "unavailable" if hp_off else str(home["heat_pump_kw"] if home else 4.3)),
        "sensor.heat_pump_outlet_temperature": S("sensor.heat_pump_outlet_temperature", "unavailable" if hp_off else f"{Y['hp_out'][i]:.1f}"),
        "number.heat_pump_supply_setpoint": S("number.heat_pump_supply_setpoint", str(goals["hp_supply"]), min=20, max=55),
        "sensor.boiler_setpoint": S("sensor.boiler_setpoint", str(simcase.curve_supply(case, float(Y["t_out"][i])) or 36.5)),
        "sensor.heat_pump_tank_temperature": S("sensor.heat_pump_tank_temperature", "50"),
        "binary_sensor.heat_pump_producing_hot_water": S("binary_sensor.heat_pump_producing_hot_water", "off"),
        "sensor.ventilation_rate": S("sensor.ventilation_rate", f"{home['vent_m3h']:.0f}" if home else "120"),
        "sensor.solcast_power_now": S("sensor.solcast_power_now", f"{Y['solar'][i]:.0f}"),
        "sensor.internal_heat_input": S("sensor.internal_heat_input", f"{Y['base'][i]:.0f}"),
        "person.resident_1": S("person.resident_1", goals["presence"]),
        "switch.mpc_heating_preheat": S("switch.mpc_heating_preheat", "on" if goals["preheat"] else "off"),
        "switch.mpc_heating_precool": S("switch.mpc_heating_precool", "on" if goals["precool"] else "off"),
        "number.mpc_heating_anticipation_hours": S("number.mpc_heating_anticipation_hours", str(goals.get("anticipation_h", 120))),
        # the override switch means "someone is home" and wins over the person entity: "off" is away
        "switch.mpc_heating_presence_override": S("switch.mpc_heating_presence_override",
                                                  "on" if goals["presence"] == "home" else "off"),
        "number.mpc_heating_away_k": S("number.mpc_heating_away_k", str(goals["away_k"])),
        "number.mpc_heating_away_hours": S("number.mpc_heating_away_hours", str(goals["away_hours"])),
        "binary_sensor.grid_status": S("binary_sensor.grid_status", "on"),
        "sensor.grid_import_power": S("sensor.grid_import_power", f"{Y['grid'][i]:.0f}"),
        "sensor.ev_charger_power": S("sensor.ev_charger_power", f"{Y['ev'][i]:.0f}", unit_of_measurement="W"),
        "sensor.ev_soc": S("sensor.ev_soc", f"{Y['ev_soc'][i] * 100:.1f}", unit_of_measurement="%"),
        "number.ev_charger_current": S("number.ev_charger_current",
                                      f"{Y['ev'][i] / (ev_config['volt'] * ev_config['phases']):.2f}",
                                      min=0, max=ev_config["max_a"], unit_of_measurement="A"),
        "binary_sensor.ev_connected": S("binary_sensor.ev_connected", "on" if ev["connected"] else "off"),
        "sensor.battery_soc": S("sensor.battery_soc", f"{Y['bat_soc'][i] * 100:.1f}"),
        "switch.mpc_heating_battery_control": S("switch.mpc_heating_battery_control", "on" if battery["enabled"] else "off"),
        "select.mpc_heating_battery_mode": S("select.mpc_heating_battery_mode", battery["mode"]),
        "number.mpc_heating_battery_safety": S("number.mpc_heating_battery_safety", str(battery["safety_pct"])),
        "number.mpc_heating_battery_reserve_ev": S("number.mpc_heating_battery_reserve_ev", str(battery["reserve_ev_kwh"])),
        "number.mpc_heating_battery_reserve_flex": S("number.mpc_heating_battery_reserve_flex", str(battery["reserve_flex_kwh"])),
        "number.mpc_heating_battery_backup_hours": S("number.mpc_heating_battery_backup_hours", str(battery["backup_hours"])),
        "switch.mpc_heating_ev_control": S("switch.mpc_heating_ev_control", "on" if ev["enabled"] else "off"),
        "select.mpc_heating_ev_mode": S("select.mpc_heating_ev_mode", ev["mode"]),
        "time.mpc_heating_ev_ready": S("time.mpc_heating_ev_ready", ev["ready"]),
        "number.mpc_heating_ev_target": S("number.mpc_heating_ev_target", str(ev["target_pct"])),
        "number.mpc_heating_ev_min": S("number.mpc_heating_ev_min", str(ev["min_pct"])),
        "number.mpc_heating_ev_opportunistic": S("number.mpc_heating_ev_opportunistic", str(ev["opportunistic_pct"])),
        "number.mpc_heating_ev_cheap_price": S("number.mpc_heating_ev_cheap_price", str(ev["cheap_price"])),
        **{f"switch.mpc_heating_ev_day_{d}": S(f"switch.mpc_heating_ev_day_{d}", "on" if enabled else "off")
           for d, enabled in zip(("mon", "tue", "wed", "thu", "fri", "sat", "sun"), ev["days"])},
        **{e: S(e, str(value), **controls.attributes(e)) for e, value in (goals.get("controls") or {}).items()},
        **device_states_at(case, Y, i),
    }
    if home is not None:
        if home["pv_kwp"]:
            eng.table.update(sun_forecast(Y, i, step_s, now))
        for what, there in (("battery", home["battery_kwh"]), ("ev", home["car_kwh"])):
            if not there:
                for key in [k for k in eng.table if k.split(".")[1].startswith((what + "_", f"mpc_heating_{what}_"))]:
                    del eng.table[key]
    elif case.get("weather"):                          # the default house sees the sun coming too, for the blinds and the heat
        if not getattr(eng, "sun_known", False):
            eng._p["g"], eng.sun_known = eng._p["g"] * TRUE_PLANT["solar_gain"], True
        eng.table.update(sun_forecast(Y, i, step_s, now))
    eng.set_states(eng.table)


def network_summary(network):
    """The RC network of one cycle for the dashboard: temperatures, heat inputs and flows only (no
    history), so the plan file stays bounded. Flows in W, positive from ``a`` to ``b``."""
    if not network:
        return None
    return {"nodes": [{key: node.get(key) for key in ("id", "name", "T", "C", "tau_h", "controlled", "inputs")}
                      for node in network.get("nodes") or []],
            "edges": [{key: edge.get(key) for key in ("a", "b", "G", "kind", "flow")}
                      for edge in network.get("edges") or []],
            "T_out": network.get("T_out"), "T_attic": network.get("T_attic"), "H_tr": network.get("H_tr")}


def next_prediction(T, n_zones, step_s):
    """The plan's zone temperatures one replay step from now; ``T`` is on the engine's own time grid."""
    T = np.asarray(T, float)
    if T.shape[1] < 2:
        return None
    ahead = max(1, int(round(step_s / mc.DT)))
    return T[:n_zones, min(ahead, T.shape[1] - 1)].copy()


def in_charge(eng, yes):
    """HeatMind steers this house: devices move at once and not after the first hour of a plan, and it may try things to
    learn from. A replay in which nothing answers stays a plan on paper."""
    if yes:
        eng.table["switch.mpc_heating_active"] = S("switch.mpc_heating_active", "on")


def run_one(eng, clk, Y, k, step_s, case, thermal=None, learner=None):
    """One engine cycle on replay time; returns (output, realized) with ``realized`` in thermal mode."""
    now = weather.start(case) + k * step_s
    clk["t"] = now
    states_at(eng, now, Y, k, step_s, simcase.legacy_goals(case), case)
    if thermal is not None:
        thermal.update_states(Y, k, case, now)
    learning = learner is not None and bool(case["goals"].get("learn_days"))
    in_charge(eng, learning or thermal is not None and thermal.answers)
    if learner is not None:
        learner.before(now, case["goals"].get("learn_days"))
    out = eng.run_cycle()
    if "error" in out:
        return out, None
    run_pages.remember(eng, None if learning else eng.past)
    if thermal is None:
        return out, None
    try:
        began = dict(zip(thermal.room_names, map(float, thermal.x["mpc"])))
        realized = thermal.step(out, Y, k, float(Y["price"][k]))
        if learner is not None:
            learner.after(now, realized, began, Y, k)
        return out, realized
    except Exception as err:
        return {"error": f"thermal replay: {err}"}, None


def cycle_result(eng, out, realized, Y, k, step_s, case, live=True, learner=None):
    """What one cycle leaves behind, as far as it follows from that cycle alone: the feed row, the
    plan for the dashboard, the predicted temperatures, the KPIs and the failed invariants. Running
    totals need the cycles before it and are added in order by the Publisher."""
    now = weather.start(case) + k * step_s
    if "error" in out:
        return {"k": k, "error": out["error"], "row": {"k": k, "n": Y["n"], "t": round(now), "error": out["error"]}}
    result = {"k": k, "kpi": out.get("kpi") or {}, "bad": check(out, eng.bat_w, eng.fuse_w), "realized": realized}
    if not live:
        return result
    n = Y["n"]
    if run_pages.moment(k, n):
        result["pages"] = run_pages.pack(run_pages.files(
            eng, out, True, now, step_s, SOURCE, None if case["goals"].get("learn_days") and learner else eng.past))
    zone_names = [z["name"] for z in eng.house.get("zones", [])]
    s = out.get("series") or {}
    zsum = out.get("zones") or {}
    bat0 = out.get("battery") or {}
    ev0 = (out.get("extras") or {}).get("ev") or {}
    try:
        sp_now = [(zsum.get(nm) or {}).get("sp_now") for nm in zone_names]
    except Exception:
        sp_now = None
    try:
        lo_now = [float(np.asarray(s.get("lower"))[i][0]) for i in range(len(zone_names))] \
            if s.get("lower") is not None else None
        hi_now = [float(np.asarray(s.get("upper"))[i][0]) for i in range(len(zone_names))] \
            if s.get("upper") is not None else None
    except Exception:
        lo_now = hi_now = None
    row = result["row"] = {
        "k": k, "n": n, "t": round(now + step_s) if realized else round(now), "step_s": step_s,
        "t_out": round(float(Y["t_out"][k]), 2), "price": round(float(Y["price"][k]), 4),
        "solar": round(float(Y["solar"][k]), 0), "base": round(float(Y["base"][k]), 0),
        "ev": round(float(Y["ev"][k]), 0), "hp_off": bool(Y["hp_off"][k]),
        "measured": realized["mpc"]["T"] if realized else out.get("measured"),
        "setpoints": out.get("setpoints"),
        "sp_plan": sp_now, "lower": lo_now, "upper": hi_now,
        "sup_plan": out.get("sup_now"),
        "P_plan": (s.get("P") or [None])[0] if s.get("P") else None,
        "Tw_plan": (s.get("Tw") or [None])[0] if s.get("Tw") else None,
        "soc_pct": round(float(Y["bat_soc"][k]) * 100, 1),
        "ev_w": round(float(Y["ev"][k]), 0),
        "hp_meas_w": round(float(Y["hp_w"][k]), 0),
        "bat_p": round(float(Y["bat_p"][k]), 1),
        "battery_w": (bat0.get("now") or {}).get("power_w"),
        "grid_w": round(float(Y["grid"][k]), 0),
        "fuse_w": eng.fuse_w,
        "kpi": out.get("kpi"),
        "incidents": len(eng._act.get("incidents") or []),
        "cycle_s": eng._act.get("cycle_s"),
        "gate_veto": out.get("gate_veto"),
        "no_reading": out.get("no_reading"),
        "case": {key: case[key] for key in ("schema_version", "case_id", "scenario")},
        "case_sha256": simcase.case_digest(case),
        "battery_telemetry": simcase.telemetry(case, bat0, now),
        "ev_telemetry": simcase.ev_telemetry(case, ev0),
        "goals": simcase.legacy_goals(case),
    }
    if eng.home is not None:
        row["goals"] = simcase.for_rooms(row["goals"], {r["name"] for r in eng.home["rooms"] if r["heated"]})
        wanted = row["goals"]["setpoints"]
        row["goals"]["setpoints"] = {r["name"]: wanted.get(r["name"], r["wish"]) for r in houses.ordered(eng.home) if r["heated"]}
        row["house"] = {"name": eng.home["name"], "id": eng.home["id"]}
    device_telemetry = simcase.capability_telemetry(case, out.get("extras"))
    if device_telemetry:
        row["device_telemetry"] = device_telemetry
    # heat-pump performance from the plan series: P (el W), cop, Tw per horizon step
    try:
        P = np.asarray(s.get("P"), float) if s.get("P") is not None else None
        cop_s = np.asarray(s.get("cop"), float) if s.get("cop") is not None else None
        Tw = np.asarray(s.get("Tw"), float) if s.get("Tw") is not None else None
        if P is not None and P.size:
            row["hp_el_w"] = round(float(P.flat[0]), 1)
            if cop_s is not None and cop_s.size:
                row["cop_now"] = round(float(cop_s.flat[0]), 2)
                row["hp_th_w"] = round(float(P.flat[0]) * float(cop_s.flat[0]), 1)
        if Tw is not None and Tw.size:
            row["tw_now"] = round(float(Tw.flat[0]), 1)
        Pb = np.asarray(s.get("P_base"), float) if s.get("P_base") is not None else None
        if Pb is not None and Pb.size:
            row["hp_base_w"] = round(float(Pb.flat[0]), 1)
            row["grid_base_w"] = round(float(Y["base"][k]) + float(Pb.flat[0])
                                       + float(Y["ev"][k]) - float(Y["solar"][k]), 0)
    except Exception:
        pass
    if learner is not None and case["goals"].get("learn_days"):
        row["learning"] = {"every_days": case["goals"]["learn_days"], "fits": len(learner.fits), "last": learner.fits[-1] if learner.fits else None}
    if realized is not None:
        row.update({
            "thermal_mode": "independent",
            "base_measured": realized["base"]["T"],
            "realized": realized,
            "sup_plan": realized["mpc"]["sup"],
            "hp_el_w": realized["mpc"]["hp_el_w"],
            "hp_meas_w": realized["mpc"]["hp_el_w"],
            "hp_th_w": realized["mpc"]["q"],
            "hp_base_w": realized["base"]["hp_el_w"],
            "grid_w": realized["mpc"]["P"],
            "grid_base_w": realized["base"]["P"],
            "cop_now": realized["mpc"]["cop"],
            "tw_now": realized["mpc"]["Tw"],
        })
    result["measured"] = [(out.get("measured") or {}).get(nm) for nm in zone_names]
    # the full plan horizon goes to a separate single-line file (the dashboard only needs the latest)
    if s.get("T") is not None:
        try:
            Tarr = np.asarray(s["T"], float)
            nz = len(zone_names)
            result["predicted"] = next_prediction(Tarr, nz, step_s)
            sparr = np.asarray(s["sp"], float) if s.get("sp") is not None else None
            plan = {"k": k, "n": n, "t": round(now),
                    "T_plan": [[round(float(v), 2) for v in Tarr[i, :]] for i in range(min(nz, Tarr.shape[0]))]}
            if sparr is not None:
                plan["sp_series"] = [[round(float(v), 2) for v in sparr[i, :]] for i in range(min(nz, sparr.shape[0]))]
            heat = network_summary(out.get("network"))
            if heat is not None:
                plan["network"] = heat
            if out.get("outlook") is not None:
                plan["outlook"] = out["outlook"]
            result["plan"] = plan
        except Exception:
            pass
    return result


class Publisher:
    """Takes the results in chronological order: running totals, the live feed and the report."""

    def __init__(self, live, n, step_s, began=START):
        self.n, self.step_s, self.live, self.began = n, step_s, live, began
        self.feed = open(live, "w") if live else None
        self.started = time.perf_counter()
        self.violations = {"errors": [], "battery_power": [], "fuse": [], "backup": [], "comfort_lo": [],
                           "comfort_hi": []}
        self.plan_kpi = {"cost_plan": 0.0, "cost_base": 0.0, "under_kh": 0.0}      # sums over the plan horizons
        self.total = dict(self.plan_kpi)                                           # realized in thermal mode
        self.published = 0
        self._predicted = None            # one-step-ahead prediction per zone (for residuals/RMSE)
        self._squares, self._n_res = 0.0, 0

    def add(self, results):
        """Publish consecutive cycles; the plan file only moves with the last one."""
        plan = None
        lines = []
        for r in results:
            if "error" in r:
                print(f"cycle {r['k']}: ERROR {r['error']}")
                self.violations["errors"].append((r["k"], r["error"]))
                lines.append(r["row"])
            else:
                realized = r["realized"]
                for total, kpi in (("cost_plan", "cost_plan"), ("cost_base", "cost_base"), ("under_kh", "under_kh_plan")):
                    self.plan_kpi[total] += float(r["kpi"].get(kpi) or 0.0)
                self.total = dict(self.plan_kpi) if realized is None else {
                    "cost_plan": float(realized["mpc"]["cost_cum"]), "cost_base": float(realized["base"]["cost_cum"]),
                    "under_kh": float(realized["mpc"]["under_kh_cum"])}
                if self.feed:
                    digits = 2 if realized is None else 6
                    r["row"].update({
                        "cost_plan": round(self.total["cost_plan"], digits),
                        "cost_base": round(self.total["cost_base"], digits),
                        "viol": {name: len(where) for name, where in self.violations.items()},
                        "elapsed_s": round(time.perf_counter() - self.started, 1), **self._residuals(r)})
                    lines.append(r["row"])
                    plan = r.get("plan") or plan
                for name in r["bad"]:
                    self.violations[name].append(r["k"])
            if "pages" in r and self.live:
                run_pages.keep(self.live + ".pages", r["k"], round(self.began + r["k"] * self.step_s), r["pages"])
            self.published = r["k"] + 1
            if r["k"] % 24 == 0:
                print(f"cycle {r['k']}/{self.n}: cost_plan so far {self.total['cost_plan']:.2f} EUR vs base "
                      f"{self.total['cost_base']:.2f} ({time.perf_counter() - self.started:.0f}s elapsed)", flush=True)
        if self.feed:
            self.feed.write("".join(json.dumps(line) + "\n" for line in lines))
            self.feed.flush()
            if plan is not None:
                with open(self.live + ".plan.tmp", "w") as f:
                    f.write(json.dumps(plan) + "\n")
                os.replace(self.live + ".plan.tmp", self.live + ".plan")

    def _residuals(self, r):
        """Measured now minus what the previous cycle predicted for now, and the running RMSE per zone."""
        before = self._predicted
        if r.get("predicted") is not None:
            self._predicted = r["predicted"]
        if before is None:
            return {}
        res = [None if m is None or i >= len(before) else round(float(m) - float(before[i]), 3)
               for i, m in enumerate(r["measured"])]
        if all(v is None for v in res):
            return {}
        self._n_res += 1
        self._squares = self._squares + np.array([0.0 if v is None else v * v for v in res])
        return {"res": res, "rmse": [round(float(v), 3) for v in np.sqrt(self._squares / self._n_res)],
                "rmse_all": round(float(np.sqrt(self._squares.sum() / (self._n_res * len(res)))), 3)}

    def finish(self, args, scenario, workers, incidents, thermal=None, learner=None):
        """Write the report and the closing line of the feed; returns the report."""
        self.violations["backup"] = [x for x in incidents if x.get("kind") in ("power_cut", "doubt")]
        cost_plan, cost_base = self.total["cost_plan"], self.total["cost_base"]
        report = {
            "days": args.days, "step_s": args.step_s, "seed": args.seed, "cycles": self.published,
            "scenario": scenario, "workers": workers,
            "house": {"name": args.house["name"], "sha256": houses.digest(args.house)} if getattr(args, "house", None) else None,
            "seconds": round(time.perf_counter() - self.started, 1),
            "cost_plan": round(cost_plan, 2), "cost_base": round(cost_base, 2),
            "delta_cost_pct": round(100 * (cost_plan - cost_base) / max(cost_base, 1e-9), 2),
            "under_kh": round(self.total["under_kh"], 1),
            "violations": {name: where if len(where) < 20 else where[:20] + ["..."]
                           for name, where in self.violations.items()},
            "ok": not any(self.violations.values()),
        }
        if thermal is not None:
            report.update(thermal.report())
            if learner is not None and learner.fits:
                report["fits"] = learner.fits
            report["thermal"] = thermal.metadata()
            report["plan_horizon_kpi"] = {
                "cost_plan": round(self.plan_kpi["cost_plan"], 2),
                "cost_base": round(self.plan_kpi["cost_base"], 2),
                "under_kh": round(self.plan_kpi["under_kh"], 1),
                "semantics": "optimizer-horizon KPI only; not realized cost, savings or comfort",
            }
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        if self.feed:
            self.feed.write(json.dumps({"k": self.published, "n": self.n, "t": round(self.began + self.published * self.step_s),
                                        "done": True, "report": report}) + "\n")
            self.feed.close()
        return report


_WORKER = {}


def _worker_start(year, step_s, outlook, live):
    """Once per worker process: the same synthetic year, and a first engine that sets up the RC model."""
    # a killed replay must not leave workers behind that wait for work forever
    threading.Thread(target=lambda: (multiprocessing.parent_process().join(), os._exit(1)), daemon=True).start()
    days, seed, scenario, house, case = year
    ReplayEngine(outlook=outlook, house=house)
    _WORKER.update(Y=synthetic_year(days, step_s, seed, price_profile=scenario_settings(scenario)[0], house=house, case=case),
                   step_s=step_s, live=live)


def replay_day(snapshot, first, cases):
    """The cycles of one day, from the engine as it was at the start of that day."""
    eng, Y, step_s = pickle.loads(snapshot), _WORKER["Y"], _WORKER["step_s"]
    results = []
    with sim_clock() as clk:
        for k, case in enumerate(cases, first):
            out, _ = run_one(eng, clk, Y, k, step_s, case)
            results.append(cycle_result(eng, out, None, Y, k, step_s, case, _WORKER["live"]))
    return results, list(eng._act.get("incidents") or [])


def replay_days(args, Y, workers, publish):
    """Replay the year day by day on ``workers`` processes and publish the days in order.

    The measurements do not depend on the plans here, so neither does the state a day starts from.
    This process runs ahead through the year without the plan search (a scout) and hands each day,
    with the engine as it stood that morning, to a worker. Every day therefore starts without the
    previous day's plan as a first guess (and with --outlook without the previous outlook), for any
    number of workers: the results are the same on one core and on many. Returns the incidents."""
    step_s, n, live, first_case = args.step_s, Y["n"], bool(args.live), args.case
    per_day = max(1, int(round(86400 / step_s)))
    eng = ReplayEngine(outlook=args.outlook, house=args.house)
    eng.t0 = weather.start(first_case)
    if workers == 1 and not args.outlook:       # nothing to hand out: the scout's state is the engine's own
        with sim_clock() as clk:
            for k in range(n):
                if k % per_day == 0:
                    eng.new_day()
                case = load_during(first_case)
                out, _ = run_one(eng, clk, Y, k, step_s, case)
                publish([cycle_result(eng, out, None, Y, k, step_s, case, live)])
        return eng._act.get("incidents") or []

    eng.scout = True
    incidents, waiting = [], deque()

    def collect(wait):
        nonlocal incidents
        while waiting and (wait or waiting[0].done()):
            results, incidents = waiting.popleft().result()
            publish(results)
            wait = False

    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_start,
                               initargs=((args.days, args.seed, args.scenario, args.house, first_case), step_s, args.outlook, live))
    try:
        with sim_clock() as clk:
            for first in range(0, n, per_day):
                eng.new_day()
                snapshot = eng.snapshot()
                cases = []
                for k in range(first, min(first + per_day, n)):
                    cases.append(load_during(first_case))
                    run_one(eng, clk, Y, k, step_s, cases[-1])
                    collect(wait=False)
                waiting.append(pool.submit(replay_day, snapshot, first, cases))
                collect(wait=len(waiting) >= 2 * workers)      # not further ahead: changed goals must show soon
        while waiting:
            collect(wait=True)
    finally:
        pool.shutdown(cancel_futures=True)
    return incidents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--step-s", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default="replay_report.json")
    ap.add_argument("--live", default=None,
                    help="write one JSON line per cycle to this file (live dashboard feed, see bench/replay_live.html)")
    ap.add_argument("--workers", type=int, default=1,
                    help="replay the days on N worker processes (at most 75%% of the CPUs); same results, sooner")
    ap.add_argument("--outlook", action="store_true", help="also run the hourly 7-day outlook (slow)")
    ap.add_argument("--thermal", action="store_true",
                    help="independent base/MPC RC-plant trajectories with realized electric KPIs; requires one worker")
    ap.add_argument("--scenario", default=None,
                    help="named scenario from bench/data/days.json: its 24 h price profile replaces the "
                         "synthetic tariff (weather/solar/load stay synthetic). Default: synthetic tariff")
    ap.add_argument("--house", default=None, help="JSON file with the house to replay (bench.houses); default: the house this "
                                                  "replay always had")
    args = ap.parse_args()
    if args.house:
        try:
            args.house = houses.load(args.house)
        except (OSError, ValueError) as err:
            raise SystemExit(f"--house: {err}") from None
        if args.house is None:
            raise SystemExit("--house: no such file")
        print(f"house {args.house['name']}: {json.dumps(houses.facts(args.house))}")
    if args.thermal and args.workers != 1:
        raise SystemExit("--thermal requires --workers 1: plant trajectories are path-dependent")
    if args.thermal and (args.step_s <= 0 or args.step_s % 900 != 0):
        raise SystemExit("--thermal requires --step-s to be a positive multiple of 900")

    args.case = load_case()
    args.scenario = args.scenario or args.case.get("scenario")
    prof, sc_name = scenario_settings(args.scenario)
    if args.scenario:
        print(f"scenario {args.scenario} tags={sc_name['tags']} price: "
              f"min={prof.min():.3f} max={prof.max():.3f} mean={prof.mean():.3f} EUR/kWh")

    Y = synthetic_year(args.days, args.step_s, args.seed, price_profile=prof, house=args.house, case=args.case)
    workers = max(1, min(args.workers, int((os.cpu_count() or 4) * 0.75), Y["n"]))
    publisher = Publisher(args.live, Y["n"], args.step_s, weather.start(args.case))
    thermal, learner, incidents = None, None, []
    if args.thermal:                      # each cycle needs the temperatures the previous plan led to
        eng = ReplayEngine(outlook=args.outlook, house=args.house)
        eng.t0 = publisher.began
        thermal = eng.thermal_replay = ThermalReplay(eng, args.step_s, args.seed)
        learner = Learner(eng, thermal, args.step_s)
        with sim_clock() as clk:
            for k in range(Y["n"]):
                case = load_during(args.case)
                out, realized = run_one(eng, clk, Y, k, args.step_s, case, thermal, learner)
                publisher.add([cycle_result(eng, out, realized, Y, k, args.step_s, case, bool(args.live), learner)])
        incidents = eng._act.get("incidents") or []
    else:
        try:
            incidents = replay_days(args, Y, workers, publisher.add)
        except BrokenExecutor as err:     # a worker was killed (memory?): report what there is, and that it failed
            publisher.violations["errors"].append((publisher.published, f"worker process died: {err}"))
    report = publisher.finish(args, sc_name, workers, incidents, thermal, learner)
    print(json.dumps(report, indent=1))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
