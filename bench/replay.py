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

Run on your own hardware, e.g. a full year at hourly steps (8760 cycles, overnight):

    python -m bench.replay --days 365 --step-s 3600 --out /tmp/replay_year.json
    python -m bench.replay --days 14  --step-s 900  --out /tmp/replay_14d.json   # quick check
    python -m bench.replay --days 365 --step-s 3600 --workers 24 --live bench/live.jsonl \
        --out /tmp/replay_year.json                                        # parallel, live feed

With --workers > 1 the year is split into slices, each replayed by an independent worker process
(engine learning state resets at slice boundaries); live fragments are merged into --live and
the per-slice reports are summed into --out.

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
import os
import time
from contextlib import contextmanager

import numpy as np

from bench.runtime import replay_command
from bench.thermal_replay import ThermalReplay
from moprecont import simcase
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
    "weather_forecast": "weather.forecast_home",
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
START = 1767225600.0        # 2026-01-01 00:00 UTC: the replay starts on 1 January, whatever today is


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

GOALS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goals.json")
DEFAULT_GOALS = simcase.DEFAULT_GOALS


def load_case():
    try:
        with open(os.environ.get("MOPRECONT_REPLAY_GOALS", GOALS_PATH)) as f:
            raw = json.load(f)
    except FileNotFoundError:
        return simcase.default_case()
    return simcase.normalize_case(raw)


def load_goals():
    return simcase.legacy_goals(load_case())


def scenario_settings(name):
    if not name:
        return None, None
    from bench.scenarios import get_scenario, price_profile
    scenario = get_scenario(name)
    return price_profile(scenario), {"name": name, "tags": scenario.get("tags", [])}


def synthetic_year(days, step_s, seed=20261213, price_profile=None):
    """Seeded synthetic series for a full year: seasonal weather (cold winters, warm summers),
    dynamic tariffs with a daily peak, 3.9 kWp solar by season, base load with peaks, and
    logical device profiles — heat pump (4.3 kW th, weather curve, morning DHW), EV (75 kWh,
    weekday-evening 7.2 kW sessions) and a 10 kWh home battery (PV-surplus charge, evening
    discharge, 10 % floor). Deliberate sensor-outage stretches exercise the fallback paths."""
    rng = np.random.default_rng(seed)
    n = int(days * 86400 / step_s)
    hour = np.arange(n) * step_s / 3600.0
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
    solar = 3900.0 * sun_elev * np.clip(np.sin((doy - 80) / 365.0 * np.pi), 0.15, 1.0) * (1 + rng.normal(0, 0.05, n))
    base = 400 + 500 * ((hod >= 7) & (hod < 9)) + 900 * ((hod >= 18) & (hod < 22)) + rng.normal(0, 40, n)

    # --- EV: 75 kWh pack, ~3x/week a 14-24 kWh session at 7.2 kW (weekday evenings, some weekend midday)
    ev = np.zeros(n)
    per_day = int(86400 / step_s)
    cap_ev = 75.0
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
            ev[k] = 7200.0
            delivered += 7.2 * step_s / 3600.0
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
    ev = np.where(ev_off, 0.0, ev)

    # --- heat pump: 4.3 kW thermal max, weather curve 35-47 C, COP ~ Carnot*0.42, morning DHW
    hp_off = (doy > 160) & (doy < 162)                            # HP sensors down 2 days in June
    ua = 170.0                                                    # W/K whole-house loss coefficient
    q_th = np.clip(ua * (21.0 - t_out), 0.0, None) + np.where((hod >= 6) & (hod < 7), 900.0, 0.0)
    q_th = np.minimum(q_th, 4300.0)
    tw = 35.0 + np.clip(12.0 * (21.0 - t_out) / 26.0, 0.0, 12.0)
    cop = np.clip(0.42 * (tw + 273.15) / np.maximum(tw - t_out + 6.0, 1.0), 1.3, 8.0)
    hp_w = q_th / cop + 25.0                                      # + standby
    hp_out = tw + 3.0

    # --- home battery: 10 kWh, charge from PV surplus, discharge against the load, 10 % floor
    cap_b, eta_b, pmax_b = 10.0, 0.95, 5000.0
    load = base + hp_w + ev
    bat_p = np.zeros(n)
    bat_soc = np.zeros(n)
    soc_b = 0.60
    for k in range(n):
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

    return {"n": n, "t_out": t_out, "price": price, "solar": np.clip(solar, 0, None),
            "base": np.clip(base, 0, None), "ev": ev, "hp_off": hp_off, "hp_w": hp_w,
            "hp_out": hp_out, "ev_soc": ev_soc, "bat_soc": bat_soc, "bat_p": bat_p, "grid": grid,
            "co2": co2, "rh_delta": rh_delta, "indoor_temp": indoor_temp, "indoor_rh": indoor_rh}


class ReplayEngine(EngineCore):
    def __init__(self, data=None, outlook=False):
        # location is a generic NL grid point, not a real coordinate; all constants below are
        # synthetic placeholders (house geometry, device sizes, tariffs), not real household data
        super().__init__(effective_config(Entry(data or DATA)), location=(52.0, 7.0))
        self.table = {}
        self.outlook = outlook
        self.set_states(self.table)

    def _live_states(self):
        return StatesView(self.table)

    def _maybe_outlook(self, cfg, summary):
        # the 7-day outlook (ensemble + profile comparison) costs ~30 s; off unless asked for
        if self.outlook:
            super()._maybe_outlook(cfg, summary)
        else:
            summary["outlook"] = None


def check(out):
    """The production invariants on one cycle's output; returns the names that failed."""
    bad = []
    bat = out.get("battery") or {}
    pw = (bat.get("now") or {}).get("power_w")
    if pw is not None and abs(float(pw)) > BATTERY_MAX_W + 1e-6:
        bad.append("battery_power")
    if pw is not None and float(pw) > FUSE_W:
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


def replay(days, step_s, seed=20261213, outlook=False, progress=None, goals=None, thermal=False):
    """Replay ``days`` of synthetic history on a simulated clock with fixed goals (default
    DEFAULT_GOALS, not the configured goals file); returns (engine, outputs, series)."""
    case = simcase.normalize_case(goals)
    profile, _ = scenario_settings(case.get("scenario"))
    Y = synthetic_year(days, step_s, seed, price_profile=profile)
    g = simcase.legacy_goals(case)
    eng = ReplayEngine(outlook=outlook)
    eng.t0 = START
    thermal_run = ThermalReplay(eng, step_s) if thermal else None
    eng.thermal_replay = thermal_run
    outs = []
    with sim_clock() as clk:
        for k in range(Y["n"]):
            now = START + k * step_s
            clk["t"] = now
            states_at(eng, now, Y, k, step_s, g, case)
            if thermal_run is not None:
                thermal_run.update_states(Y, k)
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
    ev_config = eng.cfg["extras"]["ev"]
    hours = [time.strftime("%Y-%m-%dT%H:00:00+00:00", time.gmtime(now + 3600 * k)) for k in range(48)]
    pf = [{"time": h, "value": round(float(Y["price"][min(i + k, len(Y["price"]) - 1)]), 4)} for k, h in enumerate(hours)]
    wf = [{"datetime": h, "temperature": round(float(Y["t_out"][min(i + k, len(Y["t_out"]) - 1)]), 2), "wind_speed": 12}
          for k, h in enumerate(hours)]
    hp_off = bool(Y["hp_off"][i])
    sp = goals["setpoints"]
    indoor = float(Y["indoor_temp"][i]) if case["devices"]["cooling"]["enabled"] else 21.0
    current = {"Living room": indoor, "kitchen": indoor - 0.5,
               "bedroom": indoor - 0.2, "study": indoor - 0.8}
    eng.table = {
        "climate.livingroom": S("climate.livingroom", "heat", current_temperature=current["Living room"], temperature=sp["Living room"]),
        "climate.kitchen": S("climate.kitchen", "heat", current_temperature=current["kitchen"], temperature=sp["kitchen"]),
        "climate.bedroom": S("climate.bedroom", "heat", current_temperature=current["bedroom"], temperature=sp["bedroom"]),
        "climate.study": S("climate.study", "heat", current_temperature=current["study"], temperature=sp["study"]),
        "climate.master": S("climate.master", "heat", current_temperature=20.6, temperature=sp["Living room"]),
        "sensor.bathroom_temperature": S("sensor.bathroom_temperature", "20.2"),
        "sensor.garden_temperature": S("sensor.garden_temperature", "unavailable" if hp_off else f"{Y['t_out'][i]:.1f}"),
        "weather.forecast_home": S("weather.forecast_home", "cloudy", temperature=round(float(Y["t_out"][i]), 1), forecast=wf),
        "sensor.price_with_forecast": S("sensor.price_with_forecast", f"{Y['price'][i]:.3f}", forecast=pf),
        "sensor.heat_pump_power": S("sensor.heat_pump_power", "unavailable" if hp_off else f"{Y['hp_w'][i]:.0f}"),
        "sensor.heat_pump_capacity": S("sensor.heat_pump_capacity", "unavailable" if hp_off else "4.3"),
        "sensor.heat_pump_outlet_temperature": S("sensor.heat_pump_outlet_temperature", "unavailable" if hp_off else f"{Y['hp_out'][i]:.1f}"),
        "number.heat_pump_supply_setpoint": S("number.heat_pump_supply_setpoint", str(goals["hp_supply"]), min=20, max=55),
        "sensor.boiler_setpoint": S("sensor.boiler_setpoint", "36.5"),
        "sensor.heat_pump_tank_temperature": S("sensor.heat_pump_tank_temperature", "50"),
        "binary_sensor.heat_pump_producing_hot_water": S("binary_sensor.heat_pump_producing_hot_water", "off"),
        "sensor.ventilation_rate": S("sensor.ventilation_rate", "120"),
        "sensor.solcast_power_now": S("sensor.solcast_power_now", f"{Y['solar'][i]:.0f}"),
        "sensor.internal_heat_input": S("sensor.internal_heat_input", f"{Y['base'][i]:.0f}"),
        "person.resident_1": S("person.resident_1", goals["presence"]),
        "switch.mpc_heating_preheat": S("switch.mpc_heating_preheat", "on" if goals["preheat"] else "off"),
        "switch.mpc_heating_precool": S("switch.mpc_heating_precool", "on" if goals["precool"] else "off"),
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
        **device_states_at(case, Y, i),
    }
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


def chronological_prefix(records, start=0):
    while start in records:
        start += 1
    return start


def run_parallel(args, n, sc_name=None):
    """Split the year over --workers independent worker processes (each its own engine instance),
    merge their live JSONL fragments into args.live and sum the per-slice reports into args.out.
    Only the contiguous chronological prefix is published; future cycles and plans stay buffered.
    ``sc_name`` is the scenario label resolved in main() (workers are subprocesses, so it must be
    passed in explicitly; without it the report build raised NameError after all workers finished).
    """
    import os
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    nw = max(1, min(args.workers, int((os.cpu_count() or 4) * 0.75), n))
    edges = np.linspace(0, n, nw + 1).astype(int)
    live_path = args.live or os.path.join(os.getcwd(), "replay_live.jsonl")
    base = os.path.dirname(os.path.abspath(live_path)) or "."
    parts = [os.path.join(base, f".live.part{w}.jsonl") for w in range(nw)]
    reps = [os.path.join(base, f".report.part{w}.json") for w in range(nw)]
    env = dict(os.environ)
    pythonpath = [root, os.path.join(root, "src")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    procs = []
    for w in range(nw):
        cmd = replay_command(["--days", str(args.days), "--step-s", str(args.step_s),
                              "--seed", str(args.seed), "--slice", f"{edges[w]}:{edges[w + 1] - edges[w]}",
                              "--live", parts[w], "--out", reps[w]]) \
              + (["--outlook"] if args.outlook else []) \
              + (["--scenario", args.scenario] if getattr(args, "scenario", None) else [])
        with open(os.path.join(base, f".worker{w}.log"), "w") as log:
            procs.append(subprocess.Popen(cmd, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"[parallel] worker {w}: cycles {edges[w]}..{edges[w + 1] - 1}")
    merged, plan_best, published = {}, None, 0
    t_start = time.time()

    def absorb():
        nonlocal plan_best
        for w in range(nw):
            try:
                for ln in open(parts[w]):
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    merged[r.get("k", len(merged))] = ln
            except FileNotFoundError:
                pass
            try:
                for ln in open(parts[w] + ".plan"):
                    try:
                        r = json.loads(ln)
                        if plan_best is None or r.get("k", -1) > plan_best[0]:
                            plan_best = (r.get("k", -1), ln if ln.endswith("\n") else ln + "\n")
                    except Exception:
                        pass
            except FileNotFoundError:
                pass

    def flush():
        nonlocal published
        published = chronological_prefix(merged, published)
        tmp = live_path + ".tmp"
        with open(tmp, "w") as f:
            for k in range(published):
                f.write(merged[k] + "\n")
        os.replace(tmp, live_path)
        if plan_best is not None and plan_best[0] < published:
            with open(live_path + ".plan", "w") as f:
                f.write(plan_best[1])

    while any(p.poll() is None for p in procs):
        absorb()
        flush()
        print(f"[parallel] {published}/{n} cycles published, {len(merged) - published} buffered, "
              f"{time.time() - t_start:.0f}s elapsed")
        time.sleep(2)
    absorb()
    flush()
    for p in procs:
        p.wait()

    rep = {"days": args.days, "step_s": args.step_s, "seed": args.seed, "cycles": n, "scenario": sc_name,
           "workers": nw, "seconds": round(time.time() - t_start, 1), "parts": []}
    ok = True
    for w in range(nw):
        try:
            p = json.load(open(reps[w]))
        except Exception:
            p = {"ok": False, "violations": {"errors": [f"worker {w} produced no report"]}}
            ok = False
        rep["parts"].append(p)
        for key in ("cost_plan", "cost_base", "under_kh"):
            rep[key] = round(rep.get(key, 0.0) + float(p.get(key) or 0.0), 2)
        rep.setdefault("violations", {})
        for vk, vv in (p.get("violations") or {}).items():
            rep["violations"].setdefault(vk, [])
            if isinstance(vv, list):
                rep["violations"][vk] += vv[:20]
        ok = ok and bool(p.get("ok"))
    rep["delta_cost_pct"] = round(100 * (rep.get("cost_plan", 0.0) - rep.get("cost_base", 0.0))
                                 / max(rep.get("cost_base", 1e-9), 1e-9), 2)
    rep["ok"] = ok and not any(rep["violations"].values())
    for f in parts + [q + ".plan" for q in parts] + reps + \
            ([] if not rep["ok"] else [os.path.join(base, f".worker{w}.log") for w in range(nw)]):
        try:
            os.remove(f)      # worker fragments are merged; logs are kept only when something failed
        except FileNotFoundError:
            pass
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    with open(live_path, "a") as f:
        f.write(json.dumps({"k": n, "n": n, "t": round(START + n * args.step_s), "done": True, "report": rep}) + "\n")
    print(json.dumps({k: rep[k] for k in ("ok", "cost_plan", "cost_base", "delta_cost_pct", "seconds", "workers")},
                     indent=1))
    return 0 if rep["ok"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--step-s", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default="replay_report.json")
    ap.add_argument("--live", default=None,
                    help="append one JSON line per cycle to this file (live dashboard feed, see bench/replay_live.html)")
    ap.add_argument("--slice", default=None,
                    help="start:count — replay only this slice of the year with global cycle indices (worker mode)")
    ap.add_argument("--workers", type=int, default=1,
                    help="split the year over N parallel worker processes (~75%% of CPU), merge live+report")
    ap.add_argument("--outlook", action="store_true", help="also run the hourly 7-day outlook (slow)")
    ap.add_argument("--thermal", action="store_true",
                    help="independent base/MPC RC-plant trajectories with realized electric KPIs; requires one worker")
    ap.add_argument("--scenario", default=None,
                    help="named scenario from bench/data/days.json: its 24 h price profile replaces the "
                         "synthetic tariff (weather/solar/load stay synthetic). Default: synthetic tariff")
    args = ap.parse_args()
    if args.thermal and (args.workers != 1 or args.slice is not None):
        raise SystemExit("--thermal requires --workers 1 and no --slice: plant trajectories are path-dependent")
    if args.thermal and (args.step_s <= 0 or args.step_s % 900 != 0):
        raise SystemExit("--thermal requires --step-s to be a positive multiple of 900")

    case = load_case()
    args.scenario = args.scenario or case.get("scenario")
    prof, sc_name = scenario_settings(args.scenario)
    if args.scenario:
        print(f"scenario {args.scenario} tags={sc_name['tags']} price: "
              f"min={prof.min():.3f} max={prof.max():.3f} mean={prof.mean():.3f} EUR/kWh")

    Y = synthetic_year(args.days, args.step_s, args.seed, price_profile=prof)
    n = Y["n"]
    if args.workers > 1 and args.slice is None:
        raise SystemExit(run_parallel(args, n, sc_name))
    start, count = (tuple(map(int, args.slice.split(":"))) if args.slice else (0, n))

    eng = ReplayEngine(outlook=args.outlook)
    t0 = START
    eng.t0 = t0
    thermal = ThermalReplay(eng, args.step_s) if args.thermal else None
    eng.thermal_replay = thermal

    violations = {"errors": [], "battery_power": [], "fuse": [], "backup": [], "comfort_lo": [], "comfort_hi": []}
    cost_plan = cost_base = 0.0
    plan_cost_plan = plan_cost_base = plan_under_kh = 0.0
    under_kh = 0.0
    t_start = time.perf_counter()
    clock = sim_clock()
    clk = clock.__enter__()
    live_f = open(args.live, "w") if args.live else None
    zone_names = [z["name"] for z in eng.house.get("zones", [])]
    prev_T1 = None                      # one-step-ahead predicted T per zone (for residuals/RMSE)
    ss_res = np.zeros(len(zone_names))
    n_res = 0
    for j in range(count):
        k = start + j
        now = t0 + k * args.step_s
        clk["t"] = now
        case = load_case()
        goals = simcase.legacy_goals(case)
        states_at(eng, now, Y, k, args.step_s, goals, case)
        if thermal is not None:
            thermal.update_states(Y, k)
        out = eng.run_cycle()
        realized = None
        if thermal is not None and "error" not in out:
            try:
                realized = thermal.step(out, Y, k, float(Y["price"][k]))
            except Exception as err:
                out = {"error": f"thermal replay: {err}"}
        if "error" in out:
            print(f"cycle {k}: ERROR {out['error']}")
            violations["errors"].append((k, out["error"]))
            if live_f:
                live_f.write(json.dumps({"k": k, "n": n, "t": round(now), "error": out["error"]}) + "\n")
                live_f.flush()
            continue
        if live_f:   # one JSON line per cycle for the realtime dashboard
            s = out.get("series") or {}
            zsum = out.get("zones") or {}
            bat0 = out.get("battery") or {}
            ev0 = (out.get("extras") or {}).get("ev") or {}
            try:
                sp_now = [ (zsum.get(nm) or {}).get("sp_now") for nm in zone_names ]
            except Exception:
                sp_now = None
            try:
                lo_now = [float(np.asarray(s.get("lower"))[i][0]) for i in range(len(zone_names))] \
                    if s.get("lower") is not None else None
                hi_now = [float(np.asarray(s.get("upper"))[i][0]) for i in range(len(zone_names))] \
                    if s.get("upper") is not None else None
            except Exception:
                lo_now = hi_now = None
            kpi = out.get("kpi") or {}
            current_cost_plan = float(realized["mpc"]["cost_cum"]) if realized else \
                cost_plan + float(kpi.get("cost_plan") or 0.0)
            current_cost_base = float(realized["base"]["cost_cum"]) if realized else \
                cost_base + float(kpi.get("cost_base") or 0.0)
            rec = {
                "k": k, "n": n, "t": round(now + args.step_s) if realized else round(now), "step_s": args.step_s,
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
                "fuse_w": FUSE_W,
                "kpi": out.get("kpi"),
                "cost_plan": round(current_cost_plan, 6 if realized else 2),
                "cost_base": round(current_cost_base, 6 if realized else 2),
                "viol": {kk: len(vv) for kk, vv in violations.items()},
                "incidents": len(eng._act.get("incidents") or []),
                "cycle_s": eng._act.get("cycle_s"),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "gate_veto": out.get("gate_veto"),
                "no_reading": out.get("no_reading"),
                "case": {key: case[key] for key in ("schema_version", "case_id", "scenario")},
                "case_sha256": simcase.case_digest(case),
                "battery_telemetry": simcase.telemetry(case, bat0, now),
                "ev_telemetry": simcase.ev_telemetry(case, ev0),
                "goals": goals,
            }
            device_telemetry = simcase.capability_telemetry(case, out.get("extras"))
            if device_telemetry:
                rec["device_telemetry"] = device_telemetry
            # heat-pump performance from the plan series: P (el W), cop, Tw per horizon step
            try:
                P = np.asarray(s.get("P"), float) if s.get("P") is not None else None
                cop_s = np.asarray(s.get("cop"), float) if s.get("cop") is not None else None
                Tw = np.asarray(s.get("Tw"), float) if s.get("Tw") is not None else None
                if P is not None and P.size:
                    rec["hp_el_w"] = round(float(P.flat[0]), 1)
                    if cop_s is not None and cop_s.size:
                        rec["cop_now"] = round(float(cop_s.flat[0]), 2)
                        rec["hp_th_w"] = round(float(P.flat[0]) * float(cop_s.flat[0]), 1)
                if Tw is not None and Tw.size:
                    rec["tw_now"] = round(float(Tw.flat[0]), 1)
                Pb = np.asarray(s.get("P_base"), float) if s.get("P_base") is not None else None
                if Pb is not None and Pb.size:
                    rec["hp_base_w"] = round(float(Pb.flat[0]), 1)
                    rec["grid_base_w"] = round(float(Y["base"][k]) + float(Pb.flat[0])
                                               + float(Y["ev"][k]) - float(Y["solar"][k]), 0)
            except Exception:
                pass
            if realized is not None:
                rec.update({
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
            # one-step-ahead residuals + running RMSE per zone (previous cycle's T[:,1] vs measured now)
            meas = out.get("measured") or {}
            if prev_T1 is not None:
                res = []
                for i, nm in enumerate(zone_names):
                    m = meas.get(nm)
                    r = None if (m is None or i >= len(prev_T1)) else round(float(m) - float(prev_T1[i]), 3)
                    res.append(r)
                    if r is not None:
                        ss_res[i] += r * r
                if any(r is not None for r in res):
                    n_res += 1
                    rec["res"] = res
                    rec["rmse"] = [round(float(np.sqrt(ss_res[i] / n_res)), 3) for i in range(len(zone_names))]
                    rec["rmse_all"] = round(float(np.sqrt(ss_res.sum() / (n_res * len(zone_names)))), 3)
            # full plan horizon goes to a separate single-line file (the dashboard only needs the latest)
            if s.get("T") is not None:
                try:
                    Tarr = np.asarray(s["T"], float)
                    nz = len(zone_names)
                    predicted = next_prediction(Tarr, nz, args.step_s)
                    if predicted is not None:
                        prev_T1 = predicted
                    sparr = np.asarray(s["sp"], float) if s.get("sp") is not None else None
                    plan = {"k": k, "n": n, "t": round(now),
                            "T_plan": [[round(float(v), 2) for v in Tarr[i, :]] for i in range(min(nz, Tarr.shape[0]))]}
                    if sparr is not None:
                        plan["sp_series"] = [[round(float(v), 2) for v in sparr[i, :]]
                                             for i in range(min(nz, sparr.shape[0]))]
                    heat = network_summary(out.get("network"))
                    if heat is not None:
                        plan["network"] = heat
                    if out.get("outlook") is not None:
                        plan["outlook"] = out["outlook"]
                    with open(args.live + ".plan", "w") as pf:
                        pf.write(json.dumps(plan) + "\n")
                except Exception:
                    pass
            live_f.write(json.dumps(rec) + "\n")
            live_f.flush()
        kpi = out.get("kpi") or {}
        plan_cost_plan += float(kpi.get("cost_plan") or 0.0)
        plan_cost_base += float(kpi.get("cost_base") or 0.0)
        plan_under_kh += float(kpi.get("under_kh_plan") or 0.0)
        if realized is not None:
            cost_plan = float(realized["mpc"]["cost_cum"])
            cost_base = float(realized["base"]["cost_cum"])
            under_kh = float(realized["mpc"]["under_kh_cum"])
        else:
            cost_plan = plan_cost_plan
            cost_base = plan_cost_base
            under_kh = plan_under_kh
        for name in check(out):
            violations[name].append(k)
        if k % 24 == 0:
            print(f"day {k // 24}: cost_plan so far {cost_plan:.2f} EUR vs base {cost_base:.2f} "
                  f"({time.perf_counter() - t_start:.0f}s elapsed)", flush=True)
    clock.__exit__(None, None, None)

    inc = eng._act.get("incidents") or []
    violations["backup"] = [x for x in inc if x.get("kind") in ("power_cut", "doubt")]
    report = {
        "days": args.days, "step_s": args.step_s, "seed": args.seed, "cycles": count,
        "scenario": sc_name,
        "slice": [start, start + count],
        "seconds": round(time.perf_counter() - t_start, 1),
        "cost_plan": round(cost_plan, 2), "cost_base": round(cost_base, 2),
        "delta_cost_pct": round(100 * (cost_plan - cost_base) / max(cost_base, 1e-9), 2),
        "under_kh": round(under_kh, 1),
        "violations": {k: (v if not isinstance(v, list) or len(v) < 20 else v[:20] + ["..."]) for k, v in violations.items()},
        "ok": not any(violations.values()),
    }
    if thermal is not None:
        report.update(thermal.report())
        report["thermal"] = thermal.metadata()
        report["plan_horizon_kpi"] = {
            "cost_plan": round(plan_cost_plan, 2),
            "cost_base": round(plan_cost_base, 2),
            "under_kh": round(plan_under_kh, 1),
            "semantics": "optimizer-horizon KPI only; not realized cost, savings or comfort",
        }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    if live_f:
        if not args.slice:   # the parallel orchestrator writes the merged done line
            live_f.write(json.dumps({"k": start + count, "n": n, "t": round(t0 + (start + count) * args.step_s),
                                     "done": True, "report": report}) + "\n")
        live_f.close()
    print(json.dumps(report, indent=1))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
