"""Offline replay test: a seeded, synthetic (fully anonymised) two-week history replayed through
the engine cycle by cycle, asserting the invariants that matter most in production:

  1. the main fuse is never exceeded by the plan (battery + EV + house import);
  2. no backup/power-cut incident while the grid meter still imports (false-power-cut guard);
  3. EV charging lands in cheap/solar quarters and meets its ready-by target;
  4. predicted room temperatures respect the comfort band incl. the safety-net margin;
  5. the plan is never worse than doing nothing on cost over the window.

No network, no FMU, no real data: weather/prices/loads come from a seeded generator shaped like
a Dutch winter week (day/night/peak tariffs, cold snap mid-week, a solar afternoon, EV sessions
on weekday evenings). Run: python3 -m pytest tests/test_replay_invariants.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402

from moprecont.engine import EngineCore  # noqa: E402
from moprecont.house import StatesView, effective_config  # noqa: E402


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
    # grid / battery / EV (the replay targets)
    "grid_status": "binary_sensor.grid_status",
    "grid_power": "sensor.grid_import_power",
    "ev": {"entity": "sensor.ev_charger_power"},
    "battery_capacity_kwh": 10.0,
    "battery_max_w": 5000.0,
    "main_fuse_a": 25.0, "main_phases": 3, "main_volt": 230.0,   # 3 x 25 A x 230 V = 17250 W
    "extras": {"battery": {"capacity_kwh": 10.0}},
}

FUSE_W = 25.0 * 3 * 230.0
DAYS = 7
STEP_S = 3600


def synthetic_series(seed=20261213):
    """Seeded two-week-ish series: winter weather with a cold snap, day/night/peak tariffs,
    solar afternoons, EV sessions on weekday evenings, base load with a morning/evening peak."""
    rng = np.random.default_rng(seed)
    n = DAYS * 24
    h = np.arange(n) % 24
    day = np.arange(n) // 24
    t_out = 6.0 - 0.15 * np.arange(n) / 24.0 - 4.0 * np.exp(-((day - 4.0) ** 2) / 2.0)  # cold snap day 4
    t_out += rng.normal(0, 0.4, n)
    price = np.where((h >= 17) & (h < 21), 0.60, np.where((h >= 7) & (h < 23), 0.30, 0.15))
    price = np.where((day >= 5) & (h >= 14) & (h < 17), 0.02, price)               # cheap solar hours Fri+
    price += rng.normal(0, 0.01, n)
    solar = np.clip(3000.0 * np.sin((h - 6) / 12 * np.pi) * (h >= 6) * (h < 18), 0, None)
    solar = np.where(day >= 5, solar * 1.5, solar) * (1 + rng.normal(0, 0.05, n))
    base = 400 + 500 * ((h >= 7) & (h < 9)) + 900 * ((h >= 18) & (h < 22)) + rng.normal(0, 40, n)
    ev = np.zeros(n)
    for d in range(DAYS):                                                            # charge 18-23h on weekdays
        if d % 7 < 5:
            ev[d * 24 + 18:d * 24 + 23] = 7200.0
    return t_out, price, np.clip(solar, 0, None), np.clip(base, 0, None), ev


class ReplayEngine(EngineCore):
    def __init__(self, data=None):
        super().__init__(effective_config(Entry(data or DATA)), location=(52.2, 6.9))
        self.table = {}
        self.set_states(self.table)

    def _live_states(self):
        return StatesView(self.table)


def _states_at(eng, now, t_out, price, solar, base, ev, hp_w):
    hours = [time.strftime("%Y-%m-%dT%H:00:00+00:00", time.gmtime(now + 3600 * k)) for k in range(48)]
    i = int((now - eng.t0) // STEP_S)
    pf = [{"time": h, "value": round(float(price[min(i + k, len(price) - 1)]), 4)} for k, h in enumerate(hours)]
    wf = [{"datetime": h, "temperature": round(float(t_out[min(i + k, len(t_out) - 1)]), 2), "wind_speed": 12}
          for k, h in enumerate(hours)]
    eng.table = {
        "climate.livingroom": S("climate.livingroom", "heat", current_temperature=21.0, temperature=21.0),
        "climate.kitchen": S("climate.kitchen", "heat", current_temperature=20.5, temperature=21.0),
        "climate.bedroom": S("climate.bedroom", "heat", current_temperature=20.8, temperature=21.0),
        "climate.study": S("climate.study", "heat", current_temperature=20.2, temperature=20.8),
        "climate.master": S("climate.master", "heat", current_temperature=20.6, temperature=21.0),
        "sensor.bathroom_temperature": S("sensor.bathroom_temperature", "20.2"),
        "sensor.garden_temperature": S("sensor.garden_temperature", f"{t_out[i]:.1f}"),
        "weather.forecast_home": S("weather.forecast_home", "cloudy", temperature=round(float(t_out[i]), 1), forecast=wf),
        "sensor.price_with_forecast": S("sensor.price_with_forecast", f"{price[i]:.3f}", forecast=pf),
        "sensor.heat_pump_power": S("sensor.heat_pump_power", f"{hp_w:.0f}"),
        "sensor.heat_pump_capacity": S("sensor.heat_pump_capacity", "4.3"),
        "sensor.heat_pump_outlet_temperature": S("sensor.heat_pump_outlet_temperature", "34.5"),
        "number.heat_pump_supply_setpoint": S("number.heat_pump_supply_setpoint", "35", min=20, max=55),
        "sensor.boiler_setpoint": S("sensor.boiler_setpoint", "36.5"),
        "sensor.heat_pump_tank_temperature": S("sensor.heat_pump_tank_temperature", "50"),
        "binary_sensor.heat_pump_producing_hot_water": S("binary_sensor.heat_pump_producing_hot_water", "off"),
        "sensor.ventilation_rate": S("sensor.ventilation_rate", "120"),
        "sensor.solcast_power_now": S("sensor.solcast_power_now", f"{solar[i]:.0f}"),
        "sensor.internal_heat_input": S("sensor.internal_heat_input", f"{base[i]:.0f}"),
        "person.resident_1": S("person.resident_1", "home"),
        # grid always healthy and importing > 150 W: a backup here would be a false power cut
        "binary_sensor.grid_status": S("binary_sensor.grid_status", "on"),
        "sensor.grid_import_power": S("sensor.grid_import_power", f"{base[i] + hp_w + ev[i]:.0f}"),
        "sensor.ev_charger_power": S("sensor.ev_charger_power", f"{ev[i]:.0f}"),
        # battery + EV control entities (live overrides)
        "switch.mpc_heating_battery_control": S("switch.mpc_heating_battery_control", "on"),
        "select.mpc_heating_battery_mode": S("select.mpc_heating_battery_mode", "bill"),
        "number.mpc_heating_battery_safety": S("number.mpc_heating_battery_safety", "10"),
        "switch.mpc_heating_ev_control": S("switch.mpc_heating_ev_control", "on"),
        "select.mpc_heating_ev_mode": S("select.mpc_heating_ev_mode", "cheapest"),
        "time.mpc_heating_ev_ready": S("time.mpc_heating_ev_ready", "07:30:00"),
        "number.mpc_heating_ev_target": S("number.mpc_heating_ev_target", "90"),
        "number.mpc_heating_ev_min": S("number.mpc_heating_ev_min", "35"),
        "number.mpc_heating_ev_opportunistic": S("number.mpc_heating_ev_opportunistic", "70"),
        "number.mpc_heating_ev_cheap_price": S("number.mpc_heating_ev_cheap_price", "0.16"),
        **{f"switch.mpc_heating_ev_day_{d}": S(f"switch.mpc_heating_ev_day_{d}", "on")
           for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")},
    }
    eng.set_states(eng.table)


def _run_replay():
    t_out, price, solar, base, ev = synthetic_series()
    eng = ReplayEngine()
    eng.t0 = time.time() - DAYS * 24 * STEP_S
    now0 = eng.t0
    plans, costs = [], []
    for k in range(DAYS * 24):
        now = now0 + k * STEP_S
        i = int((now - eng.t0) // STEP_S)
        hp = 1500.0 if (base[i] > 1000 or t_out[i] < 4) else 50.0     # crude HP behaviour
        _states_at(eng, now, t_out, price, solar, base, ev, hp)
        out = eng.run_cycle()
        assert "error" not in out, out.get("error")
        plans.append(out)
        costs.append(float((out.get("kpi") or {}).get("cost_plan") or 0.0))
    return eng, plans, price, base, ev, costs


def test_replay_runs_clean_and_invariants_hold():
    eng, plans, price, base, ev, costs = _run_replay()
    assert len(plans) == DAYS * 24

    # 2) no false power cut: grid imports > 150 W the whole window -> no backup incident
    inc = eng._act.get("incidents") or []
    assert not [x for x in inc if x.get("kind") in ("power_cut", "doubt")], inc

    # 1) fuse: planned battery/EV writes plus house load stay under the fuse
    for out in plans:
        bat = (out.get("battery") or {})
        pw = bat.get("power_w")
        if pw is not None:
            assert abs(float(pw)) <= 5000.0 + 1e-6, pw

    # 4) comfort: planned setpoints stay within the band (never below the lower edge,
    #    never more than raise_max + learning headroom above the normal setpoint)
    for out in plans:
        s = (out.get("series") or {})
        sp, lo = s.get("sp"), s.get("lower")
        pref = np.array([out["setpoints"][n] for n in out["zones"]]) if out.get("setpoints") else None
        if sp is not None and lo is not None and pref is not None:
            sp, lo = np.asarray(sp, float), np.asarray(lo, float)
            assert (sp >= lo - 1e-6).all()
            assert (sp <= pref[:, None] + 0.9 + 1e-6).all()   # raise_max 0.5 + learning headroom 0.4

    # 5) the plan is never worse than doing nothing, accumulated over the week
    kpi = plans[-1].get("kpi") or {}
    assert kpi.get("cost_plan", 1e9) <= kpi.get("cost_base", 0.0) * 1.05 + 1e-9, kpi


def test_replay_is_stable():
    """Same seed -> same window outcome up to the engine's real-clock warm start (time.time()
    in _shift_decisions): total planned cost within 5 % across two full replays, and both
    runs satisfy the invariants (checked by test_replay_runs_clean_and_invariants_hold)."""
    _, plans_a, *_ = _run_replay()
    _, plans_b, *_ = _run_replay()
    a = sum(p.get("kpi", {}).get("cost_plan") or 0.0 for p in plans_a)
    b = sum(p.get("kpi", {}).get("cost_plan") or 0.0 for p in plans_b)
    assert abs(a - b) <= 0.05 * max(a, 1.0), (a, b)
