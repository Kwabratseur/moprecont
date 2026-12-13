"""Offline replay: a seeded, fully synthetic (anonymised) history replayed through the engine,
cycle by cycle, with production invariants asserted and a report written.

No network, no FMU, no real household data. Missing device data (car/battery/heat pump) is
simply not emitted on some stretches: the engine's no_reading/fallback paths cover those, and
the invariants are only asserted where the data exists.

Run on your own hardware, e.g. a full year at hourly steps (8760 cycles, overnight):

    python -m bench.replay --days 365 --step-s 3600 --out /tmp/replay_year.json
    python -m bench.replay --days 14  --step-s 900  --out /tmp/replay_14d.json   # quick check

Report: per-cycle invariants + window KPIs (cost plan vs baseline, comfort Kh, fuse headroom,
backup incidents).

The engine runs on a simulated clock (``sim_clock``): every cycle sees its own replay time, so a
replay is deterministic and the forecasts line up with what the engine thinks "now" is. Room
temperatures are fed back as fixed readings (no thermal simulation): this is an invariant and
robustness harness, not a performance benchmark (see bench/run_boptest.py for that).
"""
import argparse
import json
import time
from contextlib import contextmanager

import numpy as np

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
    "grid_status": "binary_sensor.grid_status",
    "grid_power": "sensor.grid_import_power",
    "ev": {"entity": "sensor.ev_charger_power"},
    "battery_capacity_kwh": 10.0,
    "battery_max_w": 5000.0,
    "main_fuse_a": 25.0, "main_phases": 3, "main_volt": 230.0,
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


def synthetic_year(days, step_s, seed=20261213):
    """Seeded synthetic series: seasonal weather (cold winters, warm summers), dynamic tariffs
    with a daily peak, solar by season, base load with peaks, EV sessions on weekday evenings,
    and deliberate 'device offline' stretches (EV/battery/HP data gaps) to exercise fallbacks."""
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
    sun_elev = np.clip(np.sin((hod - 6) / 12 * np.pi), 0, None) * (hod >= 6) * (hod < 18)
    solar = 4000.0 * sun_elev * np.clip(np.sin((doy - 80) / 365.0 * np.pi), 0.15, 1.0) * (1 + rng.normal(0, 0.05, n))
    base = 400 + 500 * ((hod >= 7) & (hod < 9)) + 900 * ((hod >= 18) & (hod < 22)) + rng.normal(0, 40, n)
    ev = np.zeros(n)
    for d in range(int(days)):
        if d % 7 < 5 and 18 <= hod[d * int(86400 / step_s)] < 23:
            k0 = d * int(86400 / step_s)
            ev[k0 + int(18 * 3600 / step_s): k0 + int(23 * 3600 / step_s)] = 7200.0
    # device offline stretches: EV charger down for 3 days in March, HP sensors down 2 days in June
    ev_off = (doy > 70) & (doy < 73)
    hp_off = (doy > 160) & (doy < 162)
    ev = np.where(ev_off, 0.0, ev)
    return t_out, price, np.clip(solar, 0, None), np.clip(base, 0, None), ev, hp_off


class ReplayEngine(EngineCore):
    def __init__(self, data=None, outlook=False):
        # a generic NL grid point, not a real location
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


def replay(days, step_s, seed=20261213, outlook=False, progress=None):
    """Replay ``days`` of synthetic history on a simulated clock; returns (engine, outputs, series)."""
    t_out, price, solar, base, ev, hp_off = synthetic_year(days, step_s, seed)
    n = len(t_out)
    eng = ReplayEngine(outlook=outlook)
    eng.t0 = START
    outs = []
    with sim_clock() as clk:
        for k in range(n):
            now = START + k * step_s
            clk["t"] = now
            states_at(eng, now, t_out, price, solar, base, ev, hp_off, k, step_s)
            outs.append(eng.run_cycle())
            if progress:
                progress(k, n, outs[-1])
    return eng, outs, (t_out, price, solar, base, ev, hp_off)


def states_at(eng, now, t_out, price, solar, base, ev, hp_off, i, step_s):
    hours = [time.strftime("%Y-%m-%dT%H:00:00+00:00", time.gmtime(now + 3600 * k)) for k in range(48)]
    pf = [{"time": h, "value": round(float(price[min(i + k, len(price) - 1)]), 4)} for k, h in enumerate(hours)]
    wf = [{"datetime": h, "temperature": round(float(t_out[min(i + k, len(t_out) - 1)]), 2), "wind_speed": 12}
          for k, h in enumerate(hours)]
    hp_w = 0.0 if hp_off[i] else (1500.0 if (base[i] > 1000 or t_out[i] < 4) else 50.0)
    eng.table = {
        "climate.livingroom": S("climate.livingroom", "heat", current_temperature=21.0, temperature=21.0),
        "climate.kitchen": S("climate.kitchen", "heat", current_temperature=20.5, temperature=21.0),
        "climate.bedroom": S("climate.bedroom", "heat", current_temperature=20.8, temperature=21.0),
        "climate.study": S("climate.study", "heat", current_temperature=20.2, temperature=20.8),
        "climate.master": S("climate.master", "heat", current_temperature=20.6, temperature=21.0),
        "sensor.bathroom_temperature": S("sensor.bathroom_temperature", "20.2"),
        "sensor.garden_temperature": S("sensor.garden_temperature", "unavailable" if hp_off[i] else f"{t_out[i]:.1f}"),
        "weather.forecast_home": S("weather.forecast_home", "cloudy", temperature=round(float(t_out[i]), 1), forecast=wf),
        "sensor.price_with_forecast": S("sensor.price_with_forecast", f"{price[i]:.3f}", forecast=pf),
        "sensor.heat_pump_power": S("sensor.heat_pump_power", "unavailable" if hp_off[i] else f"{hp_w:.0f}"),
        "sensor.heat_pump_capacity": S("sensor.heat_pump_capacity", "unavailable" if hp_off[i] else "4.3"),
        "sensor.heat_pump_outlet_temperature": S("sensor.heat_pump_outlet_temperature", "unavailable" if hp_off[i] else "34.5"),
        "number.heat_pump_supply_setpoint": S("number.heat_pump_supply_setpoint", "35", min=20, max=55),
        "sensor.boiler_setpoint": S("sensor.boiler_setpoint", "36.5"),
        "sensor.heat_pump_tank_temperature": S("sensor.heat_pump_tank_temperature", "50"),
        "binary_sensor.heat_pump_producing_hot_water": S("binary_sensor.heat_pump_producing_hot_water", "off"),
        "sensor.ventilation_rate": S("sensor.ventilation_rate", "120"),
        "sensor.solcast_power_now": S("sensor.solcast_power_now", f"{solar[i]:.0f}"),
        "sensor.internal_heat_input": S("sensor.internal_heat_input", f"{base[i]:.0f}"),
        "person.resident_1": S("person.resident_1", "home"),
        "binary_sensor.grid_status": S("binary_sensor.grid_status", "on"),
        "sensor.grid_import_power": S("sensor.grid_import_power", f"{base[i] + hp_w + ev[i]:.0f}"),
        "sensor.ev_charger_power": S("sensor.ev_charger_power", f"{ev[i]:.0f}"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--step-s", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--outlook", action="store_true", help="also run the hourly 7-day outlook (slow)")
    ap.add_argument("--out", default="/tmp/replay_report.json")
    args = ap.parse_args()

    t_start = time.perf_counter()
    per_day = max(1, int(round(86400 / args.step_s)))

    def progress(k, n, out):
        if k % per_day == per_day - 1:
            print(f"day {k // per_day + 1}/{int(np.ceil(n / per_day))} "
                  f"({time.perf_counter() - t_start:.0f}s elapsed)", flush=True)

    eng, outs, _series = replay(args.days, args.step_s, args.seed, args.outlook, progress)
    violations = {"errors": [], "battery_power": [], "fuse": [], "comfort_lo": [], "comfort_hi": [], "backup": []}
    cost_plan = cost_base = under_kh = 0.0
    for k, out in enumerate(outs):
        if "error" in out:
            violations["errors"].append((k, out["error"]))
            continue
        for name in check(out):
            violations[name].append(k)
        kpi = out.get("kpi") or {}
        cost_plan += float(kpi.get("cost_plan") or 0.0)
        cost_base += float(kpi.get("cost_base") or 0.0)
        under_kh += float(kpi.get("under_kh_plan") or 0.0)
    inc = eng._act.get("incidents") or []
    violations["backup"] = [x for x in inc if x.get("kind") in ("power_cut", "doubt")]
    report = {
        "days": args.days, "step_s": args.step_s, "seed": args.seed, "cycles": len(outs),
        "seconds": round(time.perf_counter() - t_start, 1),
        # sums of each cycle's horizon KPI: a relative comparison, not a bill
        "cost_plan": round(cost_plan, 2), "cost_base": round(cost_base, 2),
        "delta_cost_pct": round(100 * (cost_plan - cost_base) / max(cost_base, 1e-9), 2),
        "under_kh": round(under_kh, 1),
        "violations": {k: (v if len(v) < 20 else v[:20] + ["..."]) for k, v in violations.items()},
        "ok": not any(violations.values()),
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
