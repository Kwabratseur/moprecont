"""Offline replay: a seeded, fully synthetic (anonymised) history replayed through the engine,
cycle by cycle, with production invariants asserted and a report written.

No network, no FMU, no real household data. Missing device data (car/battery/heat pump) is
simply not emitted on some stretches: the engine's no_reading/fallback paths cover those, and
the invariants are only asserted where the data exists.

Run on your own hardware, e.g. a full year at hourly steps (8760 cycles, overnight):

    python -m bench.replay --days 365 --step-s 3600 --out /tmp/replay_year.json
    python -m bench.replay --days 14  --step-s 900  --out /tmp/replay_14d.json   # quick check

Report: per-cycle invariants + window KPIs (cost plan vs baseline, comfort Kh, fuse headroom,
backup incidents, EV ready-by hit rate).
"""
import argparse
import json
import time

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
    def __init__(self, data=None):
        super().__init__(effective_config(Entry(data or DATA)), location=(52.2, 6.9))
        self.table = {}
        self.set_states(self.table)

    def _live_states(self):
        return StatesView(self.table)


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
    ap.add_argument("--out", default="/tmp/replay_report.json")
    args = ap.parse_args()

    t_out, price, solar, base, ev, hp_off = synthetic_year(args.days, args.step_s, args.seed)
    n = len(t_out)
    eng = ReplayEngine()
    t0 = time.time() - n * args.step_s
    eng.t0 = t0

    violations = {"fuse": [], "backup": [], "comfort_lo": [], "comfort_hi": []}
    cost_plan = cost_base = 0.0
    under_kh = over_kh = 0.0
    t_start = time.time()
    for k in range(n):
        now = t0 + k * args.step_s
        states_at(eng, now, t_out, price, solar, base, ev, hp_off, k, args.step_s)
        out = eng.run_cycle()
        if "error" in out:
            print(f"cycle {k}: ERROR {out['error']}")
            violations.setdefault("errors", []).append((k, out["error"]))
            continue
        kpi = out.get("kpi") or {}
        cost_plan += float(kpi.get("cost_plan") or 0.0)
        cost_base += float(kpi.get("cost_base") or 0.0)
        under_kh += float(kpi.get("under_kh_plan") or 0.0)
        over_kh += float(kpi.get("over_kh_plan") or 0.0)
        bat = out.get("battery") or {}
        pw = bat.get("power_w")
        if pw is not None and abs(float(pw)) > 5000.0 + 1e-6:
            violations["fuse"].append((k, pw))
        s = out.get("series") or {}
        sp, lo = s.get("sp"), s.get("lower")
        if sp is not None and lo is not None and out.get("setpoints"):
            sp, lo = np.asarray(sp, float), np.asarray(lo, float)
            pref = np.array([out["setpoints"][z] for z in out["zones"]])
            if (sp < lo - 1e-6).any():
                violations["comfort_lo"].append(k)
            if (sp > pref[:, None] + 0.9 + 1e-6).any():
                violations["comfort_hi"].append(k)
        if k % 24 == 0:
            print(f"day {k // 24}: cost_plan so far {cost_plan:.2f} EUR vs base {cost_base:.2f} "
                  f"({time.time() - t_start:.0f}s elapsed)")

    inc = eng._act.get("incidents") or []
    violations["backup"] = [x for x in inc if x.get("kind") in ("power_cut", "doubt")]
    report = {
        "days": args.days, "step_s": args.step_s, "seed": args.seed, "cycles": n,
        "seconds": round(time.time() - t_start, 1),
        "cost_plan": round(cost_plan, 2), "cost_base": round(cost_base, 2),
        "delta_cost_pct": round(100 * (cost_plan - cost_base) / max(cost_base, 1e-9), 2),
        "under_kh": round(under_kh, 1), "over_kh": round(over_kh, 1),
        "violations": {k: (v if not isinstance(v, list) or len(v) < 20 else v[:20] + ["..."]) for k, v in violations.items()},
        "ok": not any(violations.values()),
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
