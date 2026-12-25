import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from moprecont import battery as b


def _day(n_days=2):
    h = np.arange(24 * n_days) % 24
    buy = np.where((h >= 1) & (h <= 5), 0.10, np.where((h >= 17) & (h <= 20), 0.40, 0.25))
    sell = buy - 0.05
    load = np.full(len(h), 500.0)
    pv = np.where((h >= 10) & (h <= 15), 2500.0, 0.0)
    return buy, sell, load, pv


def test_settings_and_modes():
    assert b.settings({}) is None
    s = b.settings({"battery_capacity_kwh": 10, "battery_reserve": 0.2}, {"battery_mode": "arbitrage"})
    assert s["mode"] == "arbitrage" and abs(s["safety_kwh"] - 2.0) < 1e-9


def test_bill_mode_charges_cheap_never_exports():
    buy, sell, load, pv = _day()
    s = b.settings({"battery_capacity_kwh": 10, "battery_mode": "bill", "battery_safety_pct": 20})
    t = time.time()
    r = b.optimise(buy, sell, load, pv, s, soc_kwh=5.0)
    assert time.time() - t < 5
    assert r["week_saving_eur"] > 0
    assert min(r["soc_kwh"]) >= 2.0 - 1e-6                  # safety floor
    g = np.array(r["grid_w"]); p = np.array(r["plan_w"])
    assert not np.any((p < -50) & (g < -50 - 1))             # battery never pushes to the grid
    assert max(p[1:6]) > 50                                  # charges in the cheap night
    assert all(isinstance(x, str) for x in r["reasons"])


def test_flat_prices_do_not_report_inventory_depletion_as_savings():
    buy = np.full(24, 0.30)
    sell = np.full(24, 0.20)
    load = np.full(24, 500.0)
    s = b.settings({"battery_capacity_kwh": 10, "battery_safety_pct": 0, "battery_margin": 0},
                   {"battery_trading": 1.0})
    r = b.optimise(buy, sell, load, np.zeros(24), s, soc_kwh=5.0, reasons=False)
    assert r["end_soc_kwh"] == 0.0
    assert r["cost_without_eur"] == 3.60
    assert r["cost_with_eur"] == 3.60
    assert r["week_saving_eur"] == 0.0


def test_own_use_only_stores_solar():
    buy, sell, load, pv = _day()
    s = b.settings({"battery_capacity_kwh": 10, "battery_mode": "own_use", "battery_safety_pct": 0})
    r = b.optimise(buy, sell, load, pv, s, soc_kwh=0.0)
    p = np.array(r["plan_w"]); net = load - pv
    assert np.all(p <= np.maximum(-net, 0) + 1e-6 + 1000 * b.STEP_KWH / s["eta"])


def test_arbitrage_sells_on_big_spread():
    buy, sell, load, pv = _day()
    sell = np.where(buy >= 0.4, 0.38, sell)
    s = b.settings({"battery_capacity_kwh": 10, "battery_mode": "arbitrage", "battery_safety_pct": 10})
    r = b.optimise(buy, sell, load, pv, s, soc_kwh=5.0)
    assert min(r["grid_w"]) < -100                           # exports in the peak
    rb = b.optimise(buy, sell, load, pv, b.settings({"battery_capacity_kwh": 10, "battery_mode": "bill"}), soc_kwh=5.0)
    assert r["cost_with_eur"] <= rb["cost_with_eur"] + 1e-6


def test_reserves_and_snap():
    s = b.settings({"battery_capacity_kwh": 10, "battery_safety_pct": 10, "battery_reserve_ev_kwh": 3})
    ev = np.zeros(48); ev[20] = 7000
    fl = b.floors(s, 48, ev_h=ev)
    assert fl[0] == 4.0 and fl[20] == 1.0
    assert b.floors(s, 48, snap_strength=1.0)[0] > fl[0]
    # a reserve that starts later: only those hours
    late = b.floors(s, 48, snap_strength=np.r_[np.zeros(30), np.ones(18)])
    assert np.allclose(late[:30], b.floors(s, 48)[:30]) and np.allclose(late[30:], b.floors(s, 48, snap_strength=1.0)[30:])


def test_ledger_value():
    led = b.ledger_step(None, 4.0, "solar", 0.30, 0.05)
    led = b.ledger_step(led, 2.0, "grid", 0.10, 0.05)
    assert abs(led["eur"] - (0.2 + 0.2)) < 1e-9
    led = b.ledger_step(led, -3.0, "grid", 0.3, 0.05)
    assert abs(led["kwh"] - 3.0) < 1e-9 and abs(led["eur"] - 0.2) < 1e-9
    v = b.value_summary(led, 3.0, np.array([0.2, 0.4]), 0.05)
    assert v["avg_cost_eur_kwh"] == round(0.2 / 3, 3) and v["solar_share"] == round(2 / 3, 2)


def test_peak_shaving():
    buy, sell, load, pv = _day()
    load = load.copy(); load[18] = 6000.0
    s = b.settings({"battery_capacity_kwh": 10, "battery_mode": "own_use", "battery_grid_cap_w": 3000, "battery_safety_pct": 0})
    r = b.optimise(buy, sell, load, np.zeros_like(pv), s, soc_kwh=8.0)
    assert r["grid_w"][18] <= 3000 + 1


def test_backup_floor_and_flex():
    buy, sell, load, pv = _day()
    s = b.settings({"battery_capacity_kwh": 32, "battery_backup_hours": 24, "battery_safety_pct": 0})
    r = b.optimise(buy, sell, load, pv, s, soc_kwh=20.0)
    assert min(r["floor_kwh"][:12]) > 10.0
    assert b.flex_windows(buy)[2]["avg_price"] == 0.10


def test_backup_mode_lowers_setpoints():
    from moprecont import engine as eng

    class _St:
        def __init__(self, s):
            self.state, self.attributes = s, {}

    class E(eng.EngineCore):
        def __init__(self, states):
            self.states_, self._act, self.events = states, {}, []

        def _st(self, e):
            v = self.states_.get(e)
            return None if v is None else _St(v)

        def event(self, msg, *a, **k):
            self.events.append(msg)

    e = E({"binary_sensor.grid": "off"})
    cfg = {"grid_status": "binary_sensor.grid", "backup_setpoint": 17.5}
    assert e._backup_adjust([21.0, 19.0], cfg) == [17.5, 17.5] and e._act["backup"]["active"]
    e.states_["binary_sensor.grid"] = "on"
    assert e._backup_adjust([21.0], cfg) == [21.0] and not e._act["backup"]["active"]
    assert len(e.events) == 2


def test_trading_slider_and_tradeoff():
    buy, sell, load, pv = _day()
    sell = np.where(buy >= 0.4, 0.38, sell)
    base = {"battery_capacity_kwh": 10, "battery_safety_pct": 10}
    sav = [b.optimise(buy, sell, load, pv, b.settings(base, {"battery_trading": t}), 5.0)["week_saving_eur"] for t in (0.0, 0.5, 1.0)]
    assert sav[0] <= sav[1] + 1e-6 <= sav[2] + 2e-6          # more trading never saves less
    assert b.settings(base, {"battery_trading": 0.9})["mode"] == "arbitrage"
    tr = b.tradeoff(buy, sell, load, pv, b.settings(base), 5.0, trading=(0, 1), safety_pct=(10, 60))
    pts = {(p["trading"], p["safety_pct"]): p for p in tr["points"]}
    assert len(pts) == 4 and pts[(1.0, 10.0)]["saving_eur"] >= pts[(1.0, 60.0)]["saving_eur"]
    assert pts[(0.0, 60.0)]["kept_kwh"] >= 6.0 - 1e-6


def test_reason_when_charging_back_to_the_floor():
    buy, sell, load, pv = _day()
    s = b.settings({"battery_capacity_kwh": 10, "battery_safety_pct": 50})
    r = b.optimise(buy, sell, load, pv, s, soc_kwh=1.0)
    assert r["reasons"][0] == "charge: back up to the safety/reserve floor"


def test_taper_and_cold_derate_limit_power():
    s = b.settings({"battery_capacity_kwh": 10, "battery_max_w": 5000, "battery_taper_pct": 10})
    lv = np.arange(101) * b.STEP_KWH
    c, d = b.step_limits(s, lv)
    assert c[0] == 47 and c[95] < 47 and c[100] == 7            # charge slows over the top 10 %
    assert d[100] == 52 and d[5] < 52 and d[0] == 7             # discharge slows near empty
    assert b.derate_for_temp(20) == 1.0 and b.derate_for_temp(0) < 0.6 and b.derate_for_temp(-20) == 0.2
    sc = b.settings({"battery_capacity_kwh": 10, "battery_max_w": 5000}, {"battery_derate": 0.5})
    assert b.step_limits(sc, lv)[0][0] == 23
    buy, sell, load, pv = _day()
    r = b.optimise(buy, sell, load, pv, sc, soc_kwh=1.0)
    assert max(r["plan_w"]) <= 2500 + 1
    assert min(r["plan_w"]) >= -2500 - 1


def test_ac_inverter_limits_include_efficiency_in_both_directions():
    s = b.settings({"battery_capacity_kwh": 10, "battery_max_w": 5000,
                    "battery_max_discharge_w": 3000, "battery_eta": 0.95,
                    "battery_taper_pct": 0, "battery_safety_pct": 0,
                    "battery_margin": 0}, {"battery_trading": 1.0})
    buy = np.array([0.05, 0.80, 0.05, 0.80])
    r = b.optimise(buy, buy - 0.01, np.zeros(4), np.zeros(4), s, soc_kwh=5.0, reasons=False)
    assert max(r["plan_w"]) <= 5000
    assert min(r["plan_w"]) >= -3000
    assert max(r["plan_w"]) > 4900
    assert min(r["plan_w"]) < -2900


def test_power_limit_below_one_energy_step_does_not_force_a_step():
    s = b.settings({"battery_capacity_kwh": 10, "battery_max_w": 50,
                    "battery_max_discharge_w": 40, "battery_taper_pct": 0})
    c, d = b.step_limits(s, np.array([5.0]), dt_h=0.25)
    assert c[0] == 0 and d[0] == 0


def test_shadow_and_heat_price_follow_the_battery():
    buy, sell, load, pv = _day()
    s = b.settings({"battery_capacity_kwh": 10, "battery_trading": 0.5, "battery_safety_pct": 10})
    r = b.optimise(buy, sell, load, pv, s, soc_kwh=5.0)
    hp, by = np.array(r["heat_price_h"]), np.array(buy)
    assert len(hp) == len(by) and np.all(hp <= by + 1e-9)       # never dearer than the grid
    assert hp[18] < by[18]                                      # evening peak: served cheaper from the battery
    assert all(np.isfinite(r["shadow_eur_kwh"]))


def test_ev_not_fed_by_battery_when_disabled():
    buy, sell, load, pv = _day()
    ev = np.zeros(len(buy)); ev[18:21] = 7000
    load2 = load + ev
    s = b.settings({"battery_capacity_kwh": 10, "battery_ev_from_battery": False, "battery_trading": 0.5})
    r = b.optimise(buy, sell, load2, pv, s, soc_kwh=8.0, ev_h=ev)
    p = np.array(r["plan_w"])
    assert np.all(-p[18:21] <= 500 + 1e-6)                      # only the house's own 500 W
    r2 = b.optimise(buy, sell, load2, pv, b.settings({"battery_capacity_kwh": 10, "battery_trading": 0.5}), soc_kwh=8.0, ev_h=ev)
    assert min(r2["plan_w"][18:21]) < -1000


def test_short_replan_ends_near_the_long_plan():
    buy, sell, load, pv = _day()
    s = b.settings({"battery_capacity_kwh": 10})
    r = b.optimise(buy[:12], sell[:12], load[:12], pv[:12], s, soc_kwh=2.0, end_soc_kwh=8.0)
    assert r["soc_kwh"][-1] >= 7.9


def test_trading_from_the_config_counts():
    """The battery benchmark found settings() ignored battery_trading from the config (only the live
    slider value counted), so a config-only setup always ran at 'lower bill'."""
    assert b.settings({"battery_capacity_kwh": 10, "battery_trading": 1.0})["trading"] == 1.0
    assert b.settings({"battery_capacity_kwh": 10, "battery_trading": 1.0})["mode"] == "arbitrage"
    assert b.settings({"battery_capacity_kwh": 10})["trading"] == 0.5          # mode default: bill
    assert b.settings({"battery_capacity_kwh": 10, "battery_trading": 1.0}, {"battery_trading": 0.0})["trading"] == 0.0


def test_unreachable_backup_floor_still_gives_a_sane_plan():
    """Cende 2026-12-13: 24 h backup on a 32 kWh battery at 9 %, cold derate 0.67 and the charge taper:
    the floor (full) rose faster than the battery can charge, every plan was infeasible and the first
    step was 'sell' at 9 %. Now the floor follows what the battery can really reach: charge, never
    discharge, and the planned charge never falls."""
    s = b.settings({"battery_capacity_kwh": 32, "battery_max_w": 15000, "battery_safety_pct": 10},
                   {"battery_backup_hours": 24, "battery_derate": 0.67})
    H = 36
    o = b.optimise([0.30] * H, [0.195] * H, [900.0] * H, [0.0] * H, s, soc_kwh=2.88, reasons=False)
    assert o["plan_w"][0] > 0
    assert min(o["plan_w"][:12]) >= 0
    assert all(x2 >= x1 - 1e-9 for x1, x2 in zip(o["soc_kwh"][:12], o["soc_kwh"][1:12]))
    assert o["soc_kwh"][0] > 2.88


def test_vectorised_dp_preserves_reference_outputs():
    cases = [
        (
            {"battery_capacity_kwh": 20, "battery_max_w": 5000, "battery_safety_pct": 10, "battery_trading": 0.5},
            [0.3] * 4, [0.2] * 4, [500.0] * 4, [0.0, 2500.0, 0.0, 0.0], 10.0,
            {
                "plan_w": [-475, 2000, -285, 0], "soc_kwh": [9.5, 11.4, 11.1, 11.1],
                "grid_w": [25, 0, 215, 500], "floor_kwh": [2.0] * 4,
                "shadow_eur_kwh": [0.265] * 4, "heat_price_h": [0.299, 0.252, 0.299, 0.299],
                "cost_with_eur": -0.05, "week_saving_eur": 0.1, "end_soc_kwh": 11.1,
            },
        ),
        (
            {"battery_capacity_kwh": 20, "battery_max_w": 1000, "battery_max_discharge_w": 1000,
             "battery_safety_pct": 100, "battery_trading": 0.5},
            [0.1, 0.2, 0.3, 0.4], [0.05, 0.1, 0.15, 0.2], [500.0] * 4, [0.0] * 4, 0.0,
            {
                "plan_w": [947] * 4, "soc_kwh": [0.9, 1.8, 2.7, 3.6], "grid_w": [1447] * 4,
                "floor_kwh": [0.9, 1.8, 2.7, 3.6], "shadow_eur_kwh": [0.1, 0.2, 0.3, 0.4],
                "heat_price_h": [0.1, 0.2, 0.3, 0.4],
                "cost_with_eur": 0.66, "week_saving_eur": -0.16, "end_soc_kwh": 3.6,
            },
        ),
    ]
    for cfg, buy, sell, load, pv, soc, expected in cases:
        result = b.optimise(buy, sell, load, pv, b.settings(cfg), soc_kwh=soc, reasons=False)
        assert {key: result[key] for key in expected} == expected
