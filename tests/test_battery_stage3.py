"""Battery stage 3 (moprecont 1.8): 15-minute planning, the forecast margin, the main fuse, learning
the battery's efficiency and capacity, and the export cap at negative prices."""
import os
import sys
import time

import numpy as np

from moprecont import battery as b

sys.path.insert(0, os.path.dirname(__file__))
from test_battery_engine import CFG, Host  # noqa: E402


def _s(**kw):
    cfg = {"battery_capacity_kwh": 10, "battery_max_w": 5000, "battery_safety_pct": 10}
    cfg.update(kw)
    return b.settings(cfg, {"battery_trading": 1.0})


# ------------------------------------------------------------------------------ 15 minutes
def test_quarter_plan_matches_the_hourly_one_on_hourly_data():
    rng = np.random.default_rng(3)
    H = 24
    buy = 0.2 + 0.15 * np.sin(np.arange(H) / 24 * 2 * np.pi) + rng.uniform(0, 0.05, H)
    load = np.full(H, 600.0)
    s = _s()
    hr = b.optimise(buy, buy - 0.05, load, np.zeros(H), s, soc_kwh=5.0, reasons=False)
    q = b.optimise(np.repeat(buy, 4), np.repeat(buy - 0.05, 4), np.repeat(load, 4), np.zeros(4 * H), s,
                   soc_kwh=5.0, reasons=False, dt_h=0.25)
    assert abs(q["cost_with_eur"] - hr["cost_with_eur"]) < 0.1
    assert abs(q["cost_without_eur"] - hr["cost_without_eur"]) < 1e-6
    assert max(abs(x) for x in q["plan_w"]) <= 5000 + 1                 # AC W, not kWh per quarter


def test_a_price_spike_inside_one_hour_is_used():
    buy = np.full(16, 0.25)
    buy[5] = 0.90                                                       # one expensive quarter
    s = _s()
    q = b.optimise(buy, buy - 0.02, np.full(16, 2000.0), np.zeros(16), s, soc_kwh=8.0, reasons=False, dt_h=0.25)
    assert q["plan_w"][5] < -1000 and q["plan_w"][5] == min(q["plan_w"])
    assert q["plan_w"][5] < min(q["plan_w"][4], q["plan_w"][6]) - 500     # the spike quarter, not its hour


def test_engine_replans_in_quarters_with_the_cycles_price_series():
    now = time.time()
    t0 = int(now // 3600 * 3600)
    H = 48
    bp = {"buy_h": [0.3] * H, "sell_h": [0.2] * H, "load_h": [800.0] * H, "pv_h": [0.0] * H, "soc_kwh": [5.0] * H}
    h = Host({})
    g = now // 900 * 900 + np.arange(48) * 900.0
    pr = np.full(48, 0.3)
    pr[3] = 1.5
    h._price_q = (g, pr)
    out = h._battery_replan(dict(CFG), _s(), bp, 0, 6.0, t0=t0, now=now)
    assert out["dt_h"] == 0.25 and all((t % 900) == 0 for t in out["t"])
    assert out["t"][0] == int(now // 900 * 900)
    assert out["buy_q"][3] == 1.5 and out["plan_w"][3] < -1000


# ------------------------------------------------------------------------------ margin
def test_forecast_margin_raises_the_floor_and_zero_switches_it_off():
    H = 12
    s = _s()
    m = np.full(H, 2000.0)                                              # 2 kW worse possible
    o = b.optimise(np.full(H, 0.3), np.full(H, 0.2), np.full(H, 500.0), np.zeros(H), s, soc_kwh=9.0, margin_w=m,
                   reasons=False)
    assert o["floor_kwh"][0] > s["safety_kwh"] + 2.5                    # 0.5 x 3 h x 2 kW / eta
    s0 = b.settings({"battery_capacity_kwh": 10, "battery_margin": 0}, {"battery_trading": 1.0})
    o0 = b.optimise(np.full(H, 0.3), np.full(H, 0.2), np.full(H, 500.0), np.zeros(H), s0, soc_kwh=9.0, margin_w=m,
                    reasons=False)
    assert o0["floor_kwh"][0] == round(s0["safety_kwh"], 2)


# ------------------------------------------------------------------------------ main fuse
def test_fuse_keeps_grid_charging_under_the_connection():
    s = _s(battery_max_w=10000, battery_capacity_kwh=30, main_fuse_a=16, main_phases=1)    # 3.68 kW
    H = 6
    buy = np.array([0.05, 0.05, 0.6, 0.6, 0.6, 0.6])
    o = b.optimise(buy, buy - 0.1, np.full(H, 1000.0), np.zeros(H), s, soc_kwh=3.0, reasons=False)
    assert max(o["grid_w"]) <= 3680 + 101                               # 0.1 kWh grid steps
    s2 = _s(battery_max_w=10000, battery_capacity_kwh=30)
    o2 = b.optimise(buy, buy - 0.1, np.full(H, 1000.0), np.zeros(H), s2, soc_kwh=3.0, reasons=False)
    assert max(o2["grid_w"]) > 5000                                      # without a fuse it would


def test_engine_clamps_battery_and_ev_to_the_fuse_headroom():
    cfg = dict(CFG, grid_power="sensor.p1", main_fuse_a=25, main_phases=3, battery_actual="sensor.bat_w")
    h = Host({"sensor.p1": "15000", "sensor.bat_w": "2000"})            # 15 kW import, 2 kW of it the battery
    s = b.settings(cfg)
    head = 0.95 * 25 * 3 * 230 - (15000 - 2000)
    assert abs(h._fuse_clamp(cfg, s, 8000) - head) < 1
    assert h._fuse_clamp(cfg, s, -3000) == -3000
    assert h._fuse_info(cfg, s)["fuse_w"] == 17250


def test_ev_amps_are_cut_to_the_fuse_headroom():
    import test_evcharge as tev
    now = time.time()
    st = {"number.charger_current": "16", "sensor.car_soc": "20", "sensor.cable": "vehicle_connected",
          "sensor.charger_power": "11000", "switch.mpc_heating_ev_control": "on",
          "sensor.p1": "16000"}
    h = Host(st)
    g = np.arange(144) * 900.0 + now // 900 * 900
    blk = h._ev_charge({"grid_power": "sensor.p1", "main_fuse_a": 25}, tev.EVCFG, {"price": np.full(144, 0.3)}, g)
    # headroom: 16387 W - (16000 - 11000) = 11387 W -> 16 A at 690 W/A fits
    assert blk["cmd"]["amps"] == 16 and not blk["fuse_limited"]
    h.states_["sensor.p1"] = "19000"
    blk = h._ev_charge({"grid_power": "sensor.p1", "main_fuse_a": 25}, tev.EVCFG, {"price": np.full(144, 0.3)}, g)
    assert blk["fuse_limited"] and blk["cmd"]["amps"] == 12              # (16387 - 8000) / 690 = 12.2


# ------------------------------------------------------------------------------ learning
def test_learns_efficiency_and_usable_capacity():
    st = {}
    cap, eta = 10.0, 0.92                 # real usable 9.5 kWh
    real = 9.5
    t, soc = 0.0, 20.0
    for _cycle in range(4):
        for _k in range(24):              # charge 2 kW for 6 h
            b.learn(st, t, soc, 2000.0, cap)
            t += 900
            soc = min(100.0, soc + 2.0 * 0.25 * eta / real * 100)
        for _k in range(24):              # discharge 2 kW
            b.learn(st, t, soc, -2000.0, cap)
            t += 900
            soc = max(0.0, soc - 2.0 * 0.25 / eta / real * 100)
    lr = b.learned(st)
    assert lr is not None and abs(lr["eta"] - eta) < 0.02 and abs(lr["cap_kwh"] - real) < 0.3


def test_learned_eta_is_used_unless_set_by_hand():
    h = Host({})
    h._track = {"battery_learn": {"kwh_per_pct_in": 0.11, "kwh_per_pct_out": 0.09, "n_charge": 5, "n_discharge": 5}}
    s = h._battery_settings(dict(CFG))
    assert abs(s["eta"] - (0.09 / 0.11) ** 0.5) < 0.01
    assert h._battery_settings(dict(CFG, battery_eta=0.97))["eta"] == 0.97
    h._track = {"battery_learn": {"kwh_per_pct_in": 0.11, "kwh_per_pct_out": 0.09, "n_charge": 1, "n_discharge": 5}}
    assert h._battery_settings(dict(CFG))["eta"] == 0.95                # too few runs


def test_learned_eta_capped_at_realistic_max():
    """SOC% rounding and sensor offsets bias the measured eta upward (Cende 2026-12-18: 0.994
    measured on a real ~0.93 system). The learned value is capped at ETA_LEARN_MAX so the planner
    does not take unprofitable arbitrage trades on an over-optimistic efficiency."""
    # raw ratio implies eta = sqrt(0.104/0.100) = 1.02 -> capped at 0.97
    st = {"kwh_per_pct_in": 0.100, "kwh_per_pct_out": 0.104, "n_charge": 10, "n_discharge": 10}
    lr = b.learned(st)
    assert lr is not None
    assert lr["eta"] == b.ETA_LEARN_MAX, lr
    # a realistic measurement passes through unchanged
    st2 = {"kwh_per_pct_in": 0.11, "kwh_per_pct_out": 0.09, "n_charge": 10, "n_discharge": 10}
    lr2 = b.learned(st2)
    assert lr2 is not None and abs(lr2["eta"] - (0.09 / 0.11) ** 0.5) < 0.001
    # physically impossible (eta < 0.7) is still rejected
    st3 = {"kwh_per_pct_in": 0.20, "kwh_per_pct_out": 0.05, "n_charge": 10, "n_discharge": 10}
    assert b.learned(st3) is None


def test_learned_requires_five_samples_per_direction():
    """Fewer than 5 runs in either direction is too little to trust (was 3)."""
    for n in (3, 4):
        st = {"kwh_per_pct_in": 0.11, "kwh_per_pct_out": 0.09, "n_charge": n, "n_discharge": n}
        assert b.learned(st) is None, f"n={n} should be rejected"
    st = {"kwh_per_pct_in": 0.11, "kwh_per_pct_out": 0.09, "n_charge": 5, "n_discharge": 5}
    assert b.learned(st) is not None


def test_tradeoff_shows_the_cost_of_a_high_safety_reserve():
    """The default tradeoff grid includes 80% safety so the user sees what a high reserve costs
    (Cende 2026-12-18: at 80% only ~20% of capacity is tradable)."""
    import numpy as np
    h = np.arange(24 * 7) % 24
    buy = np.where((h >= 1) & (h <= 5), 0.10, np.where((h >= 17) & (h <= 20), 0.40, 0.25))
    sell = buy - 0.05
    load = np.full(len(h), 500.0)
    pv = np.zeros(len(h))
    s = b.settings({"battery_capacity_kwh": 32.0, "battery_mode": "arbitrage", "battery_safety_pct": 80})
    r = b.tradeoff(buy, sell, load, pv, s, soc_kwh=32.0)
    spcts = sorted({p["safety_pct"] for p in r["points"]})
    assert 80.0 in spcts, spcts
    # the saving at 80% reserve is much lower than at 10%
    by_sp = {}
    for p in r["points"]:
        if p["trading"] == 1.0:
            by_sp[p["safety_pct"]] = p["saving_eur"]
    assert by_sp.get(80.0, 0) < by_sp.get(10.0, 0), by_sp


# ------------------------------------------------------------------------------ export cap
def test_export_cap_at_negative_prices_and_normal_value_back():
    cfg = dict(CFG, export_limit="number.inverter_export_limit", export_limit_on=0, export_limit_off=5000,
               feed_in_entity="sensor.sell")
    h = Host({"sensor.sell": "-0.03", "switch.mpc_heating_export_cap": "on"})
    blk = h._export_cap_block(cfg)
    assert blk["active"] and blk["cmd"] == {"entity": "number.inverter_export_limit", "value": 0.0}
    h.states_["sensor.sell"] = "0.05"
    assert h._export_cap_block(cfg)["cmd"]["value"] == 5000.0
    h.states_["switch.mpc_heating_export_cap"] = "off"
    assert h._export_cap_block(cfg)["cmd"] is None
    sw = dict(cfg, export_limit="switch.zero_export")
    h.states_.update({"sensor.sell": "-0.01", "switch.mpc_heating_export_cap": "on"})
    assert h._export_cap_block(sw)["cmd"]["value"] == "on"
    assert Host({})._export_cap_block(dict(CFG)) is None


def test_surplus_the_battery_stores_costs_the_heat_plan_its_value():
    """Solar into heat competes with the battery: in a surplus hour while the battery charges, the
    heat plan's price is what the battery would have made of that kWh, not the sell price."""
    H = 8
    pv = np.array([3000.0] * 3 + [0.0] * 5)
    buy = np.array([0.25] * 3 + [0.45] * 5)
    sell = np.full(H, 0.02)
    s = _s()
    o = b.optimise(buy, sell, np.full(H, 500.0), pv, s, soc_kwh=2.0, reasons=False)
    assert o["plan_w"][0] > 0
    assert o["heat_price_h"][0] > 0.2                 # ~0.45 later x losses, far above 0.02
    s_full = _s()
    o2 = b.optimise(buy, sell, np.full(H, 500.0), pv, s_full, soc_kwh=10.0, reasons=False)
    assert o2["heat_price_h"][0] == 0.02                # battery full: the surplus is exported
