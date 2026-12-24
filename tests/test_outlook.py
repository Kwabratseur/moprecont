"""Tests for the 7-day outlook helpers of the HACS integration (outlook.py): cold-snap lookahead,
EV charge windows, the greedy battery plan, the island matrix (mc.autonomy per day) and comfort
alerts. Pure python; the island matrix runs the vendored core on a small two-room house.

Run:  python3 tests/test_hacs_outlook.py   (needs numpy)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util
import os
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORE = os.path.join(ROOT, "custom_components", "mpc_heating", "core")


from moprecont.core import mpc_core as mc  # noqa: E402

from moprecont import outlook as ol  # noqa: E402

from moprecont import plan as plan  # noqa: E402

HOUSE = {
    "rooms": [
        {"id": "living", "name": "Woonkamer", "floor": 0, "controlled": True,
         "climate": "climate.living", "envelope": 14.8, "solar": 0.3, "internal": 0.3,
         "emitter": 80.0, "neighbours": []},
    ],
    "zones": [{"id": "living", "name": "Woonkamer", "climate": "climate.living", "floor": 0,
               "envelope": 14.8, "solar": 0.3, "internal": 0.3, "emitter": 80.0}],
    "uncontrolled": [], "attic_sensors": [], "notes": [],
}
CFG = {"battery_capacity_kwh": 10, "battery_reserve": 0.1, "battery_max_w": 5000,
       "essential_load_w": 300, "survival_temp": 17.0, "survival_supply": 35.0,
       "ev_max_w": 7400, "ev_daily_kwh": 12.0, "ev_heat_penalty": 0.02,
       "snap_delta_k": 4.0, "snap_window_h": [24, 120], "comfort_alert_margin": 1.0}


def test_cold_snap():
    p10 = [10.0] * 24 + [5.0] * 48 + [8.0] * 96          # drop at hour 24..71
    r = ol.cold_snap(12.0, p10, CFG)
    assert r["strength"] > 0 and r["min_p10"] == 5.0 and r["at_h"] == 24
    r0 = ol.cold_snap(12.0, [11.5] * 168, CFG)            # no drop beyond delta
    assert r0["strength"] == 0.0
    assert ol.cold_snap(None, p10, CFG)["strength"] == 0.0


def test_ev_windows_cheapest_hours_first():
    t0 = datetime(2026, 12, 2, 0).timestamp()
    price = np.full(168, 0.30)
    price[10:13] = 0.05                                    # cheap night hours
    price[17:19] = 0.60                                    # expensive evening
    ev = np.zeros(168)
    ev[8] = 7400.0                                         # HAEO plan: 7.4 kWh at 08:00
    days = ol.ev_windows(price, np.zeros(168), ev, t0, CFG)
    assert len(days) == 7
    d0 = days[0]
    assert d0["kwh"] == 7.4
    w = d0["windows"][0]
    assert w["hours"] == 1 and d0["windows"][0]["avg_price"] == 0.05, "goedkoopste uur eerst"


def test_ev_windows_fallback_daily_kwh():
    t0 = datetime(2026, 12, 2, 0).timestamp()
    price = np.linspace(0.1, 0.5, 168)
    days = ol.ev_windows(price, np.zeros(168), np.zeros(168), t0, CFG)   # no HAEO plan -> ev_daily_kwh
    assert days[0]["kwh"] == 12.0
    assert days[0]["windows"], "12 kWh past in de goedkoopste uren"


def test_battery_plan_charge_cheap_discharge_expensive():
    price = np.full(168, 0.30)
    price[:42] = 0.05                                      # cheap first quarter
    price[126:] = 0.60                                     # expensive last quarter
    load = np.full(168, 1000.0)
    pv = np.zeros(168)
    r = ol.battery_plan(price, load, pv, 10.0, CFG, soc_pct=50)
    assert r is not None and r["week_saving_eur"] > 0
    assert r["plan_w"][0] > 0, "laden in goedkoop kwartier"
    assert r["plan_w"][126] < 0, "ontladen in duur kwartier"
    assert 0 <= r["end_soc_kwh"] <= 10 * 0.9 + 1e-6
    assert ol.battery_plan(price, load, pv, 0.0, CFG) is None


def test_island_matrix_runs_per_day():
    p, plant = plan.build_model(HOUSE, 2.9, 1.0)
    est = mc.Estimator(p)
    est.init(np.array([20.0]))
    inp = plan.make_inputs(24 * mc.STEPS_PER_H, 2.0, 7.0)
    t50 = np.full(168, 2.0)
    t10 = np.full(168, -5.0)
    pv10 = np.full(168, 0.0)
    rows = ol.island_matrix((est.Ad, est.Bd), p, plant, est.T, est.d, inp, t50, t10, pv10, CFG, soc_pct=80)
    assert len(rows) == 7
    assert all(r["battery_configured"] for r in rows)
    assert all(r["hours_p50"] is not None and r["hours_p50"] >= 0 for r in rows)
    assert rows[0]["coast_h_p50"] >= 0 and rows[0]["coast_h_p10"] <= rows[0]["coast_h_p50"] + 1e-6
    # zonder accu: hours None, maar coast/heat worden nog gemeld
    cfg0 = dict(CFG, battery_capacity_kwh=0)
    rows0 = ol.island_matrix((est.Ad, est.Bd), p, plant, est.T, est.d, inp, t50, t10, pv10, cfg0)
    assert rows0[0]["hours_p50"] is None and not rows0[0]["battery_configured"]
    assert rows0[0]["coast_h_p50"] is not None


def test_comfort_alerts():
    tq = np.tile(np.array([[20.0]]), (48, 1))
    tq[30, 0] = 18.5                                       # p10 zakt 2.5 K onder setpoint
    sp = np.full((48, 1), 21.0)
    alerts = ol.comfort_alerts(tq, sp, ["living"], CFG)
    assert len(alerts) == 1 and alerts[0]["zone"] == "living" and alerts[0]["drop_k"] > 1.0
    assert ol.comfort_alerts(np.full((48, 1), 21.5), sp, ["living"], CFG) == []



def test_heatwave_price_stress_and_mild_events():
    cfg = dict(ol.OUTLOOK_DEFAULTS)
    t = [20.0] * 168
    assert ol.heatwave(t, cfg)["strength"] == 0.0
    t[60] = 29.0                                        # 2 K over 27 within 12-120 h
    hw = ol.heatwave(t, cfg)
    assert hw["strength"] == 0.75 and hw["at_h"] == 60
    pr = [0.20] * 36 + [0.30] * 132                     # +50 % beyond the plan
    ps = ol.price_stress(pr, cfg)
    assert ps["ratio"] == 1.5 and ps["strength"] == 1.0
    assert ol.price_stress([0.2] * 168, cfg)["strength"] == 0.0
    md = ol.mild_ahead([2.0] * 24 + [8.0] * 144, cfg)   # 6 K milder
    assert md["strength"] == 1.0


def test_only_what_comes_within_the_anticipation_time_counts():
    cfg = dict(ol.OUTLOOK_DEFAULTS)
    cold, price = [10.0] * 60 + [2.0] * 108, [0.2] * 36 + [0.4] * 132
    mild = [2.0] * 24 + [8.0] * 144

    def acts(hours):
        c = ol.within(cfg, hours)
        return (ol.cold_snap(10.0, cold, c)["strength"], ol.price_stress(price, c)["strength"], ol.mild_ahead(mild, c)["strength"])
    assert ol.within(cfg, 120) == cfg and acts(120) == (1.0, 1.0, 1.0)
    assert acts(72) == (1.0, 1.0, 1.0)
    assert acts(60) == (0.0, 1.0, 1.0)
    assert acts(48) == (0.0, 0.0, 1.0)
    assert acts(24) == acts(12) == acts(0) == (0.0, 0.0, 0.0)
    # an average over an evening alone says nothing: the price and mild windows hold whole days
    assert [ol.within(cfg, h)["stress_window_h"][1] for h in (42, 60, 83, 84, 119)] == [36, 60, 60, 84, 108]
    assert set(ol.events(10.0, cold, mild, price, cfg)) == {"cold_snap", "heatwave", "price_stress", "mild"}


def test_the_battery_keeps_back_for_cold_from_the_anticipation_time_on():
    past, p10 = [10.0] * 24, [9.0] * 60 + [2.0] * 24 + [8.0] * 84
    on = lambda hours, **k: np.flatnonzero(ol.cold_ahead(p10, 10.0, k.get("past", past), hours, {}))
    assert (on(12)[0], on(12)[-1]) == (48, 83)          # 12 hours before it, until it is over
    assert (on(24)[0], on(120)[0]) == (36, 0) and not len(on(0))
    assert ol.cold_ahead(p10, 10.0, past, 12, {}).max() == 1.0
    # it gets as cold as every night: no cold snap, also seen from a warm afternoon
    night = [12.0 if 8 <= h % 24 < 20 else 4.0 for h in range(168)]
    assert not ol.cold_ahead(night, 12.0, night[:24], 24, {}).any()
    assert ol.cold_ahead(night, 12.0, None, 24, {}).any()          # nothing measured yet: only now to compare with
    assert ol.cold_ahead(night, 12.0, [None] * 24, 24, {}).any()
    # holes in the forecast, no outdoor sensor
    assert ol.cold_ahead([None, 2.0, float("nan")], 10.0, None, 6, {}).tolist() == [1.0, 1.0, 0.0]
    assert not ol.cold_ahead(p10, None, past, 24, {}).any()


def test_plan_effect_combines_events():
    cfg = dict(ol.OUTLOOK_DEFAULTS)
    assert ol.plan_effect({}, cfg) == (36, 1.0, 0.0)
    assert ol.plan_effect({"cold_snap": {"strength": 0.5}}, cfg) == (72, 1.75, 0.0)
    assert ol.plan_effect({"price_stress": {"strength": 1.0}}, cfg) == (72, 2.0, 0.0)
    assert ol.plan_effect({"mild": {"strength": 1.0}}, cfg) == (36, 0.5, 0.0)
    # a mild spell does not cancel the pre-heat for a cold snap
    assert ol.plan_effect({"mild": {"strength": 1.0}, "cold_snap": {"strength": 0.5}}, cfg)[1] == 1.75
    h, sc, pc = ol.plan_effect({"heatwave": {"strength": 1.0}}, cfg)
    assert (h, sc, pc) == (72, 0.0, 1.0)


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn()
        print(f"  ok {name}")
