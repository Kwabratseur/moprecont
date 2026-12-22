"""Water meter: litres from both meter kinds, hot share from the tank drop, leaks, DHW COP."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import water as w

CFG = w.merge({"entity": "sensor.water", "tank_l": 200, "cold_c": 10})


def test_merge_needs_entity():
    assert w.merge(None) is None and w.merge({}) is None
    assert CFG["tank_l"] == 200 and CFG["leak_hours"] == 2.0


def test_litres_cumulative_and_rate():
    assert w.kind("m³") == "cumulative" and w.kind("L/min") == "rate" and w.kind("°C") is None
    assert abs(w.litres(100.000, 100.012, "m³", 300) - 12.0) < 1e-9
    assert w.litres(None, 100.0, "m³", 300) is None            # first reading
    assert w.litres(100.0, 99.0, "m³", 300) is None            # meter reset: no negative draw
    assert abs(w.litres(None, 6.0, "L/min", 300) - 30.0) < 1e-9


def _hist(samples, t0=0.0, dt=300.0):
    h = []
    for i, (l, tank, hp, dhw) in enumerate(samples):
        w.add_sample(h, t0 + i * dt, l, tank, hp, dhw, keep_s=10 ** 9)
    return h


def test_hot_share_from_tank_drop():
    # a 40 L shower: tank 55 -> 50 °C. V_hot = 200 * 5 / 45 = 22.2 L
    h = _hist([(0, 55, 0, 0), (20, 53, 0, 0), (20, 50, 0, 0), (0, 50, 0, 0), (0, 50, 0, 0),
               (5, 50, 0, 0), (0, 50, 0, 0)])                   # + a 5 L cold tap (no drop)
    ds = w.draws(h, CFG)
    assert len(ds) == 2
    assert abs(ds[0]["hot_l"] - 22.22) < 0.05 and ds[1]["hot_l"] == 0.0


def test_continuous_leak():
    h = _hist([(1.0, None, None, 0)] * 30)                     # 2.5 h of trickle
    assert w.leak(h, CFG, now=h[-1][0])["kind"] == "continuous"
    h2 = _hist([(1.0, None, None, 0)] * 10 + [(0.0, None, None, 0)] + [(1.0, None, None, 0)] * 19)
    assert w.leak(h2, CFG, now=h2[-1][0])["kind"] is None       # a pause clears it


def test_night_leak():
    # 4 nights, hourly samples, 3 L every hour at night and during the day (dripping)
    h = []
    for i in range(4 * 24):
        w.add_sample(h, i * 3600.0, 3.0 if i % 24 in (2, 3, 4) else (50.0 if i % 24 == 12 else 0.0),
                     keep_s=10 ** 9)
    assert w.leak(h, CFG, now=h[-1][0])["kind"] == "night"
    h = []
    for i in range(4 * 24):
        w.add_sample(h, i * 3600.0, 50.0 if i % 24 == 12 else 0.0, keep_s=10 ** 9)
    assert w.leak(h, CFG, now=h[-1][0])["kind"] is None


def test_cop_dhw():
    # 100 L hot drawn (tank 55 °C, cold 10 °C): 100*4.186*45/3600 = 5.23 kWh + losses
    # heat pump loads the tank at 2 kW for 1 h (12 intervals of 5 min) -> 2 kWh electric
    samples = [(0, 55, 0, 0)] + [(25, 55 - 5.625 * (i + 1), 0, 0) for i in range(4)] + \
              [(0, 32.5 + 1.875 * (i + 1), 2000, 1) for i in range(12)]
    sp = w.energy_split(_hist(samples), CFG, cycle_s=300)
    assert sp["hot_l"] > 90 and sp["dhw_kwh_el"] == 2.0
    assert sp["cop_dhw"] is not None and 2.0 < sp["cop_dhw"] < 4.0


def test_summary_neutral_without_samples():
    s = w.summary([], CFG, now=0)
    assert s["litres_24h"] == 0 and s["leak"]["kind"] is None and s["cop_dhw"] is None
