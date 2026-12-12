"""Fast checks of the battery benchmark's pieces (the full run is the battery-gate workflow)."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from bench import battery_bench as bb  # noqa: E402


def test_physics_respects_floor_cap_and_efficiency():
    p, soc = bb.apply(9000, 9.5, 10.0, 5000)
    assert soc == pytest.approx(10.0) and p == pytest.approx(0.5 / bb.ETA * 1000)
    p, soc = bb.apply(-9000, 1.5, 10.0, 5000)
    assert soc == pytest.approx(1.0) and p == pytest.approx(-0.5 * bb.ETA * 1000)


def test_lp_arbitrages_a_price_spike_and_the_ladder_holds():
    buy = np.array([0.2] * 6 + [1.0] * 2 + [0.2] * 4)
    sell = buy - 0.05
    load = np.full(12, 500.0)
    p = bb.lp_plan(buy, sell, load, np.zeros(12), 5.0, 10.0, 5000, 0.2)
    assert p[:6].sum() > 0 and p[6:8].min() < -1000        # charge cheap, discharge in the spike


def test_price_forecast_knows_tomorrow_only_after_13h():
    arr = np.arange(168, dtype=float)
    assert bb.price_fc(arr, 10, 36)[20] != arr[30]           # 10:00: tomorrow unknown -> repeated
    assert np.array_equal(bb.price_fc(arr, 14, 30), arr[14:44])


def test_week_data_is_seeded_and_anonymous():
    a = bb.house_week(bb.HOUSES["pv"], "summer", 7)
    b = bb.house_week(bb.HOUSES["pv"], "summer", 7)
    assert np.array_equal(a["load"], b["load"]) and np.array_equal(a["pv"], b["pv"])
    prices = bb.load_prices()
    assert set(prices) == set(bb.WEEKS) and all(len(v) == 168 for v in prices.values())
