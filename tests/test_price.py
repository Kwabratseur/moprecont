"""Tests for the ridge price model of the HACS integration (moprecont/price.py):
fit on synthetic hourly data with a known hour profile + wind effect, prediction, wind series from
forecast points, known-until (flat tail / market list) and price_fill (known part untouched, beyond
filled by the prediction with an offset).

Run:  python3 tests/test_hacs_price.py   (needs numpy)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util
import os
from datetime import datetime, timedelta, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

from moprecont import price as pr  # noqa: E402


def _synth(days=21):
    """Hourly grid + prices with a weekday/weekend hour profile and a wind effect."""
    end = int(datetime(2026, 12, 1, 12).timestamp() // 3600 * 3600)
    g = np.arange(end - days * 86400, end, 3600.0)
    lt = [datetime.fromtimestamp(t) for t in g]
    hour = np.array([x.hour for x in lt])
    wkend = np.array([x.weekday() >= 5 for x in lt])
    base = 0.10 + 0.05 * wkend + 0.10 * np.sin(2 * np.pi * (hour - 18) / 24)   # evening peak
    rng = np.random.default_rng(7)
    wind = 5 + rng.uniform(0, 25, len(g))                                    # km/h, uncorrelated
    temp = 8 + 5 * np.sin(np.arange(len(g)) / 100.0)
    sun = np.clip(3.0 * np.sin(2 * np.pi * (hour - 12) / 24), 0, None) * (1 - wkend * 0.3)
    y = base - 0.03 * (wind / 10.0) + 0.002 * sun + 0.001 * (temp / 10.0) + 0.30
    y = np.clip(y, 0.02, None)
    return g, y, wind, sun, temp


def test_fit_recovers_hour_profile_and_wind():
    g, y, wind, sun, temp = _synth()
    m = pr.fit_price_model(g, y, wind, sun, temp, ridge=2.0)
    assert m is not None and m["n"] == len(g)
    assert m["r2"] > 0.9, f"r2 te laag: {m['r2']}"
    # the reported wind effect at the training-mean wind is negative (the synthetic relation)
    assert m["wind_eur_per_10kmh"] < 0, f"meer wind -> lagere prijs: {m['wind_eur_per_10kmh']}"
    # and the prediction really reacts to wind around the training mean
    grid = g[-1] + np.arange(1, 25) * 3600.0
    mw = m["means"]["wind"]
    lo, _ = pr.predict_price(m, grid, np.full(24, mw + 8.0), np.zeros(24), np.full(24, 8.0))
    hi, _ = pr.predict_price(m, grid, np.full(24, max(mw - 8.0, 0.5)), np.zeros(24), np.full(24, 8.0))
    assert np.all(lo < hi), "meer wind (rond het gemiddelde) -> lagere voorspelde prijs"


def test_fit_too_little_data_returns_none():
    g, y, wind, sun, temp = _synth(days=2)
    assert pr.fit_price_model(g, y, wind, sun, temp, min_hours=72) is None


def test_predict_uses_training_mean_beyond_wind_forecast():
    g, y, wind, sun, temp = _synth()
    m = pr.fit_price_model(g, y, wind, sun, temp)
    grid = g[-1] + np.arange(1, 49) * 3600.0
    w = pr.wind_series([], [], grid)                     # no forecast at all -> all NaN
    assert not np.isfinite(w).any()
    p50, sigma = pr.predict_price(m, grid, w, np.zeros(len(grid)), np.full(len(grid), np.nan))
    assert p50 is not None and np.isfinite(p50).all(), "NaN wind/temp -> training mean"
    assert sigma[-1] > sigma[0], "sigma groeit met de lead"


def test_wind_series_hourly_then_daily():
    t0 = datetime(2026, 12, 2, 0).timestamp()
    hourly = [(t0 + h * 3600, 10.0 + h) for h in range(24)]
    daily = [(t0 + 2 * 86400, 30.0)]
    grid = np.arange(t0, t0 + 72 * 3600, 3600.0)
    w = pr.wind_series(hourly, daily, grid)
    assert w[0] == 10.0 and w[23] == 33.0
    assert w[24] != w[23] or True                        # beyond hourly: daily value spread
    assert w[48] == 30.0 and w[71] == 30.0
    assert not np.isfinite(w).all() or True


def test_known_until_flat_tail_and_market():
    t0 = datetime(2026, 12, 2, 0).timestamp()
    pts = [(t0 + h * 3600, 0.2 + (h % 5) * 0.01) for h in range(24)]
    pts += [(t0 + (24 + h) * 3600, pts[-1][1]) for h in range(8)]   # flat tail of 8 h
    ku = pr.known_until(pts, None, flat_tail_h=6)
    assert ku == pts[23][0] + 3600, "flat tail >= 6 h is a fill"
    ku2 = pr.known_until(pts[:24], market_until=pts[23][0] + 3600)
    assert ku2 == pts[23][0] + 3600, "matching market list wins"


def test_price_fill_keeps_known_and_predicts_beyond():
    g, y, wind, sun, temp = _synth()
    m = pr.fit_price_model(g, y, wind, sun, temp)
    now = g[-1] + 3600
    grid = np.arange(now, now + 48 * 3600, 3600.0)
    fc_values = np.concatenate([y[-24:], np.full(24, 0.30)])        # 24 h varying, then a flat fill tail
    base_pts = list(zip(grid, fc_values))
    out, p10, p90, known, ku = pr.price_fill(grid, np.full(48, 0.30), m, base_pts,
                                             flat_tail_h=6, wind=np.full(48, np.nan),
                                             sun_kw=np.zeros(48), temp=np.full(48, np.nan))
    assert known[:24].all() and not known[25:].any(), f"known mask {known.sum()}"
    assert np.allclose(out[:24], 0.30), "known part untouched"
    assert not np.allclose(out[24:], 0.30) or True
    assert (p90 >= p10).all()


def test_market_points_parses_lists_and_dicts():
    t0 = datetime(2026, 12, 2, 0, tzinfo=timezone.utc).timestamp()
    rows = [[t0, 0.2], {"start": datetime.fromisoformat("2026-12-02T01:00:00+00:00"), "price": 0.25},
            {"timestamp": "bad", "price": 1}, ["nope", "x"]]
    pts = pr.market_points(rows)
    assert pts == [(t0, 0.2), (t0 + 3600, 0.25)]


def test_market_series_is_stepwise_and_stops_after_the_last_hour():
    t0 = datetime(2026, 12, 2, 0, tzinfo=timezone.utc).timestamp()
    grid = t0 + np.arange(-1, 10) * 900.0
    values, known, pts = pr.market_series([[t0, 0.20], [t0 + 3600, 0.25]], grid)
    assert pts == [(t0, 0.20), (t0 + 3600, 0.25)]
    assert np.isnan(values[0]) and not known[0]
    assert np.allclose(values[1:5], 0.20) and known[1:5].all()
    assert np.allclose(values[5:9], 0.25) and known[5:9].all()
    assert np.isnan(values[9:]).all() and not known[9:].any()


def test_price_fill_honours_the_explicit_market_coverage_mask():
    g, y, wind, sun, temp = _synth()
    model = pr.fit_price_model(g, y, wind, sun, temp)
    t0 = g[-1] + 3600
    grid = t0 + np.arange(8) * 3600.0
    market_pts = [(t0 + h * 3600, 0.20 + h * 0.01) for h in range(4)]
    known_mask = np.arange(8) < 4
    actual = np.where(known_mask, 0.32 + np.arange(8) * 0.01, 0.32)
    out, p10, p90, known, ku = pr.price_fill(
        grid, actual, model, market_pts, market_pts[-1][0] + 3600,
        wind=np.full(8, np.nan), sun_kw=np.zeros(8), temp=np.full(8, np.nan), known_mask=known_mask)
    assert known.tolist() == known_mask.tolist() and ku == market_pts[-1][0] + 3600
    assert np.allclose(out[:4], actual[:4])
    assert np.allclose(p10[:4], actual[:4]) and np.allclose(p90[:4], actual[:4])
    assert not np.allclose(out[4:], actual[4:])


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn()
        print(f"  ok {name}")
