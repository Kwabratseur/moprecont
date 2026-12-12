"""HAEO / HAFO side by side: forecasts read onto the hourly grid, units, sums, metrics."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from moprecont import compare  # noqa: E402


class St:
    def __init__(self, state, attrs):
        self.state, self.attributes = state, attrs


T0 = 1_800_000_000


def _fc(vals, key="time", step=3600, start=T0):
    import datetime as dt
    return [{key: dt.datetime.fromtimestamp(start + i * step, dt.timezone.utc).isoformat(), "value": v} for i, v in enumerate(vals)]


def test_hourly_reads_units_and_horizon():
    st = St("1.0", {"unit_of_measurement": "kW", "forecast": _fc([1.0, 2.0, 3.0])})
    h = compare.hourly(st, T0, 6)
    assert list(h[:3]) == [1000.0, 2000.0, 3000.0] and np.isnan(h[5])
    # 15-min points: the value at or before each hour
    st2 = St("0", {"unit_of_measurement": "W", "forecast": _fc([1, 2, 3, 4, 5, 6, 7, 8], key="datetime", step=900)})
    assert list(compare.hourly(st2, T0, 2)) == [1.0, 5.0]
    assert compare.hourly(St("0", {}), T0, 3) is None
    assert compare.hourly(None, T0, 3) is None


def test_compare_soc_load_and_cost():
    states = {"sensor.haeo_soc": St("50", {"unit_of_measurement": "%", "forecast": _fc([50, 60, 70, 60])}),
              "sensor.hafo_a": St("0.5", {"unit_of_measurement": "kW", "forecast": _fc([0.5] * 30)}),
              "sensor.hafo_b": St("200", {"unit_of_measurement": "W", "forecast": _fc([200] * 30)}),
              "sensor.haeo_cost": St("31.2", {})}
    bp = {"soc_kwh": [5.0, 6.0, 7.5, 6.5], "load_h": [700.0, 700.0, 900.0, 700.0]}
    cfg = {"compare_battery_soc": "sensor.haeo_soc", "compare_load": ["sensor.hafo_a", "sensor.hafo_b"],
           "compare_cost": "sensor.haeo_cost"}
    out = compare.compare(states.get, cfg, T0, bp, 10.0)
    assert out["soc"]["kwh"] == [5.0, 6.0, 7.0, 6.0] and out["soc"]["mean_abs_diff_kwh"] == 0.25
    assert out["soc"]["same_direction"] == 1.0
    assert out["load"]["w"] == [700, 700, 700, 700] and out["load"]["mean_abs_diff_w"] == 50
    assert out["load"]["kwh_24h_other"] == 2.8 and out["load"]["kwh_24h_heatmind"] == 3.0
    assert out["cost"]["eur"] == 31.2
    assert compare.compare(states.get, {}, T0, bp, 10.0) is None
    # a missing entity is skipped, not an error
    assert compare.compare(states.get, {"compare_load": "sensor.nope"}, T0, bp, 10.0) is None
