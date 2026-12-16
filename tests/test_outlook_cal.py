"""Outlook calibration: compared on every run, old-model forecasts ignored."""
from datetime import date, datetime, timedelta

import numpy as np

from moprecont import ensemble as ens


def _week(days, kwh_per_day):
    t0 = datetime.fromisoformat(days[0]).timestamp()
    n = 96 * len(days)
    return {"grid": t0 + 900 * np.arange(n), "P": np.full(n, kwh_per_day * 1000 / 24.0), "dhw": np.zeros(n)}


def test_new_entries_compared_old_ignored():
    st = {"outlook_log": {"2026-12-04": {"1": [1.0, 1.2, 1.4]},                   # pre-0.7: ignored
                          "2026-12-05": {"1": [9.0, 10.0, 11.0, 2], "2": [8.0, 10.0, 12.0, 2]}}}
    wk = _week(["2026-12-04", "2026-12-05"], 10.5)
    cal = ens.update_cal(st, wk, date(2026, 12, 6))
    assert cal["n"] == {"1": 1, "2": 1}
    assert [h["date"] for h in cal["history"]] == ["2026-12-05"]
    assert abs(cal["bias"]["1"] - 0.5) < 0.05


def test_log_once_per_day_with_version():
    st = {}
    daily = [{"date": "2026-12-07", "lead": 1, "partial": False, "heat_p10": 9, "heat_p50": 10, "heat_p90": 11}]
    assert ens.log_outlook(st, daily, "2026-12-06") is True
    assert ens.log_outlook(st, daily, "2026-12-06") is False
    assert st["outlook_log"]["2026-12-07"]["1"] == [9, 10, 11, ens.LOG_V]


def test_incomplete_day_skipped_then_picked_up():
    st = {"outlook_log": {"2026-12-05": {"1": [9.0, 10.0, 11.0, 2]}}}
    wk = _week(["2026-12-05"], 10.0)
    wk["P"][60:] = np.nan                                 # data only until 15:00
    assert ens.update_cal(st, wk, date(2026, 12, 6))["n"] == {}
    wk = _week(["2026-12-05"], 10.0)                      # later refresh: complete
    assert ens.update_cal(st, wk, date(2026, 12, 6))["n"] == {"1": 1}


def test_week_not_loaded_keeps_the_calibration():
    """Right after a restart the measured week is not loaded: the band factors and history stay."""
    st = {"outlook_log": {"2026-12-05": {"1": [9.0, 10.0, 11.0, 2]}}}
    wk = _week(["2026-12-05"], 10.0)
    cal = ens.update_cal(st, wk, date(2026, 12, 6))
    assert cal["n"] == {"1": 1}
    assert ens.update_cal(st, None, date(2026, 12, 6)) == cal
    assert st["outlook_cal"]["n"] == {"1": 1} and not st["outlook_cal"]["waiting"]
    assert ens.update_cal(st, {"grid": wk["grid"]}, date(2026, 12, 6)) == cal
