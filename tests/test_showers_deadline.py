"""Shower learning (showers.py) and the hot-water deadline plan (dhw.deadline_plan / boost_decision).

The showers are synthetic minute-by-minute evenings: humidity climbs while the water runs and the
tank sensor drops ~1 K per minute, the heat pump reloads afterwards.
"""
import datetime as dt
import os
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import dhw, showers  # noqa: E402

DAY0 = dt.datetime(2026, 11, 30, 0, 0,
                   tzinfo=ZoneInfo("Europe/Amsterdam")).timestamp()  # local midnight


@pytest.fixture(autouse=True)
def _amsterdam_timezone():
    # Keep the process-wide timezone change inside this module's tests.
    old_tz = os.environ.get("TZ")
    os.environ["TZ"] = "Europe/Amsterdam"
    time.tzset()
    yield
    if old_tz is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old_tz
    time.tzset()


def evening(state, day, starts_min, durations, humidity=True, meter=False, drop_per_min=1.0,
            reload_from=None, cfg=None):
    """Feed one evening (17:00-23:00) of 60 s samples; returns the events found."""
    cfg = cfg or showers.merge()
    t0 = DAY0 + day * 86400 + 17 * 3600
    tank, rh, litres = 55.0, 60.0, 1000.0
    found = []
    for m in range(6 * 60):
        t = t0 + m * 60
        running = any(s <= m < s + d for s, d in zip(starts_min, durations))
        loading = False
        if running:
            tank -= drop_per_min
            rh = min(98.0, rh + 2.5)
            litres += 8.0
        else:
            rh = max(60.0, rh - 0.8)
            if reload_from is not None and m >= reload_from and tank < 55.0:
                tank = min(55.0, tank + 0.5)
                loading = True
        showers.add_sample(state, t, round(tank * 2) / 2, rh if humidity else None,
                           litres if meter else None, loading, cfg)
        ev = showers.step(state, cfg)
        if ev:
            found.append(ev)
        showers.mark_day(state, t)
    return found


def test_humidity_times_each_shower():
    st = showers.new_state()
    starts, durs = [90, 120, 150, 200], [7, 9, 12, 6]          # 18:30, 19:00, 19:30, 20:20
    evs = evening(st, 0, starts, durs)
    assert len(evs) == 4, evs
    for e, d in zip(evs, durs):
        assert abs(e["min"] - d) <= 1.5, (e, d)
        assert e["src"] == "humidity"
        assert abs(e["drop_k"] - d) <= 2.0, e        # ~1 K per minute on this sensor


def test_tank_only_without_humidity_sensor():
    st = showers.new_state()
    evs = evening(st, 0, [90, 150], [8, 10], humidity=False)
    assert len(evs) == 2, evs
    assert all(e["src"] == "tank" for e in evs)
    assert abs(evs[0]["min"] - 8) <= 2.5 and abs(evs[1]["min"] - 10) <= 2.5, evs


def test_water_meter_adds_litres():
    st = showers.new_state()
    evs = evening(st, 0, [90], [8], meter=True)
    assert len(evs) == 1 and "meter" in evs[0]["src"], evs
    assert 50 <= evs[0]["litres"] <= 80, evs          # 8 min x 8 L/min


def test_hand_washing_is_not_a_shower():
    st = showers.new_state()
    assert evening(st, 0, [90], [1]) == []


def test_stats_learn_minutes_and_a_busy_evening():
    st = showers.new_state()
    for day in range(10):
        n = 5 if day % 3 == 0 else 3                   # every third evening is busy
        starts = [90 + 30 * i for i in range(n)]
        evening(st, day, starts, [9] * n)
    now = DAY0 + 10 * 86400 + 12 * 3600
    s = showers.stats(st, now=now, window=(18.0, 22.0))
    assert s["learned"] and s["events"] == 4 * 5 + 6 * 3
    assert abs(s["minutes"] - 9) <= 1.0, s
    assert s["n_evening"] == 3 and s["n_evening_hi"] >= 4.5, s
    assert s["drop_evening_hi_k"] > s["drop_evening_k"], s
    # Goals-page overrides win
    m = showers.stats(st, now=now, window=(18.0, 22.0), manual_n=2, manual_min=5)
    assert m["n_evening_hi"] == 2 and m["minutes"] == 5 and m["drop_k"] < s["drop_k"], m


def test_stats_defaults_before_learning():
    s = showers.stats(showers.new_state(), now=DAY0)
    assert not s["learned"] and s["minutes"] == 8 and s["n_evening_hi"] == 3


# ------------------------------------------------------------------ deadline plan
PROF = {"drop": [0.15] * 24, "rise": 2.5, "hyst": 5.0, "n": 100}
NOW = DAY0 + 1 * 86400 + 12 * 3600                       # Tuesday 12:00


def _grid(h=36):
    return NOW + 900.0 * np.arange(h * 4)


def _price(cheap_hours=(13, 14, 15), evening=0.40, cheap=0.08, base=0.25):
    g = _grid()
    hrs = np.array([dt.datetime.fromtimestamp(t).hour for t in g])
    return np.where(np.isin(hrs, cheap_hours), cheap, np.where((hrs >= 17) & (hrs < 22), evening, base))


def _demand(n, k):
    return {"drop_k": k, "drop_evening_hi_k": n * k, "n_evening_hi": n}


def test_window_today_and_weekend():
    cfg = dhw.merge_deadline({"ready_by": "18:30", "until": "21:30", "ready_by_we": "09:00", "until_we": "11:00"})
    r, u = dhw.next_window(NOW, cfg)
    assert dt.datetime.fromtimestamp(r).strftime("%a %H:%M") == "Tue 18:30"
    assert dt.datetime.fromtimestamp(u).strftime("%H:%M") == "21:30"
    sat = DAY0 + 5 * 86400 + 7 * 3600
    r, u = dhw.next_window(sat, cfg)
    assert dt.datetime.fromtimestamp(r).strftime("%a %H:%M") == "Sat 09:00"
    late = DAY0 + 1 * 86400 + 22 * 3600                  # after tonight's window: tomorrow's
    r, _ = dhw.next_window(late, cfg)
    assert dt.datetime.fromtimestamp(r).strftime("%a %H:%M") == "Wed 18:30"


def test_light_evening_at_flat_prices_stays_cool():
    cfg = dhw.merge_deadline({})
    p = dhw.deadline_plan(_grid(), np.full(144, 0.25), 47.0, PROF, _demand(2, 5.0), cfg, np.full(144, 45.0), now=NOW)
    assert p and not p["boost_needed"], p
    assert p["min_in_window"] >= cfg["floor_c"], p
    # two 5 K showers on a 42 °C floor: about 52 °C plus the standing loss, not a hot tank
    assert p["target"] <= cfg["floor_c"] + 2 * 5.0 + 2.0, p
    # a cheap afternoon makes storing heat then cheaper than reheating at evening prices
    q = dhw.deadline_plan(_grid(), _price(), 47.0, PROF, _demand(2, 5.0), cfg, np.full(144, 45.0), now=NOW)
    assert q["preload_c"] > p["target"] and q["cost"] < p["cost"], (q, p)
    assert 13 <= dt.datetime.fromtimestamp(q["load_from"]).hour <= 15, q


def test_busy_evening_preloads_in_the_cheap_afternoon():
    cfg = dhw.merge_deadline({})
    p = dhw.deadline_plan(_grid(), _price(), 47.0, PROF, _demand(5, 8.0), cfg, np.full(144, 45.0), now=NOW)
    assert p and p["min_in_window"] >= cfg["floor_c"] - 0.01, p
    h_from = dt.datetime.fromtimestamp(p["load_from"]).hour
    assert 13 <= h_from <= 15, dt.datetime.fromtimestamp(p["load_from"])
    flat = dhw.deadline_plan(_grid(), np.full(144, 0.25), 47.0, PROF, _demand(5, 8.0), cfg,
                             np.full(144, 45.0), now=NOW)
    assert p["target"] >= flat["target"], (p["target"], flat["target"])
    assert p["cost"] < flat["cost"] * 1.5 and p["reheat_kwh"] < flat["reheat_kwh"], (p, flat)


def test_more_than_the_tank_and_the_heat_pump_can_do_needs_the_boost():
    cfg = dhw.merge_deadline({})
    p = dhw.deadline_plan(_grid(), _price(), 47.0, PROF, _demand(9, 12.0), cfg, np.full(144, 45.0), now=NOW)
    assert p["boost_needed"] and p["shortfall_k"] > 0, p
    assert p["target"] == 60.0, p


def test_boost_only_inside_the_window_and_only_when_short():
    cfg = dhw.merge_deadline({})
    in_win = DAY0 + 1 * 86400 + 19.5 * 3600
    p = dhw.deadline_plan(in_win + 900.0 * np.arange(144), np.full(144, 0.3), 50.0, PROF, _demand(4, 8.0), cfg,
                          np.full(144, 45.0), now=in_win)
    assert p["in_window"]
    # two hours left and 40 K of showers expected: the normal reheat (~10 K/h) cannot keep up
    on, why = dhw.boost_decision(p, 50.0, PROF, 40.0, in_win, cfg)
    assert on, why
    # 16 K left: the normal reheat copes, no boost
    assert not dhw.boost_decision(p, 50.0, PROF, 16.0, in_win, cfg)[0]
    # someone is showering on an almost cold tank
    assert dhw.boost_decision(p, 42.5, PROF, 0.0, in_win, cfg)[0]
    on, why = dhw.boost_decision(p, 55.0, PROF, 4.0, in_win, cfg)
    assert not on, why
    q = dhw.deadline_plan(_grid(), _price(), 50.0, PROF, _demand(4, 8.0), cfg, np.full(144, 45.0), now=NOW)
    assert not dhw.boost_decision(q, 43.0, PROF, 30.0, NOW, cfg)[0]       # 12:00: not in the window


# ------------------------------------------------------------------ found in review (Dec 2026)
def test_slowly_drying_bathroom_is_not_a_second_shower():
    """After a shower the humidity decays slowly; a small uptick while it is still damp used to
    restart detection from the old baseline and log a phantom shower with the same drop."""
    cfg, st = showers.merge(), showers.new_state()
    t0, tank, rh, evs = DAY0 + 18 * 3600, 55.0, 60.0, []
    for m in range(120):
        if 30 <= m < 38:
            tank -= 1
            rh = min(98, rh + 2.5)
        elif m in (50, 51):
            rh += 0.3
        elif m > 38:
            rh = max(60, rh - 0.3)
        showers.add_sample(st, t0 + m * 60, round(tank * 2) / 2, round(rh, 1), None, False, cfg)
        ev = showers.step(st, cfg)
        if ev:
            evs.append(ev)
    assert len(evs) == 1 and abs(evs[0]["min"] - 8) <= 1.5, evs


def test_window_past_midnight():
    cfg = dhw.merge_deadline({"ready_by": "22:00", "until": "00:30"})
    tue_0015 = DAY0 + 2 * 86400 + 15 * 60                 # Wednesday 00:15, inside Tuesday's window
    r, u = dhw.next_window(tue_0015, cfg)
    assert dt.datetime.fromtimestamp(r).strftime("%a %H:%M") == "Tue 22:00", dt.datetime.fromtimestamp(r)
    assert dt.datetime.fromtimestamp(u).strftime("%a %H:%M") == "Wed 00:30", dt.datetime.fromtimestamp(u)
    assert showers.in_window(tue_0015, dhw.window_hours(cfg, 1))
    # a shower at 00:10 belongs to the evening before
    win = dhw.window_hours(cfg, 1)
    assert showers._evening_date(tue_0015, win) == dt.date.fromtimestamp(DAY0 + 1 * 86400)
    assert showers._evening_date(DAY0 + 1 * 86400 + 22.5 * 3600, win) == dt.date.fromtimestamp(DAY0 + 1 * 86400)


def test_weekend_demand_comes_from_weekends_only():
    """Saturday morning showers must not be averaged with weekday mornings without any."""
    st = showers.new_state()
    evs = []
    for d in range(21):
        day = DAY0 + d * 86400
        showers.mark_day(st, day + 12 * 3600)
        if dt.datetime.fromtimestamp(day).weekday() >= 5:
            evs += [{"t": int(day + 9.5 * 3600 + i * 1800), "end": 0, "min": 9, "drop_k": 9.0, "kwh": 2.1,
                     "litres": 70, "src": "humidity", "partial": False} for i in range(3)]
    st["events"] = evs
    now = DAY0 + 21 * 86400 + 7 * 3600
    we = showers.stats(st, now=now, window=(9.0, 11.0), weekend=True)
    mixed = showers.stats(st, now=now, window=(9.0, 11.0))
    assert we["n_evening_hi"] == 3 and we["drop_evening_hi_k"] >= 27, we
    assert mixed["n_evening"] == 0 and we["n_evening"] == 3, (mixed, we)   # weekdays without showers drag it down


def test_maximum_below_the_boiler_minimum_does_not_crash():
    cfg = dhw.merge_deadline({})
    p = dhw.deadline_plan(_grid(), _price(), 47.0, PROF, _demand(2, 5.0), cfg, np.full(144, 45.0), now=NOW,
                          min_c=45.0, max_c=40.0)
    assert p is not None and p["target"] == 45.0, p
