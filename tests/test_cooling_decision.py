"""Direct tests for the hydronic cooling decision core (src/moprecont/cooling.py).

Covers the compressor protection that the engine relies on: the daily swap cap must
apply to comfort stops as well as switch-ons, while a dewpoint safety stop is always
allowed. cooling_decision had no direct unit tests before the backlog PR.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import cooling  # noqa: E402

CFG = dict(cooling.COOL_DEFAULTS, _summer=True, _zone_ids=["living"])
ZONES = ["living"]


def _dec(now, tz, running=False, on_t=0.0, off_t=0.0, swaps=None, dp=15.0):
    return cooling.cooling_decision(
        CFG, now=now, Tz=np.array([tz]), upper=np.array([26.0]), dp=dp,
        running=running, on_t=on_t, off_t=off_t, swaps=swaps,
        sp_base=np.array([21.0]), cv_mode="auto")


def test_switch_on_sets_on_t_and_counts_swap():
    t0 = 1e6
    d = _dec(t0, 27.0, running=False, off_t=0.0, swaps=None)
    assert d["running"] is True and d["on_t"] == t0 and d["swaps"]["n"] == 1
    assert d["hvac"] == "cool" and d["valves"]["living"] is True


def test_min_run_blocks_comfort_stop():
    t0 = 1e6
    d = _dec(t0, 27.0, running=False)
    d2 = _dec(t0 + 600, 24.0, running=True, on_t=t0, swaps=d["swaps"])
    assert d2["running"] is True and d2["swaps"]["n"] == 1
    d3 = _dec(t0 + 31 * 60, 24.0, running=True, on_t=t0, swaps=d["swaps"])
    assert d3["running"] is False and d3["off_t"] == t0 + 31 * 60 and d3["swaps"]["n"] == 2


def test_swap_cap_blocks_comfort_stop_but_not_dewpoint_safety_stop():
    t0 = 1e6
    full = {"d": None, "n": int(CFG["max_swaps_per_day"])}
    full["d"] = __import__("datetime").datetime.fromtimestamp(t0).strftime("%Y-%m-%d")
    # cap reached, room cooled, min_run long past: comfort stop must be refused
    d = _dec(t0 + 3600, 24.0, running=True, on_t=t0, swaps=dict(full))
    assert d["running"] is True and d["swaps"]["n"] == int(CFG["max_swaps_per_day"])
    # dew point too high: safety stop happens anyway, even at the cap
    d2 = _dec(t0 + 3600, 24.0, running=True, on_t=t0, swaps=dict(full), dp=21.0)
    assert d2["running"] is False and d2["blocked"] is True
    assert d2["swaps"]["n"] == int(CFG["max_swaps_per_day"]) + 1
    assert any(k == "dewpoint" for k, _ in d2["notes"])


def test_swap_cap_blocks_switch_on_and_counter_resets_next_day():
    t0 = 1e6
    full = {"d": __import__("datetime").datetime.fromtimestamp(t0).strftime("%Y-%m-%d"),
            "n": int(CFG["max_swaps_per_day"])}
    d = _dec(t0, 27.0, running=False, off_t=0.0, swaps=dict(full))
    assert d["running"] is False and d["swaps"]["n"] == int(CFG["max_swaps_per_day"])
    d2 = _dec(t0 + 90000.0, 27.0, running=False, off_t=0.0, swaps=dict(full))
    assert d2["running"] is True and d2["swaps"]["n"] == 1


def test_it_stops_well_below_where_it_started():
    """Asked again and again around one temperature it would turn on and off, and use up the switches of a whole day."""
    start, stop = 26.0 - CFG["on_k"], 26.0 - CFG["off_k"]
    assert stop <= start - 0.4
    middle = (start + stop) / 2
    ask = lambda tz, valves: cooling.cooling_decision(CFG, now=1e6, Tz=np.array([tz]), upper=np.array([26.0]), dp=15.0, valves=valves, running=False,
                                                      sp_base=np.array([21.0]), cv_mode="auto")["valves"].get("living")
    assert ask(middle, {"living": True}) and not ask(middle, {}) and not ask(stop - .1, {"living": True})
    # also with an older setting of its own that left no room between the two
    tight = dict(CFG, off_k=0.2)
    valves = {"living": True}
    out = cooling.cooling_decision(tight, now=1e6, Tz=np.array([start - .1]), upper=np.array([26.0]), dp=15.0, valves=valves, running=False,
                                   sp_base=np.array([21.0]), cv_mode="auto")
    assert out["valves"]["living"]


def test_the_valve_of_a_hot_room_opens():
    """A thermostat opens its valve when it is set above the room; at most 25 C kept it shut in the rooms that needed it."""
    d = _dec(1e6, 27.5)
    assert d["running"] and d["valves"]["living"] and d["setpoints"]["living"] == 29.0


def test_water_stays_three_degrees_above_the_dew_point_and_muggy_days_can_be_cooled():
    assert cooling.cool_supply(18.5, CFG) == 21.5 and cooling.cool_supply(19.5, CFG) is None
    assert cooling.cool_supply(18.5, dict(CFG, supply_max=20.0)) is None
