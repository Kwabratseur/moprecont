"""Tests for the split-unit airco decision core (src/moprecont/split.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import split  # noqa: E402

CFG = split.merge_split({"units": [
    {"zone": "living", "cap_w": 3500.0, "eer": 4.0},
    {"zone": "bedroom", "cap_w": 2500.0, "eer": 3.5},
]})
ZONES = ["living", "bedroom"]


def test_merge_split_requires_units():
    assert split.merge_split(None) is None
    assert split.merge_split({"units": []}) is None
    assert split.merge_split({"units": [{"zone": "x", "cap_w": 0}]}) is None
    assert CFG is not None and len(CFG["units"]) == 2


def test_hysteresis_on_off():
    upper = np.array([26.0, 26.0])
    # too warm: living on, bedroom off
    d = split.split_decision(CFG, Tz=np.array([26.0, 24.0]), upper=upper, zone_ids=ZONES,
                             running={}, now=1e6)
    assert d["on"] == {"living": True, "bedroom": False}
    # inside the band: keeps previous state (hysteresis)
    d = split.split_decision(CFG, Tz=np.array([25.8, 24.5]), upper=upper, zone_ids=ZONES,
                             running={"living": True}, now=1e6)
    assert d["on"]["living"] is True
    # cooled enough: off
    d = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                             running={"living": True, "bedroom": True}, now=1e6)
    assert not any(d["on"].values())


def test_compressor_protection_min_run():
    upper = np.array([26.0, 26.0])
    t0 = 1e6
    d = split.split_decision(CFG, Tz=np.array([27.0, 24.0]), upper=upper, zone_ids=ZONES,
                             running={}, on_t=t0, off_t=0.0, now=t0 + 60)  # wants on, idle long enough
    assert d["on"]["living"] is True
    # 10 min later the room is cool again: must stay on until min_run_min (30)
    d2 = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d["on"], on_t=t0, off_t=0.0, swaps=d["swaps"],
                              now=t0 + 600)
    assert d2["on"]["living"] is True
    # after min_run: off
    d3 = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d["on"], on_t=t0, off_t=0.0, swaps=d["swaps"],
                              now=t0 + 31 * 60)
    assert d3["on"]["living"] is False


def test_power_model_and_eer_derate():
    assert split.split_power(None, {"living": True}, 30.0) == 0.0
    p35 = split.split_power(CFG, {"living": True, "bedroom": False}, 35.0)
    assert abs(p35 - 3500.0 / 4.0) < 1e-6          # at reference temp: cap/eer
    p45 = split.split_power(CFG, {"living": True, "bedroom": False}, 45.0)
    assert p45 > p35                                # hotter outside: lower EER, more power
    both = split.split_power(CFG, {"living": True, "bedroom": True}, 35.0)
    assert abs(both - (3500.0 / 4.0 + 2500.0 / 3.5)) < 1e-6


def test_setpoints_track_temperature_and_bounds():
    upper = np.array([26.0, 26.0])
    d = split.split_decision(CFG, Tz=np.array([27.5, 24.0]), upper=upper, zone_ids=ZONES,
                             running={}, now=1e6)
    assert d["setpoints"]["living"] == 26.0        # clipped at sp_max
    assert d["setpoints"]["bedroom"] == 24.0
    # unit off (cool enough): setpoint falls back to the base setpoint
    d = split.split_decision(CFG, Tz=np.array([20.0, 24.0]), upper=upper, zone_ids=ZONES,
                             running={}, now=1e6)
    assert d["setpoints"]["living"] == 24.0


def test_unknown_zone_is_ignored_with_note():
    cfg = split.merge_split({"units": [{"zone": "attic", "cap_w": 2000.0, "eer": 3.0},
                                       {"zone": "living", "cap_w": 3000.0, "eer": 4.0}]})
    d = split.split_decision(cfg, Tz=np.array([27.0, 24.0]), upper=np.array([26.0, 26.0]),
                             zone_ids=ZONES, running={}, now=1e6)
    assert d["on"] == {"living": True}
    assert any(k == "split_unknown_zone" for k, _ in d["notes"])


def test_compressor_protection_min_idle_and_max_swaps():
    upper = np.array([26.0, 26.0])
    t0 = 1e6
    # unit on, room hot -> wants on; force off-request via cool room, but min_run not reached:
    d = split.split_decision(CFG, Tz=np.array([27.0, 24.0]), upper=upper, zone_ids=ZONES,
                             running={}, on_t=0.0, off_t=0.0, swaps=None, now=t0)
    assert d["on"]["living"] is True and d["swaps"]["n"] == 1
    # switch off requested (room cooled) but min_run_min (30) not elapsed -> stays on
    d2 = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d["on"], on_t=t0, off_t=0.0, swaps=d["swaps"], now=t0 + 10 * 60)
    assert d2["on"]["living"] is True
    # after min_run: off, and the swap is counted
    d3 = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d2["on"], on_t=t0, off_t=0.0, swaps=d2["swaps"], now=t0 + 31 * 60)
    assert d3["on"]["living"] is False and d3["swaps"]["n"] == 2
    # a restart within min_idle_min (30) is blocked: wants on again too soon -> stays off
    d4 = split.split_decision(CFG, Tz=np.array([27.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d3["on"], on_t=t0, off_t=t0 + 31 * 60, swaps=d3["swaps"],
                              now=t0 + 31 * 60 + 10 * 60)
    assert d4["on"]["living"] is False
    # after min_idle: on again
    d5 = split.split_decision(CFG, Tz=np.array([27.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d4["on"], on_t=t0, off_t=t0 + 31 * 60, swaps=d4["swaps"],
                              now=t0 + 31 * 60 + 31 * 60)
    assert d5["on"]["living"] is True
    # max_swaps_per_day (6): once the cap is hit, no more switches
    swaps_full = {"d": d5["swaps"]["d"], "n": 6}
    d6 = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d5["on"], on_t=t0, off_t=0.0, swaps=swaps_full,
                              now=t0 + 40 * 60)
    assert d6["on"]["living"] is True and d6["swaps"]["n"] == 6
    # swap counter resets on a new day
    d7 = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d5["on"], on_t=t0, off_t=0.0, swaps=swaps_full,
                              now=t0 + 90000.0)
    assert d7["swaps"]["d"] != swaps_full["d"] and d7["swaps"]["n"] >= 1


def test_on_off_timestamps_are_returned_for_persistence():
    upper = np.array([26.0, 26.0])
    t0 = 1e6
    d = split.split_decision(CFG, Tz=np.array([27.0, 24.0]), upper=upper, zone_ids=ZONES,
                             running={}, on_t=0.0, off_t=0.0, swaps=None, now=t0)
    assert d["on"]["living"] is True and d["on_t"] == t0 and d["swaps"]["n"] == 1
    d2 = split.split_decision(CFG, Tz=np.array([24.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d["on"], on_t=d["on_t"], off_t=0.0, swaps=d["swaps"],
                              now=t0 + 31 * 60)
    assert d2["on"]["living"] is False and d2["off_t"] == t0 + 31 * 60 and d2["swaps"]["n"] == 2
    # restart after min_idle: switches on and stamps on_t; off_t passes through unchanged
    d3 = split.split_decision(CFG, Tz=np.array([27.0, 24.0]), upper=upper, zone_ids=ZONES,
                              running=d2["on"], on_t=d["on_t"], off_t=d2["off_t"], swaps=d2["swaps"],
                              now=t0 + 62 * 60)
    assert d3["on"]["living"] is True and d3["swaps"]["n"] == 3
    assert d3["on_t"] == t0 + 62 * 60 and d3["off_t"] == t0 + 31 * 60


def test_precool_only_in_the_cheaper_half_of_the_day():
    from moprecont import split as sp
    day = [0.20] * 8 + [0.40] * 8
    assert sp.precool_now(day) is True            # now = cheap
    assert sp.precool_now(day[8:] + day[:8]) is False
    assert sp.precool_now(None) is True and sp.precool_now([0.3] * 3) is True
