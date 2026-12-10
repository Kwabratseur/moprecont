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
