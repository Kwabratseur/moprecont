"""FMU-free regression tests for disjoint identification transitions and cooldowns."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import run_boptest as rb  # noqa: E402


def _data(n=200, cooldown_start=None):
    rows = np.arange(n, dtype=float)
    d = {
        "T_o": rows + 100.0,
        "Tz": np.column_stack([rows + 200.0]),
        "Tz_end": np.column_stack([rows + 200.5]),
        "sp": np.column_stack([rows + 300.0]),
        "Qrad": np.column_stack([rows + 400.0]),
        "actuator": rows + 500.0,
        "actuator_meas": rows + 500.0,
        "w": np.ones(n),
        "water_topology": {"supported_single_tank": True},
        "metadata": {"keep": True},
    }
    d["cooldown"] = np.zeros(n, dtype=bool)
    d["cooldown_valid"] = np.zeros(n, dtype=bool)
    if cooldown_start is not None:
        d["cooldown"][cooldown_start:] = True
        d["cooldown_valid"][cooldown_start:] = True
    return d


def test_split_has_no_shared_interval_transition_and_appends_state_only_target():
    d = _data()
    train, val = rb._identification_split(d, val_days=0.75)
    assert len(train["T_o"]) == 128
    assert len(val["T_o"]) == 73
    assert train["T_o"][-1] == 127.0 + 100.0
    assert val["T_o"][0] == 128.0 + 100.0
    assert np.isnan(val["sp"][-1, 0])
    assert val["Tz"][-1, 0] == d["Tz_end"][-1, 0]
    assert val["metadata"] == {"keep": True}


def test_dedicated_cooldown_is_disjoint_from_train_and_validation():
    d = _data(cooldown_start=180)
    train, val, cooldown = rb._identification_segments(d, val_days=0.75)
    assert len(train["T_o"]) == 108
    assert len(val["T_o"]) == 73
    assert len(cooldown["T_o"]) == 21  # 20 transitions + one state-only row
    assert train["T_o"][-1] == 107.0 + 100.0
    assert val["T_o"][0] == 108.0 + 100.0
    assert val["T_o"][-2] == 179.0 + 100.0
    assert np.isnan(val["sp"][-1, 0])
    assert cooldown["T_o"][0] == 180.0 + 100.0
    assert val["Tz"][-1, 0] == d["Tz_end"][179, 0]
    assert cooldown["Tz"][-1, 0] == d["Tz_end"][-1, 0]


def test_tau_uses_only_the_dedicated_cooldown_segment(monkeypatch):
    d = _data(cooldown_start=180)
    seen = []

    def fake_tau(Tz, T_o, Q=None):
        seen.append((np.asarray(Tz).copy(), np.asarray(T_o).copy()))
        return {"tau_s": 3600.0, "tau_h": 1.0, "n": 20}

    monkeypatch.setattr(rb.mc, "estimate_tau", fake_tau)
    result = rb._estimate_identification_tau(d, val_days=0.75)
    assert result["tau_s"] == pytest.approx(3600.0)
    assert len(seen) == 1
    assert seen[0][0][0, 0] == d["Tz"][180, 0]
    assert seen[0][0][-1, 0] == d["Tz_end"][-1, 0]
    assert np.all(seen[0][1][:20] >= d["T_o"][180])


def test_invalid_dedicated_cooldown_does_not_fall_back_to_validation():
    d = _data(cooldown_start=180)
    d["cooldown_valid"][:] = False
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(rb.mc, "estimate_tau",
                            lambda *args, **kwargs: pytest.fail("invalid cooldown was used"))
        assert rb._estimate_identification_tau(d, val_days=0.75) is None
    finally:
        monkeypatch.undo()
