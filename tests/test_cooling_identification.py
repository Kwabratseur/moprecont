"""FMU-free regression tests for separate FCU cooling identification."""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

from bench import run_boptest as rb  # noqa: E402
from moprecont.core import mpc_core as mc  # noqa: E402


def _fcu_pi_data(n=60):
    """Small synthetic heating/FCU trajectory with no cooling measurements."""
    k, ti, ymin, ymax, gain, ua = 0.1, 120.0, 0.0, 1.0, 19.0, 617.0
    ni, offset, t_min, t_max = 0.9, 21.0, 21.0, 40.0
    u = np.tile([0.0, 0.5, 1.0, 0.5], n // 4)
    sp = np.full(n, 21.0)
    tz0 = np.full(n, 20.0)
    tzi = np.full(n, 20.0)
    i0 = np.full(n, 1.0)
    dt = np.full(n, 900.0)
    error0 = sp - tz0
    error = sp - tzi
    y0 = np.clip(k * (error0 + i0), ymin, ymax)
    i1 = np.array([mc.pi_step(error[j], i0[j], dt[j], k, ti, ymin, ymax, ni)[0]
                   for j in range(n)])
    y1 = np.clip(k * (error + i1), ymin, ymax)
    t_sup = np.clip(offset + gain * y1, t_min, t_max)
    q = u * ua * np.maximum(t_sup - tzi, 0.0)
    return {
        "actuator": u.copy(), "actuator_meas": u.copy(), "Qrad": q[:, None],
        "pi_integral_start": i0, "pi_integral_end": i1,
        "pi_output_start": y0, "pi_output_end": y1,
        "pi_k": np.full(n, k), "pi_ti": np.full(n, ti), "pi_ni": np.full(n, ni),
        "pi_ymin": np.full(n, ymin), "pi_ymax": np.full(n, ymax),
        "pi_offset": np.full(n, offset), "pi_gain": np.full(n, gain),
        "pi_t_min": np.full(n, t_min), "pi_t_max": np.full(n, t_max),
        "Tz": tz0[:, None], "Tz_end": tzi[:, None], "Tz_interval": tzi[:, None],
        "sp": sp[:, None], "Tw_end": t_sup[:, None], "dt_s": dt, "w": np.ones(n),
    }


def _cop_data(q, p, w=None):
    q = np.asarray(q, float)
    p = np.asarray(p, float)
    if w is None:
        w = np.ones(q.size)
    return {"Qcool": q, "Pcool": p, "w": np.asarray(w, float)}


def _cop_rows(cop, n=5):
    return _cop_data([300.0 * cop] * n, [300.0] * n)


def test_validated_cop_application_preserves_reference_and_input():
    train = _cop_rows(3.0)
    validation_data = _cop_rows(3.0)
    cop, validation = rb._validate_cooling_cop(train, validation_data)
    assert cop == pytest.approx(3.0)
    assert validation["available"] is True

    plant = {"cool_cop": 1.0, "fcu_pi": {"cool_cop": 1.0, "k": 0.1}}
    info = {"available": True, "n_cool": 0}
    candidate, new_info, reference = rb._apply_validated_cooling_cop(
        plant, info, cop, validation["train_rows"])

    assert candidate["cool_cop"] == pytest.approx(3.0)
    assert candidate["fcu_pi"]["cool_cop"] == pytest.approx(3.0)
    assert reference["cool_cop"] == pytest.approx(1.0)
    assert reference["fcu_pi"]["cool_cop"] == pytest.approx(1.0)
    assert plant["cool_cop"] == pytest.approx(1.0)
    assert plant["fcu_pi"]["cool_cop"] == pytest.approx(1.0)
    assert new_info["n_cool"] == 5
    assert new_info["cooling_cop_source"] == "validated_algebraic_cop_probe"


def test_main_cop_is_clipped_and_counted_without_a_probe():
    data = _fcu_pi_data()
    data.update(_cop_data([2000.0] * 60, [100.0] * 60))
    plant = {"UA": [80.0], "q_max": 20000.0, "cool_cop": 1.0}

    out, info = rb.fit_fcu_pi_model(data, plant)

    assert info["available"] is True
    assert out["cool_cop"] == pytest.approx(10.0)
    assert out["fcu_pi"]["cool_cop"] == pytest.approx(10.0)
    assert info["n_cool"] == 60
    assert "cooling_cop_source" not in info


def test_unvalidated_cop_application_retains_prior():
    plant = {"cool_cop": 2.5, "fcu_pi": {"cool_cop": 2.5}}
    info = {"available": True, "n_cool": 0}

    candidate, new_info, reference = rb._apply_validated_cooling_cop(plant, info, None, 0)

    assert candidate is plant
    assert reference is None
    assert candidate["cool_cop"] == pytest.approx(2.5)
    assert new_info["n_cool"] == 0
    assert "cooling_cop_source" not in new_info


def test_cop_holdout_must_be_present_consistent_and_sufficient():
    train = _cop_rows(3.0)
    matching = _cop_rows(3.0)
    mismatch = _cop_rows(6.0)

    cop, info = rb._validate_cooling_cop(train, matching)
    assert cop == pytest.approx(3.0)
    assert info["available"] is True
    assert info["train_rows"] == 5 and info["validation_rows"] == 5

    cop, info = rb._validate_cooling_cop(train, mismatch)
    assert cop is None
    assert info["available"] is False
    assert info["error"] == "cooling_cop_holdout_mismatch"

    cop, info = rb._validate_cooling_cop(_cop_rows(3.0, 2), matching)
    assert cop is None
    assert info["error"] == "cooling_cop_insufficient_rows"

    cop, info = rb._validate_cooling_cop(train, _cop_data([0.0], [0.0]))
    assert cop is None
    assert info["error"] == "cooling_cop_holdout_unavailable"


def test_cop_raw_out_of_range_fails_closed():
    cop, info = rb._validate_cooling_cop(_cop_rows(20.0), _cop_rows(20.0))
    assert cop is None
    assert info["available"] is False
    assert info["error"] == "cooling_cop_out_of_range"


def test_cop_probe_uses_fmu_limits_and_mode_feedback(monkeypatch):
    class FakeEnv:
        def __init__(self):
            self.closed = False

        def input_limits(self, base):
            return {
                "con_oveTSetHea": (15.0, 23.0),
                "con_oveTSetCoo": (23.0, 30.0),
                "fcu_oveTSup": (12.0, 40.0),
            }[base]

        def close(self):
            self.closed = True

    env = FakeEnv()
    captured = {}
    monkeypatch.setattr(rb, "BoptestEnv", lambda *args, **kwargs: env)
    monkeypatch.setattr(rb, "record_weather", lambda *args, **kwargs: ["weather"])

    def fake_run_identification(env_arg, weather, start, days, step, zones, base, **kwargs):
        assert env_arg is env
        captured.update(kwargs)
        captured["early_setpoint"] = kwargs["setpoint_fn"](0, 900.0, 1, (20.0,))
        captured["late_setpoint"] = kwargs["setpoint_fn"](40, 900.0, 1, (20.0,))
        captured["actuator"] = kwargs["actuator_fn"](0, 900.0, None)
        captured["off"] = kwargs["overwrite_fn"](0, 900.0, {"cooling_mode": False})
        captured["on"] = kwargs["overwrite_fn"](1, 900.0, {"cooling_mode": True})
        return {"recorded": True}

    monkeypatch.setattr(rb, "run_identification", fake_run_identification)
    result = rb.run_cooling_cop_identification("bestest_air", 340.0 * rb.DAY)

    assert result == {"recorded": True}
    assert env.closed is True
    assert captured["early_setpoint"] == ([23.0], 5.0)
    assert captured["late_setpoint"] == ([23.0], 5.0)
    assert captured["actuator"] is None
    assert captured["off"] == {"fcu_oveTSup": 40.0 + 273.15}
    assert captured["on"] == {"fcu_oveTSup": None}
    assert captured["initial_overwrites"] == {
        "con_oveTSetHea": 23.0 + 273.15,
        "con_oveTSetCoo": 23.0 + 273.15,
    }
