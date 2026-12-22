"""FMU-free tests for the rmse_P electric-power validation axis (issue #55 ITEM 1).

Covers:
- candidate_policy_rollout collects p_errors against data["Pelec"] (fallback to
  Psrc only when Pelec is entirely missing) and aggregates errors["rmse_P"].
- _strict_policy_improvement rejects a candidate whose rmse_P regresses by more
  than 10% vs the reference, and SKIPS the axis when either side is NaN.
- _fit_acceptance mirrors the same relative rule via prior_rmse_P/new_rmse_P.
- Datasets without power channels keep rmse_P=NaN and skip without error.
"""
import importlib.util as _ilu
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_rmseP_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
sys.path.insert(0, _ROOT)
from bench import run_boptest as rb  # noqa: E402

mc.configure({"zones": [{"id": "z", "floor": 0, "envelope": 14.0,
                          "emitter": 60.0, "internal": 1.0, "solar": 1.0}],
              "attic": True})
P = mc.default_params()

N_STEPS = 17
BLOCK = 8


def _data(with_pelec=True, with_psrc=True):
    """Minimal held-out dataset with measured channels (single zone)."""
    d = {
        "T_o": np.full(N_STEPS, 5.0),
        "T_att": np.full(N_STEPS, 8.0),
        "S": np.zeros(N_STEPS),
        "I": np.zeros(N_STEPS),
        "Qv": np.full(N_STEPS, 60.0),
        "Tz": np.full((N_STEPS, mc.NZ), 20.0),
        "Qrad": np.full((N_STEPS, mc.NC), 100.0),
        "sp": np.full((N_STEPS, mc.NC), 21.0),
        "sup_sp": np.full(N_STEPS, 40.0),
        "actuator_meas": np.ones(N_STEPS),
    }
    if with_psrc:
        d["Psrc"] = np.full(N_STEPS, 500.0)
    if with_pelec:
        d["Pelec"] = np.full(N_STEPS, 800.0)  # p_hp + p_pump + p_ele
    return d


def _exogenous_forecast(n=BLOCK):
    return {
        "T_o": np.full(n, 5.0),
        "T_att": np.full(n, 8.0),
        "S": np.zeros(n),
        "I": np.zeros(n),
        "Qv": np.full(n, 60.0),
        "sp_base": np.full((n, mc.NC), 21.0),
        "sup_base": np.full(n, 40.0),
        "price_eff": np.zeros(n),
    }


def _make_forecast_fn(n=BLOCK):
    def fn(k, state, init):
        return _exogenous_forecast(n=n)
    return fn


def _make_action_fn(sp_value=21.0, sup_value=40.0):
    def fn(opt, forecast, state):
        n = len(forecast["T_o"])
        return {
            "sp": np.full((n, mc.NC), sp_value),
            "sup": np.full(n, sup_value),
        }
    return fn


def _make_optimise_fn():
    def fn(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": {"shift": np.zeros(1), "sup": np.asarray(sup_base[:1]).copy()},
            "res": None,
        }
    return fn


def _make_simulate_fn(p_value=800.0, fan_value=None):
    """Simulate fn returning controlled source and optional separate fan power."""
    def fn(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        n = len(sup)
        T = np.full((n + 1, mc.NX), 20.0)
        result = {
            "T": T,
            "Q": np.full((n, mc.NC), 100.0),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.full(n, p_value),
            "Tw": np.full(n, 40.0),
        }
        if fan_value is not None:
            result["Pfan"] = np.full(n, fan_value)
        return result
    return fn


def _run_rollout(data, simulate_fn=None, starts=(0,), segment_len=8):
    return mc.candidate_policy_rollout(
        P, mc.DEFAULT_PLANT, data, list(starts),
        _make_forecast_fn(), _make_action_fn(),
        block_h=2, segment_len=segment_len,
        optimise_fn=_make_optimise_fn(),
        simulate_fn=simulate_fn or _make_simulate_fn(),
    )


# --------------------------------------------------------------------------- rmse_P aggregation

def test_rollout_aggregates_rmse_P_from_Pelec():
    """Rollout scores predicted P against measured Pelec."""
    data = _data(with_pelec=True)
    # Predicted P = 800, measured Pelec = 800 -> zero error.
    result = _run_rollout(data, _make_simulate_fn(p_value=800.0))
    assert result["valid"] is True
    assert "rmse_P" in result["errors"]
    assert result["errors"]["rmse_P"] == pytest.approx(0.0, abs=1e-9)


def test_rollout_rmse_P_detects_power_mismatch():
    """A candidate with downscaled P predictions gets a non-zero rmse_P."""
    data = _data(with_pelec=True)
    # Predicted P = 480 (0.6 * 800), measured Pelec = 800 -> error = -320.
    result = _run_rollout(data, _make_simulate_fn(p_value=480.0))
    assert result["valid"] is True
    assert result["errors"]["rmse_P"] == pytest.approx(320.0, rel=1e-6)


def test_rollout_falls_back_to_Psrc_when_Pelec_missing():
    """When Pelec is absent, Psrc is used as the power reference."""
    data = _data(with_pelec=False, with_psrc=True)
    # Predicted P = 500, measured Psrc = 500 -> zero error.
    result = _run_rollout(data, _make_simulate_fn(p_value=500.0))
    assert result["valid"] is True
    assert result["errors"]["rmse_P"] == pytest.approx(0.0, abs=1e-9)


def test_rollout_adds_fan_for_Pelec_but_not_for_Psrc():
    """The measured electric boundary includes fan, source-only does not."""
    data = _data(with_pelec=True, with_psrc=True)
    result = _run_rollout(data, _make_simulate_fn(p_value=500.0, fan_value=300.0))
    assert result["valid"] is True
    assert result["errors"]["rmse_P"] == pytest.approx(0.0, abs=1e-9)

    source_only = _data(with_pelec=False, with_psrc=True)
    result = _run_rollout(source_only, _make_simulate_fn(p_value=500.0, fan_value=300.0))
    assert result["valid"] is True
    assert result["errors"]["rmse_P"] == pytest.approx(0.0, abs=1e-9)


def test_closed_loop_heat_power_series_uses_same_fan_boundary(monkeypatch):
    data = _data(with_pelec=True, with_psrc=True)

    def fake_simulate(*args, **kwargs):
        n = len(args[6]) if len(args) > 6 else 2
        return {
            "T": np.full((n + 1, mc.NX), 20.0),
            "Q": np.full((n, mc.NC), 100.0),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.full(n, 500.0), "Pfan": np.full(n, 300.0),
        }

    monkeypatch.setattr(mc, "simulate", fake_simulate)
    _q, _qm, power, measured = mc._closed_loop_heat_power_series(
        P, mc.DEFAULT_PLANT, data, [0], 2)
    np.testing.assert_allclose(power, [800.0, 800.0])
    np.testing.assert_allclose(measured, [800.0, 800.0])

    source_only = _data(with_pelec=False, with_psrc=True)
    _q, _qm, power, measured = mc._closed_loop_heat_power_series(
        P, mc.DEFAULT_PLANT, source_only, [0], 2)
    np.testing.assert_allclose(power, [500.0, 500.0])
    np.testing.assert_allclose(measured, [500.0, 500.0])


def test_rollout_rmse_P_NaN_when_no_power_channels():
    """Datasets without any power channel keep rmse_P=NaN (skip, no error)."""
    data = _data(with_pelec=False, with_psrc=False)
    result = _run_rollout(data, _make_simulate_fn(p_value=800.0))
    assert result["valid"] is True
    assert np.isnan(result["errors"]["rmse_P"])


def test_rollout_rmse_P_NaN_safe_with_NaN_measurements():
    """NaN rows in Pelec are skipped; finite rows still contribute."""
    data = _data(with_pelec=True)
    data["Pelec"][3:6] = np.nan  # some missing measurements
    result = _run_rollout(data, _make_simulate_fn(p_value=800.0))
    assert result["valid"] is True
    # Finite rows have zero error; NaN rows are skipped.
    assert result["errors"]["rmse_P"] == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------- _strict_policy_improvement

def test_strict_policy_improvement_rejects_power_regression():
    """A candidate with rmse_P > 1.10 * reference rmse_P is rejected."""
    candidate = {"rmse_Tz": 0.5, "rmse_Q": 50.0, "rmse_P": 200.0}
    reference = {"rmse_Tz": 1.0, "rmse_Q": 50.0, "rmse_P": 100.0}
    # rmse_P: 200 > 1.10 * 100 = 110 -> reject.
    assert rb._strict_policy_improvement(candidate, reference) is False


def test_strict_policy_improvement_accepts_power_within_tolerance():
    """A candidate with rmse_P <= 1.10 * reference rmse_P passes the P axis."""
    candidate = {"rmse_Tz": 0.5, "rmse_Q": 50.0, "rmse_P": 105.0}
    reference = {"rmse_Tz": 1.0, "rmse_Q": 50.0, "rmse_P": 100.0}
    # rmse_P: 105 <= 1.10 * 100 = 110 -> OK. Tz: 0.5 < 0.90 * 1.0 -> OK.
    assert rb._strict_policy_improvement(candidate, reference) is True


def test_strict_policy_improvement_skips_P_axis_when_candidate_NaN():
    """Missing candidate power evidence SKIPs the P axis (never fails)."""
    candidate = {"rmse_Tz": 0.5, "rmse_Q": 50.0, "rmse_P": float("nan")}
    reference = {"rmse_Tz": 1.0, "rmse_Q": 50.0, "rmse_P": 100.0}
    assert rb._strict_policy_improvement(candidate, reference) is True


def test_strict_policy_improvement_skips_P_axis_when_reference_NaN():
    """Missing reference power evidence SKIPs the P axis (never fails)."""
    candidate = {"rmse_Tz": 0.5, "rmse_Q": 50.0, "rmse_P": 200.0}
    reference = {"rmse_Tz": 1.0, "rmse_Q": 50.0, "rmse_P": float("nan")}
    assert rb._strict_policy_improvement(candidate, reference) is True


def test_strict_policy_improvement_skips_P_axis_when_both_NaN():
    """Both sides without power evidence: P axis is skipped entirely."""
    candidate = {"rmse_Tz": 0.5, "rmse_Q": 50.0}
    reference = {"rmse_Tz": 1.0, "rmse_Q": 50.0}
    assert rb._strict_policy_improvement(candidate, reference) is True


def test_strict_policy_improvement_still_enforces_Tz_and_Q():
    """The P axis does not weaken the existing Tz/Q requirements."""
    # Tz regression: 0.95 is not < 0.90 * 1.0 -> reject regardless of P.
    candidate = {"rmse_Tz": 0.95, "rmse_Q": 50.0, "rmse_P": 100.0}
    reference = {"rmse_Tz": 1.0, "rmse_Q": 50.0, "rmse_P": 100.0}
    assert rb._strict_policy_improvement(candidate, reference) is False
    # Missing candidate Q evidence -> reject (existing behaviour).
    candidate = {"rmse_Tz": 0.5, "rmse_Q": float("nan"), "rmse_P": 100.0}
    reference = {"rmse_Tz": 1.0, "rmse_Q": 50.0, "rmse_P": 100.0}
    assert rb._strict_policy_improvement(candidate, reference) is False


# --------------------------------------------------------------------------- _fit_acceptance

def test_fit_acceptance_rejects_power_regression():
    """_fit_acceptance rejects when new_rmse_P > 1.10 * prior_rmse_P."""
    accepted, reason = rb._fit_acceptance(
        prior_rmse=1.0, prior_cl=0.5, new_rmse=0.8, new_cl=0.4,
        prior_rmse_P=100.0, new_rmse_P=200.0)
    assert accepted is False
    assert reason == "power_regression"


def test_fit_acceptance_accepts_power_within_tolerance():
    """_fit_acceptance accepts when power is within 10% and CL improves."""
    accepted, reason = rb._fit_acceptance(
        prior_rmse=1.0, prior_cl=0.5, new_rmse=0.8, new_cl=0.4,
        prior_rmse_P=100.0, new_rmse_P=105.0)
    assert accepted is True


def test_fit_acceptance_skips_P_axis_when_NaN():
    """_fit_acceptance skips the P axis when either side is NaN."""
    # NaN prior power: skip, accept on open-loop+closed-loop improvement.
    accepted, reason = rb._fit_acceptance(
        prior_rmse=1.0, prior_cl=0.5, new_rmse=0.8, new_cl=0.4,
        prior_rmse_P=float("nan"), new_rmse_P=200.0)
    assert accepted is True
    # NaN new power: skip.
    accepted, reason = rb._fit_acceptance(
        prior_rmse=1.0, prior_cl=0.5, new_rmse=0.8, new_cl=0.4,
        prior_rmse_P=100.0, new_rmse_P=float("nan"))
    assert accepted is True


def test_fit_acceptance_power_regression_checked_before_other_routes():
    """Power regression is rejected even when other improvement routes exist."""
    # Plant closed-loop improvement exists, but power regresses.
    accepted, reason = rb._fit_acceptance(
        prior_rmse=1.0, prior_cl=float("nan"), new_rmse=0.8, new_cl=float("nan"),
        prior_plant_cl=1.0, new_plant_cl=0.5,
        prior_rmse_P=100.0, new_rmse_P=200.0)
    assert accepted is False
    assert reason == "power_regression"
