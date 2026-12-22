"""Action-matched model validation must not confuse policy and baseline actions."""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))
from bench import run_boptest as rb  # noqa: E402

mc = rb.mc
_HOUSE = {"zones": [{"id": "z", "floor": 0, "envelope": 14.0,
                      "emitter": 60.0, "internal": 1.0, "solar": 1.0}],
          "attic": True}
mc.configure(_HOUSE)
P = mc.default_params()
PLANT = dict(mc.DEFAULT_PLANT)


@pytest.fixture(autouse=True)
def _restore_house():
    mc.configure(_HOUSE)


def _measured_data(u=0.25, n=4):
    """A causal trajectory whose targets use the same measured actuator u."""
    return {
        "T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
        "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
        "Tz": np.full((n, mc.NZ), 20.0 + u),
        "Qrad": np.full((n, mc.NC), 100.0 * u),
        "Pelec": np.full(n, 200.0 * u),
        "sp": np.full((n, mc.NC), 21.0), "sup_sp": np.full(n, 40.0),
        "actuator": np.full(n, u), "actuator_meas": np.full(n, u),
        "actuator_policy": "explicit_override", "actuator_deployable": True,
        "causal_reference": True,
    }


def test_measured_action_score_replays_measured_actuator(monkeypatch):
    """A direct-source command is not replaced by an always-on or policy command."""
    data = _measured_data(u=0.25)
    seen = []

    def fake_start(p, plant, data, k):
        return np.zeros(mc.NX), np.zeros(mc.NZ), dict(plant)

    def fake_simulate(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0,
                      actuator=None, feedback=False):
        u = float(np.asarray(actuator, float).reshape(-1)[0])
        seen.append(u)
        n = len(sup)
        return {
            "T": np.full((n + 1, mc.NX), 20.0 + u),
            "Q": np.full((n, mc.NC), 100.0 * u),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.full(n, 200.0 * u),
            "Tw": np.full(n, 40.0),
        }

    monkeypatch.setattr(mc, "_rollout_segment_start", fake_start)
    monkeypatch.setattr(mc, "simulate", fake_simulate)
    score = mc.measured_action_score(P, PLANT, data, [0], L=2)

    assert seen == [0.25, 0.25]
    assert score["rmse_Tz"] == pytest.approx(0.0, abs=1e-12)
    assert score["rmse_Q"] == pytest.approx(0.0, abs=1e-12)
    assert score["rmse_P"] == pytest.approx(0.0, abs=1e-12)


def test_measured_action_power_boundary_includes_fan_only_for_Pelec(monkeypatch):
    data = _measured_data(u=0.25)
    data["Pelec"] = np.full(len(data["T_o"]), 800.0)
    data["Psrc"] = np.full(len(data["T_o"]), 500.0)
    monkeypatch.setattr(
        mc, "_rollout_segment_start",
        lambda p, plant, data, k: (np.zeros(mc.NX), np.zeros(mc.NZ), dict(plant)))

    def fake_simulate(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0,
                      actuator=None):
        n = len(sup)
        return {
            "T": np.full((n + 1, mc.NX), 20.25),
            "Q": np.full((n, mc.NC), 25.0),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.full(n, 500.0), "Pfan": np.full(n, 300.0),
            "Tw": np.full(n, 40.0),
        }

    monkeypatch.setattr(mc, "simulate", fake_simulate)
    electric = mc.measured_action_score(P, PLANT, data, [0], L=2)
    assert electric["rmse_P"] == pytest.approx(0.0, abs=1e-12)

    source_only = dict(data)
    source_only.pop("Pelec")
    source = mc.measured_action_score(P, PLANT, source_only, [0], L=2)
    assert source["rmse_P"] == pytest.approx(0.0, abs=1e-12)


def _forecast_context():
    weather = [{"t_out": 5.0, "solar": 0.0, "internal": [0.0], "Qv": 60.0,
                "t_set_cool": 24.0, "t_set_cool_raw": 24.0} for _ in range(400)]
    schedule = np.full((400, mc.NC), 21.0)

    class Price:
        def price_average(self, t, dt_s):
            return 0.2

    return {"weather": weather, "schedule": schedule, "env": Price(),
            "start_ident": 0.0, "n_h": 1, "tail_n": 1, "control_substeps": 1,
            "supply_limits": (20.0, 50.0), "sp_model": schedule,
            "apply_all": False, "actuator_spec": None, "off_supply": None,
            "explicit_actuator": False, "thermal_plan": False, "plant": PLANT}


def test_policy_callback_separates_free_run_and_model_errors(monkeypatch):
    """The gate receives action-matched errors, not candidate-vs-baseline residuals."""
    data = _measured_data()
    monkeypatch.setattr(
        mc, "candidate_policy_rollout",
        lambda *args, **kwargs: {"valid": True,
                                 "errors": {"rmse_Tz": 9.0, "rmse_Q": 999.0, "rmse_P": 999.0},
                                 "records": [], "validity_reasons": []})
    seen = {}

    def fake_score(p, plant, data, starts, L=None):
        seen["starts"] = list(starts)
        seen["L"] = L
        return {"rmse_Tz": 0.1, "rmse_Q": 50.0, "rmse_P": 60.0}

    monkeypatch.setattr(mc, "measured_action_score", fake_score)
    callback = rb.make_policy_validation_callback(_forecast_context())
    result = callback(P, PLANT, {"val": data, "starts": [0], "val_start": 0,
                                 "segment_len": 1, "model_starts": [2, 5],
                                 "model_segment_len": 48})

    assert result["valid"] is True
    assert result["errors"]["rmse_Q"] == 999.0
    assert result["model_errors"]["rmse_Q"] == 50.0
    assert result["model_valid"] is True
    assert result["model_validation"] == "teacher_forced_measured_actions"
    assert seen == {"starts": [2, 5], "L": 48}


def test_metric_failure_preserves_free_run_validity(monkeypatch):
    """A model-metric exception is not misreported as a free-run failure."""
    data = _measured_data()
    monkeypatch.setattr(
        mc, "candidate_policy_rollout",
        lambda *args, **kwargs: {"valid": True, "errors": {"rmse_Q": 999.0},
                                 "records": [], "validity_reasons": []})

    def fail_score(*args, **kwargs):
        raise RuntimeError("bad measured state")

    monkeypatch.setattr(mc, "measured_action_score", fail_score)
    callback = rb.make_policy_validation_callback(_forecast_context())
    result = callback(P, PLANT, {"val": data, "starts": [0], "val_start": 0,
                                 "segment_len": 1})

    assert result["valid"] is True
    assert result["model_valid"] is False
    assert result["errors"]["rmse_Q"] == 999.0
    assert "bad measured state" in result["model_validation_error"]


def test_nan_action_and_excited_rows_fail_closed(monkeypatch):
    """Malformed actions and oracle-marked rows cannot disappear into NaN means."""
    data = _measured_data()
    data["actuator_meas"][1] = np.nan
    monkeypatch.setattr(mc, "_rollout_segment_start",
                        lambda p, plant, data, k: (np.zeros(mc.NX), np.zeros(mc.NZ), dict(plant)))
    monkeypatch.setattr(mc, "simulate", lambda *args, **kwargs: {
        "T": np.full((2, mc.NX), 20.25), "Q": np.full((1, mc.NC), 25.0),
        "Qp": np.zeros((1, mc.NZ - mc.NC)), "P": np.full(1, 50.0)})
    with pytest.raises(ValueError, match="non-finite measured actuator"):
        mc.measured_action_score(P, PLANT, data, [0], L=2)

    clean = _measured_data()
    clean["overwrite_excited"] = np.zeros(len(clean["T_o"]), dtype=bool)
    clean["overwrite_excited"][1] = True
    with pytest.raises(ValueError, match="marked overwrite_excited"):
        mc.measured_action_score(P, PLANT, clean, [0], L=2)


def test_target_alignment_uses_interval_end(monkeypatch):
    """Varying targets catch an off-by-one between start and endpoint rows."""
    u = np.array([0.1, 0.2, 0.3, 0.4])
    data = _measured_data()
    data["actuator"] = u.copy()
    data["actuator_meas"] = u.copy()
    data["Tz"] = np.array([20.0 + u[0], 20.0 + u[0], 20.0 + u[1], 20.0 + u[2]]).reshape(-1, mc.NZ)
    data["Qrad"] = (100.0 * u).reshape(-1, mc.NC)
    data["Pelec"] = 200.0 * u
    monkeypatch.setattr(mc, "_rollout_segment_start",
                        lambda p, plant, data, k: (np.zeros(mc.NX), np.zeros(mc.NZ), dict(plant)))

    def fake_simulate(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0,
                      actuator=None, feedback=False):
        value = float(np.asarray(actuator, float).reshape(-1)[0])
        return {"T": np.full((2, mc.NX), 20.0 + value),
                "Q": np.full((1, mc.NC), 100.0 * value),
                "Qp": np.zeros((1, mc.NZ - mc.NC)), "P": np.full(1, 200.0 * value)}

    monkeypatch.setattr(mc, "simulate", fake_simulate)
    score = mc.measured_action_score(P, PLANT, data, [0], L=3)
    assert score["rmse_Tz"] == pytest.approx(0.0, abs=1e-12)
    assert score["rmse_Q"] == pytest.approx(0.0, abs=1e-12)
    assert score["rmse_P"] == pytest.approx(0.0, abs=1e-12)
    assert score["n_transitions"] == 3


def test_policy_comparison_uses_free_run_temperature_and_model_heat():
    result = {
        "errors": {"rmse_Tz": 0.5, "rmse_Q": 999.0, "rmse_P": 999.0},
        "model_errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0, "rmse_P": 60.0},
        "model_valid": True,
    }
    comparison = rb._policy_comparison_errors(result)
    assert comparison["rmse_Tz"] == 0.5
    assert comparison["rmse_Q"] == 50.0
    assert comparison["rmse_P"] == 60.0
    assert rb._policy_model_errors(result)["rmse_Q"] == 50.0
    view = rb._policy_result_view(result)
    assert view["errors"]["rmse_Q"] == 999.0
    assert view["model_errors"]["rmse_Q"] == 50.0


def test_policy_regression_ignores_confounded_free_run_heat_power():
    reference = {
        "errors": {"rmse_Tz": 1.0, "rmse_Q": 999.0, "rmse_P": 999.0},
        "model_errors": {"rmse_Tz": 0.3, "rmse_Q": 100.0, "rmse_P": 100.0},
    }
    candidate = {
        "errors": {"rmse_Tz": 0.5, "rmse_Q": 999.0, "rmse_P": 999.0},
        "model_errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0, "rmse_P": 50.0},
    }
    # A better causal temperature trajectory may accompany worse free-run Q/P:
    # those values describe different actions and are not a model regression.
    assert rb._strict_policy_regression(
        rb._policy_comparison_errors(candidate),
        rb._policy_comparison_errors(reference)) is None
    candidate["errors"]["rmse_Tz"] = 1.10
    assert rb._strict_policy_regression(
        rb._policy_comparison_errors(candidate),
        rb._policy_comparison_errors(reference)) is None
    candidate["errors"]["rmse_Tz"] = 1.1001
    assert rb._strict_policy_regression(
        rb._policy_comparison_errors(candidate),
        rb._policy_comparison_errors(reference)) == "rmse_Tz"
