"""FMU-free tests for candidate_policy_rollout deployment validation.

These tests verify that the strict candidate-in-the-loop free-run rollout:
- never reads future measured sp/sup_sp/actuator_meas/Qrad as forecast inputs
- fails closed on missing start states, mixed topology, short forecasts
- holds the first block action correctly and propagates dynamic states
- passes init=opt['decisions'] to the next forecast_fn call
- never calls _validation_actuator or advance_bench_estimator
"""
import importlib.util as _ilu
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_rollout_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
mc.configure({"zones": [{"id": "z", "floor": 0, "envelope": 14.0,
                          "emitter": 60.0, "internal": 1.0, "solar": 1.0}],
              "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)

N_STEPS = 17  # indices 0..16; n_data-1 = 16 allows segment_len=16
BLOCK = 8  # block_h=2 -> 8 steps of 900 s


def _data(n=N_STEPS):
    """Minimal held-out dataset with measured channels (single zone)."""
    return {
        "T_o": np.full(n, 5.0),
        "T_att": np.full(n, 8.0),
        "S": np.zeros(n),
        "I": np.zeros(n),
        "Qv": np.full(n, 60.0),
        "Tz": np.full((n, mc.NZ), 20.0),
        "Qrad": np.full((n, mc.NC), 100.0),
        "sp": np.full((n, mc.NC), 21.0),
        "sup_sp": np.full(n, 40.0),
        "actuator_meas": np.ones(n),
    }


def _exogenous_forecast(n=BLOCK, t_o=5.0):
    """Exogenous-only forecast dict (no measured targets)."""
    return {
        "T_o": np.full(n, t_o),
        "T_att": np.full(n, 8.0),
        "S": np.zeros(n),
        "I": np.zeros(n),
        "Qv": np.full(n, 60.0),
        "sp_base": np.full((n, mc.NC), 21.0),
        "sup_base": np.full(n, 40.0),
        "price_eff": np.zeros(n),
    }


def _make_forecast_fn(track, n=BLOCK, t_o=5.0):
    def fn(k, state, init):
        track.append({"k": k, "x": np.asarray(state["x"]).copy(),
                      "d": np.asarray(state["d"]).copy(), "init": init})
        return _exogenous_forecast(n=n, t_o=t_o)
    return fn


def _make_action_fn(track, sp_value=21.0, sup_value=40.0):
    def fn(opt, forecast, state):
        track.append({"opt": opt, "forecast": forecast, "state": state})
        n = len(forecast["T_o"])
        return {
            "sp": np.full((n, mc.NC), sp_value),
            "sup": np.full(n, sup_value),
        }
    return fn


def _make_optimise_fn(track, decisions=None):
    def fn(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        track.append({
            "x0": np.asarray(x0).copy(),
            "d0": np.asarray(d0).copy(),
            "plant": dict(plant),
            "inp": {k: (np.asarray(v).copy() if not isinstance(v, dict) else v)
                    for k, v in inp.items()},
            "sp_base": np.asarray(sp_base).copy(),
            "sup_base": np.asarray(sup_base).copy(),
            "ctx": dict(ctx),
            "kw": kw,
        })
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": decisions if decisions is not None
            else {"shift": np.zeros(1), "sup": np.asarray(sup_base[:1]).copy()},
            "res": None,
        }
    return fn


def _make_simulate_fn(track, tw_end=None, temp_step=0.1):
    def fn(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        n = len(sup)
        track.append({
            "x0": np.asarray(x0).copy(),
            "d0": np.asarray(d0).copy(),
            "plant": dict(plant),
            "inp": {k: (np.asarray(v).copy() if not isinstance(v, dict) else v)
                    for k, v in inp.items()},
            "sp": np.asarray(sp).copy(),
            "sup": np.asarray(sup).copy(),
            "actuator": None if actuator is None else np.asarray(actuator).copy(),
        })
        T = np.full((n + 1, mc.NX), 20.0)
        T[1:, :mc.NZ] = 20.0 + temp_step * np.arange(1, n + 1)[:, None]
        result = {
            "T": T,
            "Q": np.full((n, mc.NC), 100.0),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.zeros(n),
            "Tw": np.full(n, 40.0),
        }
        if tw_end is not None:
            result["Tw_end"] = tw_end
        return result
    return fn


def _run_rollout(data, forecast_fn, action_fn, optimise_fn, simulate_fn,
                 plant=None, starts=(0,), segment_len=8, block_h=2,
                 horizon_steps=None, tail_steps=None, optimise_options=None):
    return mc.candidate_policy_rollout(
        P, plant if plant is not None else mc.DEFAULT_PLANT, data, list(starts),
        forecast_fn, action_fn,
        block_h=block_h, segment_len=segment_len,
        horizon_steps=horizon_steps, tail_steps=tail_steps,
        optimise_fn=optimise_fn, simulate_fn=simulate_fn,
        optimise_options=optimise_options)


# --------------------------------------------------------------------------- invariance

def test_future_measured_targets_never_reach_forecast_or_simulate():
    """Mutating future sp/sup/actuator/Qrad must not change actions/predictions.

    Only the scoring errors (rmse_Q) may change; the policy and predictions
    must be bit-identical.
    """
    data = _data()

    def run(d):
        f_track, a_track, o_track, s_track = [], [], [], []
        result = _run_rollout(
            d, _make_forecast_fn(f_track), _make_action_fn(a_track),
            _make_optimise_fn(o_track), _make_simulate_fn(s_track))
        actions = [(r["action_sp"].copy(), r["action_sup"]) for r in result["records"]]
        preds = [r["pred_Tz"].copy() for r in result["records"]]
        return result, actions, preds

    result_a, actions_a, preds_a = run(data)

    mutant = dict(data)
    mutant["sp"] = np.full((N_STEPS, mc.NC), 99.0)
    mutant["sup_sp"] = np.full(N_STEPS, 99.0)
    mutant["actuator_meas"] = np.zeros(N_STEPS)
    mutant["Qrad"] = np.full((N_STEPS, mc.NC), 9999.0)
    result_b, actions_b, preds_b = run(mutant)

    # Actions and predictions must be identical.
    assert len(actions_a) == len(actions_b)
    for (sp_a, sup_a), (sp_b, sup_b) in zip(actions_a, actions_b):
        np.testing.assert_array_equal(sp_a, sp_b)
        assert sup_a == sup_b
    for a, b in zip(preds_a, preds_b):
        np.testing.assert_array_equal(a, b)

    # Only the Q scoring changes (Qrad is a scoring target, not an input).
    assert result_a["errors"]["rmse_Q"] != result_b["errors"]["rmse_Q"]
    # Tz scoring is unchanged (Tz was not mutated).
    assert result_a["errors"]["rmse_Tz"] == pytest.approx(result_b["errors"]["rmse_Tz"])


def test_target_mutations_do_not_alter_policy():
    """Mutating measured Tz after the segment start must not alter the policy."""
    data = _data()

    def run(d):
        f_track, a_track, o_track, s_track = [], [], [], []
        result = _run_rollout(
            d, _make_forecast_fn(f_track), _make_action_fn(a_track),
            _make_optimise_fn(o_track), _make_simulate_fn(s_track))
        actions = [(r["action_sp"].copy(), r["action_sup"]) for r in result["records"]]
        return result, actions

    _, actions_a = run(data)

    mutant = dict(data)
    # Mutate Tz AFTER the segment start (index 0 is the start state).
    mutant["Tz"] = np.full((N_STEPS, mc.NZ), 20.0)
    mutant["Tz"][1:] = 35.0  # Wildly different future temperatures.
    _, actions_b = run(mutant)

    # The policy (actions) must be identical: future Tz is a scoring target,
    # never a forecast input.  Only the start state (index 0) is read.
    for (sp_a, sup_a), (sp_b, sup_b) in zip(actions_a, actions_b):
        np.testing.assert_array_equal(sp_a, sp_b)
        assert sup_a == sup_b


# --------------------------------------------------------------------------- fail closed

def test_missing_tz_start_state_fails_closed():
    """Missing Tz at the segment start must mark the rollout invalid."""
    data = _data()
    data.pop("Tz")
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]))
    assert result["valid"] is False
    assert any("start initialization" in r for r in result["validity_reasons"])


def test_missing_water_start_state_fails_closed_for_storage_plant():
    """A storage plant without measured Tw_start must fail closed (no stale reuse)."""
    data = _data()
    # No Tw_start / water_mass_start channels at all.
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0, storage_T0=55.0)
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]), plant=plant)
    assert result["valid"] is False
    assert any("start initialization" in r for r in result["validity_reasons"])


def test_interval_only_water_fails_closed():
    """Interval-average Tw (no Tw_start) must fail closed with require_start=True."""
    data = _data()
    data["Tw"] = np.full((N_STEPS, 1), 30.0)       # interval average only
    data["water_mass"] = np.full((N_STEPS, 1), 1.0)  # interval average only
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0)
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]), plant=plant)
    assert result["valid"] is False
    assert any("start initialization" in r for r in result["validity_reasons"])


def test_mixed_topology_fails_closed():
    """Mixed/multi-tank water topology must fail closed."""
    data = _data()
    data["water_topology"] = {"supported_single_tank": False}
    data["Tw_start"] = np.full((N_STEPS, 1), 50.0)
    data["water_mass_start"] = np.full((N_STEPS, 1), 1.0)
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0)
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]), plant=plant)
    assert result["valid"] is False
    assert any("start initialization" in r for r in result["validity_reasons"])


def test_forecast_allowlist_rejects_measured_targets():
    """forecast_fn returning measured target keys must be rejected."""
    data = _data()

    def bad_forecast(k, state, init):
        return {
            "T_o": np.full(BLOCK, 5.0),
            "sp": np.full((BLOCK, mc.NC), 21.0),  # measured target: NOT allowed
        }

    result = _run_rollout(
        data, bad_forecast, _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]))
    assert result["valid"] is False
    assert any("allowlist" in r for r in result["validity_reasons"])


def test_forecast_allowlist_rejects_actuator_meas():
    """forecast_fn returning actuator_meas must be rejected."""
    data = _data()

    def bad_forecast(k, state, init):
        return {
            "T_o": np.full(BLOCK, 5.0),
            "actuator_meas": np.ones(BLOCK),  # measured target: NOT allowed
        }

    result = _run_rollout(
        data, bad_forecast, _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]))
    assert result["valid"] is False
    assert any("allowlist" in r for r in result["validity_reasons"])


def test_short_forecast_raises_not_edge_padded():
    """Short forecast arrays must raise, never be edge-padded."""
    data = _data()

    def short_forecast(k, state, init):
        return {
            "T_o": np.full(2, 5.0),  # Only 2 steps; BLOCK=8 required.
            "T_att": np.full(BLOCK, 8.0),
            "S": np.zeros(BLOCK),
            "I": np.zeros(BLOCK),
            "Qv": np.full(BLOCK, 60.0),
        }

    result = _run_rollout(
        data, short_forecast, _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]))
    assert result["valid"] is False
    assert any("edge-padded" in r or "short" in r or "required" in r
               for r in result["validity_reasons"])


# --------------------------------------------------------------------------- block semantics

def test_first_block_action_is_held_for_block_duration():
    """The action_fn result must be held constant for the whole control block."""
    data = _data()
    s_track = []

    def action_fn(opt, forecast, state):
        n = len(forecast["T_o"])
        return {
            "sp": np.full((n, mc.NC), 22.5),
            "sup": np.full(n, 45.0),
            "actuator": np.full(n, 0.75),
        }

    result = _run_rollout(
        data, _make_forecast_fn([]), action_fn,
        _make_optimise_fn([]), _make_simulate_fn(s_track))

    assert result["valid"] is True
    assert len(s_track) >= 1
    first = s_track[0]
    np.testing.assert_array_equal(first["sp"], np.full((BLOCK, mc.NC), 22.5))
    np.testing.assert_array_equal(first["sup"], np.full(BLOCK, 45.0))
    np.testing.assert_array_equal(first["actuator"], np.full(BLOCK, 0.75))


def test_init_decisions_passed_to_next_forecast_call():
    """opt['decisions'] from one block must be init for the next forecast_fn call."""
    data = _data()
    f_track = []

    def fake_opt(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": {"shift": np.full(1, 0.5), "sup": np.asarray(sup_base[:1]).copy()},
        }

    result = _run_rollout(
        data, _make_forecast_fn(f_track), _make_action_fn([]),
        fake_opt, _make_simulate_fn([]), segment_len=16)

    assert result["valid"] is True
    assert len(f_track) >= 2
    # First block: init is None.
    assert f_track[0]["init"] is None
    # Second block: init is the decisions from the first optimise call.
    assert f_track[1]["init"] is not None
    assert "shift" in f_track[1]["init"]
    np.testing.assert_array_equal(f_track[1]["init"]["shift"], np.array([0.5]))


# --------------------------------------------------------------------------- dynamic state propagation

def test_storage_tw_end_propagates_to_next_block():
    """Tw_end from simulate must become storage_T0 for the next block's plant."""
    data = _data()
    data["Tw_start"] = np.full((N_STEPS, 1), 50.0)
    data["water_mass_start"] = np.full((N_STEPS, 1), 1.0)
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0)
    o_track = []

    def fake_opt(sys, p, pl, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        o_track.append({"plant": dict(pl)})
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": {"shift": np.zeros(1)},
        }

    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        fake_opt, _make_simulate_fn([], tw_end=55.0),
        plant=plant, segment_len=16)

    assert result["valid"] is True
    assert len(o_track) >= 2
    # First optimise call: storage_T0 from measured Tw_start (50.0).
    assert o_track[0]["plant"]["storage_T0"] == pytest.approx(50.0)
    # Second optimise call: storage_T0 from the previous block's Tw_end (55.0).
    assert o_track[1]["plant"]["storage_T0"] == pytest.approx(55.0)


def test_missing_tw_end_for_storage_plant_marks_invalid():
    """A storage plant whose simulate result lacks Tw_end must mark invalid."""
    data = _data()
    data["Tw_start"] = np.full((N_STEPS, 1), 50.0)
    data["water_mass_start"] = np.full((N_STEPS, 1), 1.0)
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0)

    def sim_without_tw_end(sys, p, pl, x0, d0, inp, sp, sup,
                           tau_d=6 * 3600.0, actuator=None):
        n = len(sup)
        return {
            "T": np.full((n + 1, mc.NX), 20.0),
            "Q": np.zeros((n, mc.NC)),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.zeros(n),
            "Tw": np.full(n, 40.0),
            # No Tw_end!
        }

    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), sim_without_tw_end,
        plant=plant, segment_len=16)
    assert result["valid"] is False
    assert any("Tw_end" in r or "state propagation" in r
               for r in result["validity_reasons"])


def test_disturbance_fades_between_blocks():
    """The disturbance state must fade with tau_d between blocks."""
    data = _data()
    data["d0"] = np.full(mc.NZ, 100.0)
    o_track = []

    def fake_opt(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        o_track.append({"d0": np.asarray(d0).copy()})
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": {"shift": np.zeros(1)},
        }

    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        fake_opt, _make_simulate_fn([]), segment_len=16)

    assert result["valid"] is True
    assert len(o_track) >= 2
    # First block: d0 = 100 (from measured d0 channel).
    np.testing.assert_array_equal(o_track[0]["d0"], np.full(mc.NZ, 100.0))
    # Second block: d0 faded by exp(-BLOCK * DT / tau_d).
    expected = 100.0 * np.exp(-BLOCK * mc.DT / (6 * 3600.0))
    np.testing.assert_allclose(o_track[1]["d0"], np.full(mc.NZ, expected), rtol=1e-10)


# --------------------------------------------------------------------------- no replay fallback

def test_never_calls_validation_actuator(monkeypatch):
    """candidate_policy_rollout must never call _validation_actuator."""
    def boom(data):
        raise AssertionError("_validation_actuator must not be called")
    monkeypatch.setattr(mc, "_validation_actuator", boom)

    data = _data()
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]))
    assert result["valid"] is True


def test_optimise_failure_marks_invalid_no_replay():
    """An optimise failure must mark the rollout invalid, not fall back to replay."""
    data = _data()

    def failing_opt(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        raise RuntimeError("optimise exploded")

    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        failing_opt, _make_simulate_fn([]))
    assert result["valid"] is False
    assert any("optimise failed" in r for r in result["validity_reasons"])
    # No records should be produced after the failure (no replay fallback).
    assert len(result["records"]) == 0


def test_simulate_failure_marks_invalid_no_replay():
    """A simulate failure must mark the rollout invalid, not fall back to replay."""
    data = _data()

    def failing_sim(sys, p, plant, x0, d0, inp, sp, sup,
                    tau_d=6 * 3600.0, actuator=None):
        raise RuntimeError("simulate exploded")

    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), failing_sim)
    assert result["valid"] is False
    assert any("simulate failed" in r for r in result["validity_reasons"])
    assert len(result["records"]) == 0


# --------------------------------------------------------------------------- deterministic callbacks

def test_prior_and_candidate_callbacks_receive_identical_forecasts():
    """The rollout driver calls forecast_fn deterministically.

    Two runs with the same (p, plant) and same exogenous forecast values must
    call forecast_fn with identical (k, state, init) sequences, regardless of
    callback identity.  This guarantees a fair prior-vs-candidate comparison.
    """
    data = _data()

    def run(track):
        _run_rollout(
            data, _make_forecast_fn(track), _make_action_fn([]),
            _make_optimise_fn([]), _make_simulate_fn([]))

    prior_track = []
    cand_track = []
    run(prior_track)
    run(cand_track)

    assert len(prior_track) == len(cand_track)
    assert len(prior_track) >= 1
    for a, b in zip(prior_track, cand_track):
        assert a["k"] == b["k"]
        np.testing.assert_array_equal(a["x"], b["x"])
        np.testing.assert_array_equal(a["d"], b["d"])
        if a["init"] is None:
            assert b["init"] is None
        else:
            assert b["init"] is not None
            for key in a["init"]:
                np.testing.assert_array_equal(a["init"][key], b["init"][key])


def test_records_contain_per_step_predictions_and_scores():
    """Per-step records must carry predictions, measurements, and applied actions."""
    data = _data()
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]))

    assert result["valid"] is True
    assert len(result["records"]) > 0
    rec = result["records"][0]
    assert "segment" in rec and "step" in rec
    assert rec["pred_Tz"] is not None
    assert rec["meas_Tz"] is not None
    assert rec["action_sp"] is not None
    assert rec["action_sup"] is not None
    # Aggregate errors are present.
    assert "rmse_Tz" in result["errors"]
    assert "rmse_Q" in result["errors"]
    assert np.isfinite(result["errors"]["rmse_Tz"])


# --------------------------------------------------------------------------- horizon support

def test_optimise_sees_full_horizon_only_first_block_applied():
    """optimise must receive the full horizon; simulate applies only the first block.

    Uses horizon-row values that differ per row so we can prove optimise sees
    rows beyond the first block, while the simulate call only receives the
    first BLOCK rows.
    """
    HORIZON = 16  # 4 blocks of 4 steps... actually block_h=2 -> 8 steps/block
    data = _data()
    o_track = []
    s_track = []

    def horizon_forecast(k, state, init):
        # Each row has a distinctive value: row j has T_o = 5.0 + j.
        return {
            "T_o": np.array([5.0 + j for j in range(HORIZON)]),
            "T_att": np.full(HORIZON, 8.0),
            "S": np.zeros(HORIZON),
            "I": np.zeros(HORIZON),
            "Qv": np.full(HORIZON, 60.0),
            "sp_base": np.full((HORIZON, mc.NC), 21.0),
            "sup_base": np.full(HORIZON, 40.0),
        }

    def fake_opt(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        o_track.append({
            "inp_T_o": np.asarray(inp["T_o"]).copy(),
            "sp_base_len": len(sp_base),
            "sup_base_len": len(sup_base),
        })
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": {"shift": np.zeros(1)},
        }

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        s_track.append({
            "inp_T_o": np.asarray(inp["T_o"]).copy(),
            "sp_len": len(sp),
            "sup_len": len(sup),
        })
        n = len(sup)
        T = np.full((n + 1, mc.NX), 20.0)
        return {
            "T": T,
            "Q": np.zeros((n, mc.NC)),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.zeros(n),
            "Tw": np.full(n, 40.0),
        }

    result = _run_rollout(
        data, horizon_forecast, _make_action_fn([]),
        fake_opt, fake_sim,
        segment_len=HORIZON, horizon_steps=HORIZON)

    assert result["valid"] is True
    # optimise saw the full horizon (16 rows), with row-distinctive values.
    assert len(o_track) >= 1
    np.testing.assert_array_equal(
        o_track[0]["inp_T_o"], np.array([5.0 + j for j in range(HORIZON)]))
    assert o_track[0]["sp_base_len"] == HORIZON
    assert o_track[0]["sup_base_len"] == HORIZON
    # simulate saw only the first block (8 rows).
    assert len(s_track) >= 1
    np.testing.assert_array_equal(
        s_track[0]["inp_T_o"], np.array([5.0 + j for j in range(BLOCK)]))
    assert s_track[0]["sp_len"] == BLOCK
    assert s_track[0]["sup_len"] == BLOCK


def test_horizon_shorter_than_block_raises():
    """horizon_steps must be >= the control block length."""
    data = _data()
    with pytest.raises(ValueError, match="horizon_steps"):
        _run_rollout(
            data, _make_forecast_fn([]), _make_action_fn([]),
            _make_optimise_fn([]), _make_simulate_fn([]),
            horizon_steps=4)  # block is 8 steps


def test_short_scoring_segment_keeps_full_horizon():
    """A short scoring segment may use a full, non-shortened MPC horizon."""
    data = _data()
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]),
        segment_len=4, horizon_steps=8)
    assert result["valid"] is True
    assert len(result["records"]) == 4


def test_segment_len_exceeding_data_fails_closed():
    """segment_len exceeding available data must raise, not silently shorten."""
    data = _data()
    with pytest.raises(ValueError, match="exceeds the available data"):
        _run_rollout(
            data, _make_forecast_fn([]), _make_action_fn([]),
            _make_optimise_fn([]), _make_simulate_fn([]),
            segment_len=100)  # way beyond data length


def test_short_horizon_forecast_raises_not_edge_padded():
    """A forecast shorter than horizon_steps must raise, not be edge-padded."""
    data = _data()

    def short_horizon_forecast(k, state, init):
        return {
            "T_o": np.full(4, 5.0),  # Only 4 rows; horizon=8 required.
            "T_att": np.full(8, 8.0),
            "S": np.zeros(8),
            "I": np.zeros(8),
            "Qv": np.full(8, 60.0),
        }

    result = _run_rollout(
        data, short_horizon_forecast, _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]),
        horizon_steps=8)
    assert result["valid"] is False
    assert any("edge-padded" in r or "required" in r
               for r in result["validity_reasons"])


# --------------------------------------------------------------------------- context forwarding

def test_bench_run_mpc_context_forwarded_to_optimise():
    """Bench run_mpc ctx keys must be forwarded to optimise in ctx."""
    data = _data()
    HORIZON = 8
    TAIL = 4
    o_track = []

    def bench_forecast(k, state, init):
        return {
            "T_o": np.full(HORIZON, 5.0),
            "T_att": np.full(HORIZON, 8.0),
            "S": np.zeros(HORIZON),
            "I": np.zeros(HORIZON),
            "Qv": np.full(HORIZON, 60.0),
            "sp_base": np.full((HORIZON, mc.NC), 21.0),
            "sup_base": np.full(HORIZON, 40.0),
            # Horizon comfort bands.
            "pref": np.full((HORIZON, mc.NC), 21.0),
            "lower": np.full((HORIZON, mc.NC), 20.0),
            "upper": np.full((HORIZON, mc.NC), 24.0),
            "warm": np.full((HORIZON, mc.NC), 24.0),
            "price_eff": np.full(HORIZON, 0.25),
            "comfort_weight": np.ones(HORIZON),
            # Hard control band (bench: _control_band_intersection).
            "control_lower": np.full((HORIZON, mc.NC), 20.0),
            "control_upper": np.full((HORIZON, mc.NC), 23.0),
            # Tail context.
            "tail_n": TAIL,
            "tail_inp": {"T_o": np.full(TAIL, 6.0), "T_att": np.full(TAIL, 9.0)},
            "tail_sp": np.full((TAIL, mc.NC), 21.0),
            "tail_sup": np.full(TAIL, 38.0),
            "tail_price_eff": np.full(TAIL, 0.30),
            "tail_pref": np.full((TAIL, mc.NC), 21.0),
            "tail_lower": np.full((TAIL, mc.NC), 20.0),
            "tail_upper": np.full((TAIL, mc.NC), 24.0),
            "tail_warm": np.full((TAIL, mc.NC), 24.0),
            "tail_comfort_weight": np.ones(TAIL),
            # Terminal comfort guard.
            "terminal_comfort_guard": True,
            # Actuator spec.
            "actuator": {"base": np.full(HORIZON, 1.0), "levels": [0.0, 1.0]},
            "actuator_off_supply": 20.0,
            # Gas / thermal carrier pricing.
            "heat_carrier": "gas",
            "price_gas": np.full(HORIZON, 0.08),
            "gas_eta": 0.95,
            "q_loss_w": 0.0,
            "tail_price_gas": np.full(TAIL, 0.08),
        }

    def fake_opt(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        o_track.append({"ctx": dict(ctx)})
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": {"shift": np.zeros(1)},
        }

    result = _run_rollout(
        data, bench_forecast, _make_action_fn([]),
        fake_opt, _make_simulate_fn([]),
        segment_len=HORIZON, horizon_steps=HORIZON, tail_steps=TAIL)

    assert result["valid"] is True
    assert len(o_track) >= 1
    ctx = o_track[0]["ctx"]

    # Horizon bands and prices.
    assert ctx["pref"].shape == (HORIZON, mc.NC)
    assert ctx["lower"].shape == (HORIZON, mc.NC)
    assert ctx["upper"].shape == (HORIZON, mc.NC)
    assert ctx["price_eff"].shape == (HORIZON,)
    assert ctx["comfort_weight"].shape == (HORIZON,)

    # Hard control band.
    assert "control_lower" in ctx
    assert "control_upper" in ctx
    assert ctx["control_lower"].shape == (HORIZON, mc.NC)
    assert ctx["control_upper"].shape == (HORIZON, mc.NC)

    # Tail context.
    assert ctx["tail_n"] == TAIL
    assert "tail_inp" in ctx
    assert ctx["tail_inp"]["T_o"].shape == (TAIL,)
    assert ctx["tail_sp"].shape == (TAIL, mc.NC)
    assert ctx["tail_sup"].shape == (TAIL,)
    assert ctx["tail_price_eff"].shape == (TAIL,)
    assert ctx["tail_pref"].shape == (TAIL, mc.NC)
    assert ctx["tail_lower"].shape == (TAIL, mc.NC)
    assert ctx["tail_upper"].shape == (TAIL, mc.NC)
    assert ctx["tail_warm"].shape == (TAIL, mc.NC)
    assert ctx["tail_comfort_weight"].shape == (TAIL,)
    assert ctx["tail_price_gas"].shape == (TAIL,)

    # Terminal comfort guard.
    assert ctx["terminal_comfort_guard"] is True

    # Actuator spec.
    assert "actuator" in ctx
    assert ctx["actuator"]["levels"] == [0.0, 1.0]
    assert ctx["actuator_off_supply"] == 20.0

    # Gas / thermal carrier pricing.
    assert ctx["heat_carrier"] == "gas"
    assert ctx["price_gas"].shape == (HORIZON,)
    assert ctx["gas_eta"] == 0.95
    assert ctx["q_loss_w"] == 0.0


def test_simulator_inputs_exclude_context_keys():
    """Context keys must be filtered out of the simulator input dict."""
    data = _data()
    HORIZON = 8
    s_track = []

    def ctx_forecast(k, state, init):
        return {
            "T_o": np.full(HORIZON, 5.0),
            "T_att": np.full(HORIZON, 8.0),
            "S": np.zeros(HORIZON),
            "I": np.zeros(HORIZON),
            "Qv": np.full(HORIZON, 60.0),
            # Context keys that must NOT reach simulate().
            "pref": np.full((HORIZON, mc.NC), 21.0),
            "lower": np.full((HORIZON, mc.NC), 20.0),
            "upper": np.full((HORIZON, mc.NC), 24.0),
            "price_eff": np.full(HORIZON, 0.25),
            "control_lower": np.full((HORIZON, mc.NC), 20.0),
            "control_upper": np.full((HORIZON, mc.NC), 23.0),
            "sp_base": np.full((HORIZON, mc.NC), 21.0),
            "sup_base": np.full(HORIZON, 40.0),
            "tail_n": 4,
            "terminal_comfort_guard": True,
        }

    result = _run_rollout(
        data, ctx_forecast, _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn(s_track),
        segment_len=HORIZON, horizon_steps=HORIZON)

    assert result["valid"] is True
    assert len(s_track) >= 1
    sim_inp_keys = set(s_track[0]["inp"].keys())
    # Simulation inputs: only weather/schedule keys.
    assert "T_o" in sim_inp_keys
    assert "T_att" in sim_inp_keys
    assert "S" in sim_inp_keys
    assert "I" in sim_inp_keys
    assert "Qv" in sim_inp_keys
    # Context keys must NOT be in the simulator input dict.
    for forbidden in ("pref", "lower", "upper", "price_eff",
                      "control_lower", "control_upper",
                      "sp_base", "sup_base", "tail_n",
                      "terminal_comfort_guard"):
        assert forbidden not in sim_inp_keys, f"{forbidden} leaked into sim inputs"


def test_forbidden_measured_channels_rejected_as_arrays():
    """Measured sp/sup_sp/actuator_meas/Qrad/Tz as arrays must be rejected."""
    data = _data()

    for forbidden_key in ("sp", "sup_sp", "actuator_meas", "Qrad", "Tz"):
        def bad_forecast(k, state, init, fk=forbidden_key):
            return {
                "T_o": np.full(BLOCK, 5.0),
                "T_att": np.full(BLOCK, 8.0),
                "S": np.zeros(BLOCK),
                "I": np.zeros(BLOCK),
                "Qv": np.full(BLOCK, 60.0),
                fk: np.ones(BLOCK),  # measured channel as array: FORBIDDEN
            }

        result = _run_rollout(
            data, bad_forecast, _make_action_fn([]),
            _make_optimise_fn([]), _make_simulate_fn([]))
        assert result["valid"] is False, f"{forbidden_key} should be rejected"
        assert any("measured target" in r or "allowlist" in r
                   for r in result["validity_reasons"]), \
            f"expected measured-target rejection for {forbidden_key}"


def test_actuator_spec_dict_allowed_but_array_rejected():
    """ctx['actuator'] as a spec dict is allowed; as a raw array it is forbidden."""
    data = _data()
    HORIZON = 8

    # Spec dict: allowed.
    def spec_forecast(k, state, init):
        return {
            "T_o": np.full(HORIZON, 5.0),
            "T_att": np.full(HORIZON, 8.0),
            "S": np.zeros(HORIZON),
            "I": np.zeros(HORIZON),
            "Qv": np.full(HORIZON, 60.0),
            "actuator": {"base": np.full(HORIZON, 1.0), "levels": [0.0, 1.0]},
        }

    result = _run_rollout(
        data, spec_forecast, _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]),
        segment_len=HORIZON, horizon_steps=HORIZON)
    assert result["valid"] is True

    # Raw array: forbidden (measured actuator channel).
    def array_forecast(k, state, init):
        return {
            "T_o": np.full(HORIZON, 5.0),
            "T_att": np.full(HORIZON, 8.0),
            "S": np.zeros(HORIZON),
            "I": np.zeros(HORIZON),
            "Qv": np.full(HORIZON, 60.0),
            "actuator": np.ones(HORIZON),  # raw array: measured channel!
        }

    result = _run_rollout(
        data, array_forecast, _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]),
        segment_len=HORIZON, horizon_steps=HORIZON)
    assert result["valid"] is False
    assert any("measured target" in r for r in result["validity_reasons"])


def test_action_steps_separate_from_block_h():
    """block_h=2, action_steps=2, horizon_steps=8:

    - optimise must see the full horizon (8 rows)
    - simulate/action must be held for action_steps (2 rows)
    - the next call must occur after 2 rows with init=opt['decisions']
    - state['n_block'] must be the action hold length (2)
    """
    data = _data()
    HORIZON = 8
    ACTION = 2
    o_track = []
    s_track = []
    f_track = []

    def horizon_forecast(k, state, init):
        f_track.append({"k": k, "init": init, "n_block": state["n_block"]})
        # Row-distinctive values to prove horizon visibility.
        return {
            "T_o": np.array([5.0 + j for j in range(HORIZON)]),
            "T_att": np.full(HORIZON, 8.0),
            "S": np.zeros(HORIZON),
            "I": np.zeros(HORIZON),
            "Qv": np.full(HORIZON, 60.0),
            "sp_base": np.full((HORIZON, mc.NC), 21.0),
            "sup_base": np.full(HORIZON, 40.0),
        }

    def fake_opt(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        o_track.append({
            "inp_len": len(inp["T_o"]),
            "sp_base_len": len(sp_base),
            "sup_base_len": len(sup_base),
            "block_h": kw.get("block_h"),
        })
        n = len(sup_base)
        return {
            "sp": np.asarray(sp_base).copy(),
            "sup": np.asarray(sup_base).copy(),
            "decisions": {"shift": np.full(1, 0.25)},
        }

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        s_track.append({
            "inp_len": len(inp["T_o"]),
            "sp_len": len(sp),
            "sup_len": len(sup),
        })
        n = len(sup)
        T = np.full((n + 1, mc.NX), 20.0)
        return {
            "T": T,
            "Q": np.zeros((n, mc.NC)),
            "Qp": np.zeros((n, mc.NZ - mc.NC)),
            "P": np.zeros(n),
            "Tw": np.full(n, 40.0),
        }

    result = mc.candidate_policy_rollout(
        P, mc.DEFAULT_PLANT, data, [0],
        horizon_forecast,
        _make_action_fn([]),
        block_h=2, action_steps=ACTION, horizon_steps=HORIZON,
        segment_len=HORIZON,
        optimise_fn=fake_opt, simulate_fn=fake_sim)

    assert result["valid"] is True

    # optimise saw the full horizon (8 rows), with row-distinctive values.
    assert len(o_track) >= 1
    assert o_track[0]["inp_len"] == HORIZON
    assert o_track[0]["sp_base_len"] == HORIZON
    assert o_track[0]["sup_base_len"] == HORIZON
    assert o_track[0]["block_h"] == 2  # block_h passed to optimise

    # simulate saw only the action hold (2 rows).
    assert len(s_track) >= 1
    assert s_track[0]["inp_len"] == ACTION
    assert s_track[0]["sp_len"] == ACTION
    assert s_track[0]["sup_len"] == ACTION

    # The next forecast_fn call occurs after action_steps (2) rows.
    assert len(f_track) >= 2
    assert f_track[0]["k"] == 0
    assert f_track[0]["n_block"] == ACTION  # state['n_block'] = action hold
    assert f_track[0]["init"] is None
    assert f_track[1]["k"] == ACTION  # next origin advanced by action_steps
    assert f_track[1]["init"] is not None
    np.testing.assert_array_equal(f_track[1]["init"]["shift"], np.array([0.25]))


def test_optimise_options_are_forwarded_without_changing_rollout_control():
    """Deployment limits and case options reach optimise, not just the action."""
    data = _data()
    o_track = []
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn(o_track), _make_simulate_fn([]),
        optimise_options={"sup_limits": (20.0, 80.0),
                          "shift_set": (0.0,), "sup_delta": (0,)})
    assert result["valid"] is True
    assert o_track
    for call in o_track:
        assert call["kw"]["sup_limits"] == (20.0, 80.0)
        assert call["kw"]["shift_set"] == (0.0,)
        assert call["kw"]["sup_delta"] == (0,)
        assert call["kw"]["block_h"] == 2
        assert call["kw"]["tau_d"] == 6 * 3600.0


def test_optimise_options_cannot_override_rollout_controlled_arguments():
    data = _data()
    result = _run_rollout(
        data, _make_forecast_fn([]), _make_action_fn([]),
        _make_optimise_fn([]), _make_simulate_fn([]),
        optimise_options={"block_h": 99})
    assert result["valid"] is False
    assert any("rollout-controlled" in reason for reason in result["validity_reasons"])


def _causal_band_rollout(action_steps=4, predicted_columns=None):
    """Small deterministic rollout used by the measured-band regressions."""
    data = _data()
    data["Tz"][4, 0] = 22.0
    data["Tz"][8, 0] = 24.0
    error_history = []
    action_bands = []

    def forecast(k, state, init):
        n = 8
        return {
            "T_o": np.full(n, float(k)), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
            "sp_base": np.full((n, mc.NC), 21.0), "sup_base": np.full(n, 40.0),
            "price_eff": np.zeros(n), "pref": np.full((n, mc.NC), 21.0),
            "lower": np.full((n, mc.NC), 20.0), "upper": np.full((n, mc.NC), 24.0),
            "control_lower": np.full((n, mc.NC), 20.0),
            "control_upper": np.full((n, mc.NC), 24.0),
        }

    def band_fn(ctx, errors):
        error_history.append(np.asarray(errors, float).copy())
        # Also verify that the action function receives the adjusted band.
        ctx["control_lower"] = ctx["pref"] - 0.25
        return [None] * mc.NC

    def optimise(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kwargs):
        n = len(sup_base)
        width = mc.NX if predicted_columns is None else predicted_columns
        T = np.full((n + 1, width), 20.0)
        return {
            "sp": sp_base, "sup": sup_base, "decisions": {"shift": np.zeros(1)},
            "res": {"T": T, "Q": np.zeros((n, mc.NC))},
        }

    def action(opt, forecast_arg, state):
        action_bands.append(np.asarray(forecast_arg["control_lower"]).copy())
        n = int(state["n_block"])
        return {"sp": np.full((n, mc.NC), 21.0), "sup": np.full(n, 40.0)}

    def simulate(sys, p, plant, x0, d0, inp, sp, sup, **kwargs):
        n = len(sup)
        return {"T": np.full((n + 1, mc.NX), 20.0),
                "Q": np.zeros((n, mc.NC)), "Qp": np.zeros((n, mc.NZ - mc.NC)),
                "P": np.zeros(n), "Tw": np.full(n, 40.0)}

    result = mc.candidate_policy_rollout(
        P, mc.DEFAULT_PLANT, data, [0], forecast, action,
        block_h=2, action_steps=action_steps, horizon_steps=8,
        segment_len=12, optimise_fn=optimise, simulate_fn=simulate,
        measured_band=True, band_fn=band_fn)
    return result, error_history, action_bands


def test_measured_band_uses_only_the_active_one_hour_plan():
    result, errors, action_bands = _causal_band_rollout(action_steps=4)
    assert result["valid"] is True, result["validity_reasons"]
    assert len(errors) == 3
    assert errors[0].size == 0
    np.testing.assert_array_equal(errors[1], np.array([[4.0]]))
    np.testing.assert_array_equal(errors[2], np.array([[4.0], [16.0]]))
    # The adjusted band, not the static forecast band, reaches action clipping.
    assert action_bands
    for band in action_bands:
        np.testing.assert_allclose(band, 20.75)


def test_measured_band_rejects_fractional_error_indices(monkeypatch):
    original = mc._rollout_build_ctx

    def build_with_bad_map(forecast, horizon, tail):
        ctx = original(forecast, horizon, tail)
        ctx["score_map"] = {"error_zone_indices": (0.5,)}
        return ctx

    monkeypatch.setattr(mc, "_rollout_build_ctx", build_with_bad_map)
    with pytest.raises(ValueError, match="integral"):
        _causal_band_rollout(action_steps=4)


def test_measured_band_rejects_prediction_without_all_model_zones(monkeypatch):
    original = mc._rollout_build_ctx

    def build_with_map(forecast, horizon, tail):
        ctx = original(forecast, horizon, tail)
        ctx["score_map"] = {"error_zone_indices": (0,)}
        return ctx

    monkeypatch.setattr(mc, "_rollout_build_ctx", build_with_map)
    with pytest.raises(ValueError, match="every model zone"):
        _causal_band_rollout(action_steps=4, predicted_columns=0)


@pytest.mark.parametrize("action_steps", [1, 2, 8])
def test_measured_band_rejects_superseded_or_non_hour_plans(action_steps):
    result, errors, _ = _causal_band_rollout(action_steps=action_steps)
    assert result["valid"] is True, result["validity_reasons"]
    assert errors
    assert all(item.size == 0 for item in errors)


def test_segment_start_uses_measured_supply_temperature_not_requested_setpoint():
    data = _data()
    data["t_sup"] = np.full(len(data["T_o"]), 42.0)
    data["sup_sp"] = np.full(len(data["T_o"]), 99.0)
    _x, _d, plant = mc._rollout_segment_start(P, mc.DEFAULT_PLANT, data, 3)
    assert plant["supply_T0"] == pytest.approx(42.0)
