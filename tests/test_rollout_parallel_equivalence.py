"""Sequential vs parallel equivalence tests for candidate_policy_rollout.

The optimized rollout runs independent segment-start chains in a fork-based
process pool (max_workers=None) and merges the per-chain results in start
order.  These tests verify that:

- sequential (max_workers=1) and parallel (max_workers=None) execution
  produce identical result dicts (records, errors, valid, validity_reasons),
- chain failures and start-initialization failures are merged identically,
- segment_len boundary errors raise identically in both modes,
- the parallel dispatcher actually engages when fork is available and the
  process is single-threaded (it must not silently fall back).

Blocks within a chain are never parallelised; only independent chains are.
"""
import importlib.util as _ilu
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_rollout_par_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
import sys as _sys
_sys.modules["mpc_core_rollout_par_copy"] = mc  # resolvable by fork workers
_spec.loader.exec_module(mc)
mc.configure({"zones": [{"id": "z", "floor": 0, "envelope": 14.0,
                          "emitter": 60.0, "internal": 1.0, "solar": 1.0}],
              "attic": True})

N_STEPS = 24
BLOCK = 8


def _data(n=N_STEPS):
    return {
        "T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
        "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
        "Tz": np.full((n, mc.NZ), 20.0), "Qrad": np.full((n, mc.NC), 100.0),
        "sp": np.full((n, mc.NC), 21.0), "sup_sp": np.full(n, 40.0),
        "actuator_meas": np.ones(n), "Pelec": np.full(n, 500.0),
    }


def _forecast_fn(fail_at=None):
    def fn(k, state, init):
        if fail_at is not None and k == fail_at:
            raise RuntimeError(f"forecast boom at {k}")
        n = BLOCK
        return {"T_o": np.full(n, 5.0 + 0.01 * k), "T_att": np.full(n, 8.0),
                "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
                "sp_base": np.full((n, mc.NC), 21.0),
                "sup_base": np.full(n, 40.0 + 0.1 * k),
                "price_eff": np.zeros(n)}
    return fn


def _action_fn():
    def fn(opt, forecast, state):
        n = len(forecast["T_o"])
        return {"sp": np.full((n, mc.NC), 21.0), "sup": np.full(n, 40.0)}
    return fn


def _optimise_fn():
    def fn(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        n = len(sup_base)
        return {"sp": np.asarray(sp_base).copy(), "sup": np.asarray(sup_base).copy(),
                "decisions": {"shift": np.zeros(1), "sup": np.asarray(sup_base[:1]).copy()},
                "res": {"T": np.full((n + 1, mc.NX), 20.0)}}
    return fn


def _simulate_fn():
    def fn(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        n = len(sup)
        T = np.full((n + 1, mc.NX), 20.0)
        T[1:, :mc.NZ] = 20.0 + 0.1 * np.arange(1, n + 1)[:, None]
        return {"T": T, "Q": np.full((n, mc.NC), 100.0),
                "Qp": np.zeros((n, mc.NZ - mc.NC)), "P": np.full(n, 500.0),
                "Tw": np.full(n, 40.0)}
    return fn


def _run(starts, segment_len, fail_at=None, data=None, **kw):
    data = _data() if data is None else data
    return mc.candidate_policy_rollout(
        mc.default_params(), dict(mc.DEFAULT_PLANT), data, starts,
        _forecast_fn(fail_at), _action_fn(), block_h=2, segment_len=segment_len,
        optimise_fn=_optimise_fn(), simulate_fn=_simulate_fn(), **kw)


def _assert_same(r1, r2):
    assert r1["valid"] == r2["valid"]
    assert r1["validity_reasons"] == r2["validity_reasons"]
    for k in ("rmse_Tz", "rmse_Q", "rmse_P"):
        a, b = r1["errors"][k], r2["errors"][k]
        assert (np.isnan(a) and np.isnan(b)) or a == b
    assert len(r1["records"]) == len(r2["records"])
    for a, b in zip(r1["records"], r2["records"]):
        assert set(a) == set(b)
        for key in a:
            va, vb = a[key], b[key]
            if va is None or vb is None:
                assert va is vb
            else:
                np.testing.assert_array_equal(np.asarray(va), np.asarray(vb))


def test_sequential_vs_parallel_identical():
    r_seq = _run([0, 8], segment_len=8, max_workers=1)
    r_par = _run([0, 8], segment_len=8, max_workers=None)
    _assert_same(r_seq, r_par)
    assert r_seq["valid"] and len(r_seq["records"]) == 16


def test_parallel_engages_when_safe():
    import multiprocessing as mp
    import threading
    try:
        mp.get_context("fork")
        fork_ok = True
    except (ValueError, AttributeError):
        fork_ok = False
    if not fork_ok or threading.active_count() != 1:
        pytest.skip("fork parallelism not available in this process")
    pairs = [(0, 8), (8, 16)]
    kwargs = dict(p=mc.default_params(), plant=dict(mc.DEFAULT_PLANT),
                  data=_data(), time_grid=np.arange(N_STEPS, dtype=float) * mc.DT,
                  sysd=mc.build_system(mc.default_params()),
                  forecast_fn=_forecast_fn(), action_fn=_action_fn(),
                  optimise_fn=_optimise_fn(), simulate_fn=_simulate_fn(),
                  block_h=2, action_len=BLOCK, horizon=BLOCK, tail=0,
                  tau_d=6 * 3600.0, weights=None, optimise_options=None,
                  measured_band=False, band_fn=None, apply_all=False)
    results = mc._rollout_chains_parallel(pairs, kwargs, None)
    assert results is not None, "parallel dispatcher silently fell back"
    assert len(results) == 2
    # Per-chain results must match sequential per-chain execution.
    for (s0, seg_end), r in zip(pairs, results):
        r_seq = mc._rollout_segment_chain(s0=s0, seg_end=seg_end, **kwargs)
        assert r["valid"] == r_seq["valid"]
        assert r["validity_reasons"] == r_seq["validity_reasons"]
        assert len(r["records"]) == len(r_seq["records"])
        for key in ("records", "tz_errors", "q_errors", "p_errors"):
            for a, b in zip(r[key], r_seq[key]):
                if isinstance(a, dict):
                    assert set(a) == set(b)
                    for k2 in a:
                        va, vb = a[k2], b[k2]
                        if va is None or vb is None:
                            assert va is vb
                        else:
                            np.testing.assert_array_equal(
                                np.asarray(va), np.asarray(vb))
                else:
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_chain_failure_merged_identically():
    r_seq = _run([0, 8], segment_len=8, fail_at=8, max_workers=1)
    r_par = _run([0, 8], segment_len=8, fail_at=8, max_workers=None)
    _assert_same(r_seq, r_par)
    assert not r_seq["valid"]
    assert any("forecast failed" in reason for reason in r_seq["validity_reasons"])


def test_start_init_failure_merged_identically():
    data = _data()
    del data["Tz"]
    r_seq = _run([0, 8], segment_len=8, data=data, max_workers=1)
    r_par = _run([0, 8], segment_len=8, data=data, max_workers=None)
    _assert_same(r_seq, r_par)
    assert not r_seq["valid"]


def test_segment_len_boundary_error_identical():
    with pytest.raises(ValueError):
        _run([0, 20], segment_len=8, max_workers=1)
    with pytest.raises(ValueError):
        _run([0, 20], segment_len=8, max_workers=None)


def test_single_start_matches():
    r_seq = _run([0], segment_len=8, max_workers=1)
    r_par = _run([0], segment_len=8, max_workers=None)
    _assert_same(r_seq, r_par)
