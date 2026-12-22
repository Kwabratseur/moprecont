"""Regression tests for the simulate_valve_dynamics hot-loop optimization.

Two layers:

1. Bit-exactness properties of the scalar hot paths.  The optimized inner
   loop replaces tiny numpy ufunc calls with scalar Python arithmetic for the
   fixed NC == 2 twozone shapes.  These tests pin the platform properties the
   scalar paths rely on (IEEE arithmetic, np.sum order for two elements,
   clip/maximum signed-zero behaviour, math.exp/pow/expm1 vs numpy ufuncs),
   so a numpy behaviour change fails loudly instead of silently changing
   simulation results.

2. Old-vs-new full result dict equivalence, when the pre-optimization module
   copy is available at /tmp/mpc_core_before_valve_opt.py (created before the
   optimization; skipped otherwise so the suite stays portable).
"""
import importlib.util as _ilu
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BEFORE = "/tmp/mpc_core_before_valve_opt.py"

_spec = _ilu.spec_from_file_location(
    "mpc_core_valve_opt_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
mc.configure({"zones": [
    {"id": "day", "floor": 0, "envelope": 14.0, "emitter": 100.0},
    {"id": "night", "floor": 0, "envelope": 14.0, "emitter": 100.0,
     "neighbours": ["day"]},
], "attic": True})


# ---------------------------------------------------------------------------
# 1. Scalar/numpy bit-exactness properties the hot paths rely on
# ---------------------------------------------------------------------------

def test_sum_two_elements_matches_scalar_add():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.0, 10.0, 20000)
    b = rng.uniform(0.0, 10.0, 20000)
    for x, y in zip(a, b):
        assert float(np.sum([x, y])) == float(x + y)


def test_request_term_scalar_matches_numpy():
    # nominal_zone * (actual > threshold) == select, and the two-element sum
    # matches the scalar t0 + t1 (nominal_zone_flow is validated positive).
    rng = np.random.default_rng(1)
    nz = rng.uniform(0.01, 1.0, 2)
    thr = rng.uniform(0.1, 0.9, 2)
    for _ in range(2000):
        actual = rng.uniform(0.0, 1.2, 2)
        ref = float(np.sum(nz * (np.asarray(actual, float) > thr)))
        t0 = float(nz[0]) if float(actual[0]) > float(thr[0]) else 0.0
        t1 = float(nz[1]) if float(actual[1]) > float(thr[1]) else 0.0
        assert ref == t0 + t1


def test_clip_matches_min_max_including_signed_zero():
    import math
    vals = [0.0, -0.0, 0.5, 1.0, 1.5, -3.0, float("nan")]
    for y in vals:
        ref = np.clip(np.asarray([y], float), 0.0, 1.0)[0]
        got = min(max(y, 0.0), 1.0)
        assert (np.signbit(ref) == np.signbit(got)) or math.isnan(ref)
        assert ref == got or (math.isnan(ref) and math.isnan(got))


def test_maximum_zero_matches_conditional_including_signed_zero():
    # np.maximum(dT, 0.0) maps -0.0 to +0.0; the scalar hot path uses
    # (0.0 if dT <= 0.0 else dT) to reproduce that exactly.
    vals = [0.0, -0.0, 3.0, -2.0, float("nan")]
    for d in vals:
        ref = np.maximum(np.asarray([d], float), 0.0)[0]
        got = 0.0 if d <= 0.0 else d
        assert np.signbit(ref) == np.signbit(got) or np.isnan(ref)
        assert ref == got or (np.isnan(ref) and np.isnan(got))


def test_scalar_transcendentals_match_numpy_ufuncs():
    import math
    rng = np.random.default_rng(2)
    x = rng.uniform(-50.0, 50.0, 20000)
    assert np.array_equal(np.exp(x), np.array([math.exp(v) for v in x]))
    assert np.array_equal(np.expm1(x), np.array([math.expm1(v) for v in x]))
    R = rng.uniform(0.01, 1000.0, 20000)
    e = rng.uniform(-1.0, 0.0, 20000)
    assert np.array_equal(np.power(R, e),
                          np.array([float(r) ** float(v) for r, v in zip(R, e)]))


def test_onoff_latch_scalar_matches_numpy_including_negative_bandwidth():
    rng = np.random.default_rng(3)
    for _ in range(2000):
        previous = rng.random(2) < 0.5
        temp = rng.uniform(15.0, 25.0, 2)
        sp = rng.uniform(18.0, 22.0, 2)
        bw = rng.uniform(-2.0, 4.0, 2)  # incl. degenerate/negative bandwidth
        ref = mc._onoff_latch(previous, temp, sp, bw)
        out = [bool(previous[0]), bool(previous[1])]
        for z in range(2):
            lo = float(sp[z]) - 0.5 * float(bw[z])
            hi = float(sp[z]) + 0.5 * float(bw[z])
            if float(temp[z]) < lo:
                out[z] = True
            if float(temp[z]) > hi:
                out[z] = False
        assert np.array_equal(ref, np.array(out, bool))


# ---------------------------------------------------------------------------
# 2. Old-vs-new full result dict equivalence (when the baseline copy exists)
# ---------------------------------------------------------------------------

def _load_before():
    if not os.path.exists(_BEFORE):
        return None
    spec = _ilu.spec_from_file_location("mpc_core_before_valve_opt", _BEFORE)
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _plant(mcx, cfg_over=None):
    plant = dict(mcx.DEFAULT_PLANT, stooklijn=[0.0, 1.0, 0.0],
                 q_max=1.0e6, q_loss=0.0, standby=0.0)
    vd = {
        "bandwidth": [2.0, 2.0], "rise_time": [240.0, 240.0],
        "filter_order": [2, 2], "filter_normalized": [True, True],
        "R": [50.0, 50.0], "leakage": [1.0e-4, 1.0e-4],
        "delta0": [0.01, 0.01], "pump_threshold": [0.9, 0.9],
        "nominal_zone_flow": [0.1722222222, 0.1722222222],
        "pump_nominal_flow": 0.3444444444, "pump_rise_time": 10.0,
        "pump_filter_order": 2, "pump_filter_normalized": True,
        "state0": np.zeros((2, 2)), "latch0": np.zeros(2, bool),
        "pump_state0": np.zeros(2),
    }
    if cfg_over:
        vd.update(cfg_over)
    plant["valve_dynamics"] = vd
    return plant


def _scenario(seed, N=64, cfg_over=None, sp_mode="vary"):
    rng = np.random.default_rng(seed)
    inp = {"T_o": 5.0 + 8.0 * np.sin(np.arange(N) / 24.0 * 2 * np.pi + seed),
           "T_att": 8.0 + 2.0 * np.cos(np.arange(N) / 24.0 * 2 * np.pi),
           "S": rng.uniform(0, 500, N), "I": rng.uniform(100, 400, N),
           "Qv": np.full(N, 60.0)}
    if sp_mode == "cold":
        sp = np.tile([24.0, 24.0], (N, 1))
    elif sp_mode == "hot":
        sp = np.tile([16.0, 16.0], (N, 1))
    else:
        sp = np.tile([21.0, 19.0], (N, 1)) + rng.normal(0, 0.3, (N, 2))
    sup = np.full(N, 45.0) + rng.normal(0, 2, N)
    x0 = np.linspace(19.0, 23.0, mc.NX) + rng.normal(0, 0.5, mc.NX)
    d0 = rng.uniform(0, 200, mc.NZ)
    return inp, sp, sup, x0, d0


def _compare(tag, r_old, r_new):
    assert set(r_old) == set(r_new), f"{tag}: key sets differ"
    for key in r_old:
        a, b = r_old[key], r_new[key]
        if isinstance(a, dict):
            for kk in a:
                np.testing.assert_array_equal(
                    np.asarray(a[kk]), np.asarray(b[kk]),
                    err_msg=f"{tag}: {key}.{kk} differs")
        else:
            np.testing.assert_array_equal(
                np.asarray(a), np.asarray(b), err_msg=f"{tag}: {key} differs")


@pytest.mark.skipif(not os.path.exists(_BEFORE),
                    reason="pre-optimization baseline copy not present")
@pytest.mark.parametrize("seed,cfg_over,sp_mode", [
    (1, None, "vary"),
    (2, None, "vary"),
    (4, None, "cold"),
    (5, None, "hot"),
    (6, {"R": [20.0, 80.0], "delta0": [0.02, 0.005], "leakage": [1e-3, 1e-5],
         "bandwidth": [1.0, 3.0], "rise_time": [120.0, 480.0],
         "pump_threshold": [0.5, 0.95], "nominal_zone_flow": [0.1, 0.25],
         "pump_nominal_flow": 0.35, "pump_rise_time": 30.0}, "vary"),
    (7, {"leakage": [0.0, 0.0]}, "vary"),
    (13, {"state0": np.array([[0.8, 0.9], [0.2, 0.1]]),
          "latch0": np.array([True, False]),
          "pump_state0": np.array([0.7, 0.6])}, "vary"),
    (14, {"rise_time": [30.0, 30.0], "pump_rise_time": 2.0}, "vary"),
    (15, {"rise_time": [3000.0, 3000.0], "pump_rise_time": 500.0}, "vary"),
    (19, {"substep_s": 30.0}, "vary"),
    (20, {"substep_s": 300.0}, "vary"),
])
def test_simulate_full_result_dict_exact_equality(seed, cfg_over, sp_mode):
    before = _load_before()
    if before is None:
        pytest.skip("baseline copy not present")
    for m in (before, mc):
        m.configure({"zones": [
            {"id": "day", "floor": 0, "envelope": 14.0, "emitter": 100.0},
            {"id": "night", "floor": 0, "envelope": 14.0, "emitter": 100.0,
             "neighbours": ["day"]},
        ], "attic": True})
    P = before.default_params()
    SYS = before.build_system(P)
    inp, sp, sup, x0, d0 = _scenario(seed, cfg_over=cfg_over, sp_mode=sp_mode)
    r_old = before.simulate(SYS, P, _plant(before, cfg_over), x0, d0, inp, sp, sup)
    r_new = mc.simulate(SYS, P, _plant(mc, cfg_over), x0, d0, inp, sp, sup)
    _compare(f"seed={seed} cfg={cfg_over} sp={sp_mode}", r_old, r_new)
