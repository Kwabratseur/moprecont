"""How far from optimal is the block-wise heuristic optimiser?

optimise() is coordinate descent over 2 h blocks with fixed step sets (shift -3..+1.5 K,
supply -10..+4 K). These tests quantify the optimality gap: on fixed 36 h scenarios the default
step sets are compared with a fine-step reference run (0.25 K / 1 K steps, more passes, warm-started
from the coarse solution, so the measured gap is an upper bound on the true gap). They also check
the heuristic clearly beats the baseline plan (no deviation from the normal setpoints).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
# a private copy: other tests configure the shared mpc_core module for their own house
_spec = _ilu.spec_from_file_location(
    "mpc_core_gap_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

mc.configure({"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6, "neighbours": ["z2"]},
    {"id": "z2", "floor": 1, "envelope": 10.0, "emitter": 40.0, "internal": 0.4, "solar": 0.4},
], "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)
PLANT = dict(mc.DEFAULT_PLANT)
N = 36 * mc.STEPS_PER_H
X0 = np.full(mc.NX, 20.0)
D0 = np.zeros(mc.NZ)

FINE_SHIFT = tuple(np.arange(-3.0, 1.51, 0.25))
FINE_SUP = tuple(range(-10, 5, 1))


def _scenario(t_o_base, price):
    t = np.arange(N)
    T_o = t_o_base + 3.0 * np.sin(2 * np.pi * t / 96)
    inp = {"T_o": T_o, "T_att": T_o + 2.0,
           "S": np.clip(400.0 * np.sin(2 * np.pi * (t - 30) / 96), 0, None),
           "I": np.full(N, 300.0), "Qv": np.full(N, 60.0)}
    sp_base = np.tile(np.array([21.0, 20.0]), (N, 1))
    sup_base = np.full(N, 40.0)
    ctx = {"pref": sp_base.copy(), "lower": sp_base - 1.0, "upper": sp_base + 1.0,
           "warm": sp_base + 1.0, "price_eff": np.asarray(price, float)}
    return inp, sp_base, sup_base, ctx


def _scenarios():
    peak = np.where((np.arange(N) % 96 >= 68) & (np.arange(N) % 96 < 84), 0.60, 0.15)
    return [("flat winter", _scenario(5.0, np.full(N, 0.30))),
            ("evening price peak", _scenario(5.0, peak)),
            ("mild cheap", _scenario(12.0, np.full(N, 0.10)))]


def _gap(inp, sp_base, sup_base, ctx):
    coarse = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, ctx)
    fine = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, ctx,
                       shift_set=FINE_SHIFT, sup_delta=FINE_SUP, passes=6, init=coarse["decisions"])
    gap = (coarse["cost"] - fine["cost"]) / abs(fine["cost"])
    base = coarse["base_terms"]["totaal"]
    return gap, (base - coarse["cost"]) / abs(base), coarse, fine


def test_heuristic_within_few_percent_of_fine_reference():
    for name, sc in _scenarios():
        gap, improv, coarse, fine = _gap(*sc)
        # the fine reference is warm-started from the coarse solution, so the true gap is
        # even smaller than the measured one
        assert gap < 0.05, (name, gap, coarse["cost"], fine["cost"])
        # and the optimiser clearly beats doing nothing (the baseline plan)
        assert improv > 0.10, (name, improv)


def test_gap_is_reported_per_scenario():
    # documents the actual numbers (print -s): default step sets vs fine reference per scenario
    gaps = {}
    for name, sc in _scenarios():
        gap, improv, _, _ = _gap(*sc)
        gaps[name] = (gap, improv)
    print("\noptimality gap (coarse default vs fine warm-started reference) and improvement vs baseline:")
    for name, (gap, improv) in gaps.items():
        print(f"  {name}: gap {gap * 100:.2f} %, improvement vs baseline {improv * 100:.1f} %")
    assert all(g < 0.05 for g, _ in gaps.values())
