"""Rational-behavior guardrails for the optimiser.

These are the cheap, FMU-free counterparts of the BOPTEST gate: properties the plan must always have,
so illogical behaviour cannot pass review. If one of these fails, the controller is doing something no
rational controller would do — fix the cause, not the test.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "mpc_core_guard_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

mc.configure({"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
], "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)
PLANT = dict(mc.DEFAULT_PLANT)
N = 36 * mc.STEPS_PER_H
X0 = np.full(mc.NX, 20.0)
D0 = np.zeros(mc.NZ)
W = dict(mc.DEFAULT_WEIGHTS)


def _scenario(t_o_base, price, sp=21.0):
    t = np.arange(N)
    T_o = t_o_base + 3.0 * np.sin(2 * np.pi * t / 96)
    inp = {"T_o": T_o, "T_att": T_o + 2.0,
           "S": np.clip(400.0 * np.sin(2 * np.pi * (t - 30) / 96), 0, None),
           "I": np.full(N, 300.0), "Qv": np.full(N, 60.0)}
    sp_base = np.full((N, mc.NC), sp)
    ctx = {"pref": sp_base.copy(), "lower": sp_base - 1.0, "upper": sp_base + 1.0,
           "warm": sp_base + 1.0, "price_eff": np.asarray(price, float)}
    return inp, sp_base, np.full(N, 40.0), ctx


def _run(inp, sp_base, sup_base, ctx, **kw):
    return mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, ctx, **kw)


def test_plan_never_worse_than_its_own_baseline():
    """The optimiser must never return a plan more expensive than doing nothing (its baseline sim)."""
    scenarios = [_scenario(5.0, np.full(N, 0.30)),
                 _scenario(5.0, np.where((np.arange(N) % 96 >= 68) & (np.arange(N) % 96 < 84), 0.60, 0.15)),
                 _scenario(12.0, np.full(N, 0.10))]
    for inp, sp_base, sup_base, ctx in scenarios:
        opt = _run(inp, sp_base, sup_base, ctx)
        assert opt["cost"] <= opt["base_terms"]["totaal"] + 1e-6, \
            (opt["cost"], opt["base_terms"]["totaal"])


def test_optimise_is_deterministic():
    """Same inputs -> bit-identical decisions (reproducible plans, stable CI gates)."""
    peak = np.where((np.arange(N) % 96 >= 68) & (np.arange(N) % 96 < 84), 0.60, 0.15)
    inp, sp_base, sup_base, ctx = _scenario(5.0, peak)
    a = _run(inp, sp_base, sup_base, ctx)
    b = _run(inp, sp_base, sup_base, ctx)
    for k in ("shift", "sup", "zoff"):
        assert np.allclose(a["decisions"][k], b["decisions"][k])
    assert a["cost"] == b["cost"]


def test_no_heating_when_it_is_warm_outside():
    """Mild weather, setpoint 20: the plan must not burn energy just to preheat."""
    inp, sp_base, sup_base, ctx = _scenario(16.0, np.full(N, 0.30), sp=20.0)
    opt = _run(inp, sp_base, sup_base, ctx)
    base = opt["base_terms"]
    assert opt["res"]["Q"].sum() * mc.DT / 3.6e6 <= base["kwh"] + 1e-9


def test_plan_respects_comfort_band_in_prediction():
    """The predicted zone temperature of the chosen plan stays within the hard band (the soft terms
    may trade a little, the band is the guardrail)."""
    peak = np.where((np.arange(N) % 96 >= 68) & (np.arange(N) % 96 < 84), 0.60, 0.15)
    inp, sp_base, sup_base, ctx = _scenario(3.0, peak)
    opt = _run(inp, sp_base, sup_base, ctx)
    T = opt["res"]["T"][1:, :mc.NC]
    assert float(np.max(T - ctx["upper"][:N])) < 1.5, float(np.max(T - ctx["upper"][:N]))


def test_estimate_tau_refuses_heating_only_data():
    """No cooldown in the history -> no tau anchor (the fit then relies on the prior)."""
    n = 4 * 96
    Tz = np.full((n, 1), 20.5) + 0.1 * np.sin(np.arange(n) / 12.0)   # steady, slightly wobbling
    T_o = np.full(n, 5.0)
    Q = np.full(n, 800.0)                                             # heating all the time
    assert mc.estimate_tau(Tz, T_o, Q) is None
    assert mc.estimate_tau(Tz, T_o, None) is None                     # not falling -> None
