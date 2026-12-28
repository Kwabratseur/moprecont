"""Parameter-recovery tests: data simulated from known parameters must be fitted back.

A building physicist asks first whether the fit recovers known parameters from synthetic
data. These tests generate a dataset with a "true" parameter set (perturbed from the priors,
within the fit bounds), run fit_building() from the priors, and assert the recovered
parameters are close to the truth. The second test checks the flip side: without excitation
the same parameters stay prior-dominated (the reason the learning mode excites the house).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
# a private copy: other tests configure the shared mpc_core module for their own house
_spec = _ilu.spec_from_file_location(
    "mpc_core_recovery_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

mc.configure({"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.5, "solar": 0.5, "neighbours": ["z3", "z2"]},
    {"id": "z3", "floor": 0, "envelope": 10.0, "emitter": 40.0, "internal": 0.3, "solar": 0.3},
    {"id": "z2", "floor": 1, "envelope": 8.0, "emitter": 45.0, "internal": 0.2, "solar": 0.2},
], "attic": True, "floor_envelope": 2.9, "calibration": 1.47})

# "true" house: every fitted group perturbed from its prior, all within the fit bounds (prior +/- 3 sigma)
P_TRUE = mc.default_params()
P_TRUE["Cz"] = P_TRUE["Cz"] * np.array([1.5, 0.8, 1.2])
P_TRUE["Cm"] = P_TRUE["Cm"] * np.array([1.4, 0.75])
P_TRUE["Hm"] = P_TRUE["Hm"] * np.array([1.3, 0.7])
P_TRUE["k_env"] = P_TRUE["k_env"] * 1.4
P_TRUE["H_floor"] = P_TRUE["H_floor"] * 0.6
P_TRUE["Hc"] = P_TRUE["Hc"] * 1.6
P_TRUE["H_slab"] = P_TRUE["H_slab"] * 0.7
P_TRUE["K"] = P_TRUE["K"] * np.array([1.8, 1.2])
P_TRUE["Kv"] = P_TRUE["Kv"] * 1.5
P_TRUE["kI"] = P_TRUE["kI"] * 1.2
P_TRUE["b"] = np.array([120.0, -80.0, 60.0])
SYS_TRUE = mc.build_system(P_TRUE)


def _dataset(days=6, seed=7, excited=True, noise=0.03):
    """Synthetic dataset from P_TRUE via open-loop simulation with a measured emitter heat Qrad."""
    rng = np.random.default_rng(seed)
    n = days * 96
    t = np.arange(n)
    if excited:
        T_o = 6.0 + 4.0 * np.sin(2 * np.pi * t / 96) + rng.normal(0, 0.4, n)
        S = np.clip(500.0 * np.sin(2 * np.pi * (t - 36) / 96), 0, None)
        I = 250.0 + 150.0 * np.sin(2 * np.pi * t / (96 * 2) + 1.0) + rng.normal(0, 20, n)
        Qv = 60.0 + 25.0 * np.sin(2 * np.pi * t / 48 + 0.5)
        Qrad = np.zeros((n, mc.NC))
        for z in range(mc.NC):
            Qrad[:, z] = (500 + 350 * np.sign(np.sin(2 * np.pi * t / (36 + 12 * z)))
                          + 120 * np.sin(2 * np.pi * t / 60 + z))
    else:
        # no excitation: constant weather, constant gains, constant heat - nothing to learn from
        T_o = np.full(n, 8.0)
        S = np.zeros(n)
        I = np.full(n, 300.0)
        Qv = np.full(n, 60.0)
        Qrad = np.full((n, mc.NC), 450.0)
    d = {"T_o": T_o, "T_att": T_o.copy(), "S": S, "I": I, "Qv": Qv, "Qrad": Qrad}
    d["Tz"] = np.full((n, mc.NZ), 20.0)
    sim = mc.segment_sim(SYS_TRUE, P_TRUE, d, np.array([0]), n - 1)[0]
    d["Tz"][1:] = sim + rng.normal(0, noise, sim.shape)
    return d


def _rel_err(got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    return np.abs(got - want) / np.maximum(np.abs(want), 1e-9)


def test_fit_recovers_known_parameters():
    d = _dataset()
    p_fit, sc = mc.fit_building(d, iters=25)
    # prediction on data from the same model class is at the level of the segment start-state
    # approximation plus measurement noise (the slow soil/mass couplings are weakly identifiable
    # and trade off against each other, but they barely affect 24 h predictions)
    assert sc["rmse_all"] < 0.25, sc
    # the well-excited groups come back close to the truth (the priors still pull slightly)
    assert _rel_err(p_fit["k_env"], P_TRUE["k_env"]) < 0.10, (p_fit["k_env"], P_TRUE["k_env"])
    assert _rel_err(p_fit["Hc"], P_TRUE["Hc"]) < 0.25, (p_fit["Hc"], P_TRUE["Hc"])
    assert _rel_err(p_fit["kI"], P_TRUE["kI"]) < 0.10, (p_fit["kI"], P_TRUE["kI"])
    assert np.all(_rel_err(p_fit["Cz"], P_TRUE["Cz"]) < 0.15), (p_fit["Cz"], P_TRUE["Cz"])
    assert np.all(np.abs(p_fit["b"] - P_TRUE["b"]) < 60.0), (p_fit["b"], P_TRUE["b"])
    # and the fit reports that it learned them: posterior/prior spread clearly below 1
    unc = sc["unc"]
    assert unc["k_env"] < 0.6, unc
    assert unc["Cz"] < 0.9, unc
    # while honestly reporting the weakly identifiable groups as prior-dominated
    assert unc["H_floor"] > 0.7, unc


def test_fit_without_excitation_stays_prior_dominated():
    d = _dataset(excited=False)
    p_fit, sc = mc.fit_building(d, iters=25)
    unc = sc["unc"]
    # with constant inputs the heat-loss coefficient is confounded with the bias: barely learned. (Not nothing: the
    # rooms together cannot hide more than one room's constant gain, so steady heat does say something about the loss.)
    assert unc["k_env"] > 0.65, unc
    # while the excited run learns it - this contrast is why the learning mode varies setpoints
    _, sc_exc = mc.fit_building(_dataset(excited=True), iters=25)
    assert sc_exc["unc"]["k_env"] < unc["k_env"], (sc_exc["unc"], unc)
