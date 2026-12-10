"""tau-from-cooldown: estimate_tau, the cm_target anchor in the fit, and the optimiser preheat penalty.

estimate_tau recovers the lumped thermal time constant from free-cooldown steps (the same observable as
open-window detection); the fit anchors the total thermal mass to tau*H (cm_target) instead of relying on
the flat Cm prior alone; and optimise() penalises preheating (positive shift/offset) in light buildings,
where the heat does not store. All model-level tests use a private copy of mpc_core (configure() is global).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "mpc_core_tau_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

mc.configure({"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
], "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)
PLANT = dict(mc.DEFAULT_PLANT)
DT = mc.DT


def _exp_cooldown(tau_s, dt=DT, n=4 * 96, t_out=5.0, dT0=15.0, noise=0.0, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    T = t_out + dT0 * np.exp(-t / tau_s) + rng.normal(0, noise, n)
    return T[:, None], np.full(n, t_out)


def test_estimate_tau_recovers_exponential_cooldown():
    tau_true = 20 * 3600.0
    Tz, T_o = _exp_cooldown(tau_true)
    res = mc.estimate_tau(Tz, T_o, dt=DT)
    assert res is not None and res["n"] > 100
    assert abs(res["tau_s"] / tau_true - 1.0) < 0.05, res
    assert abs(res["tau_h"] - 20.0) < 1.0


def test_estimate_tau_robust_to_sensor_noise():
    tau_true = 30 * 3600.0
    Tz, T_o = _exp_cooldown(tau_true, noise=0.05)
    res = mc.estimate_tau(Tz, T_o, dt=DT)
    assert res is not None and abs(res["tau_s"] / tau_true - 1.0) < 0.15, res


def test_estimate_tau_gating():
    Tz, T_o = _exp_cooldown(60 * 3600.0)      # slow cooldown: deltaT stays > 3 K for days
    n = len(T_o)
    # heat input on: no cooldown steps qualify
    assert mc.estimate_tau(Tz, T_o, Q=np.full(n, 1000.0), dt=DT) is None
    # partially heated: only the free steps count, tau still recovered
    Q = np.full(n, 1000.0)
    Q[n // 2:] = 0.0
    res = mc.estimate_tau(Tz, T_o, Q=Q, dt=DT)
    assert res is not None and abs(res["tau_s"] / (60 * 3600.0) - 1.0) < 0.15, res
    # driving deltaT too small (outdoor almost at indoor temperature)
    assert mc.estimate_tau(Tz, Tz[:, 0] + 1.0, dt=DT) is None
    # temperature not falling (flat)
    assert mc.estimate_tau(np.full((n, 1), 20.0), T_o, dt=DT) is None
    # too few points
    assert mc.estimate_tau(Tz[:8], T_o[:8], dt=DT) is None
    # implausible time constant (10 K drop in one step): rejected by the bounds
    T_bad = np.full((n, 1), 20.0)
    T_bad[5:] = 10.0
    assert mc.estimate_tau(T_bad, T_o, dt=DT) is None


def _cooldown_dataset(p, days=6, t_out=5.0):
    """Open-loop free-cooldown dataset from the model itself: no sun, no internal gains, no emitter heat."""
    n = days * 96
    d = {"T_o": np.full(n, t_out), "T_att": np.full(n, t_out + 3.0),
         "S": np.zeros(n), "I": np.zeros(n), "Qv": np.zeros(n),
         "Qrad": np.zeros((n, mc.NC))}
    d["Tz"] = np.full((n, mc.NZ), 21.0)
    sim = mc.segment_sim(mc.build_system(p), p, d, np.array([0]), n - 1)[0]
    d["Tz"][1:] = sim
    return d


def test_estimate_tau_matches_model_mass_tau():
    """The cooldown of the simulated model must give back (approximately) its own C/H time constant."""
    d = _cooldown_dataset(P)
    res = mc.estimate_tau(d["Tz"], d["T_o"], Q=np.zeros(len(d["T_o"])), dt=DT)
    want = mc.mass_tau_h(P) * 3600.0
    assert res is not None
    assert 0.5 < res["tau_s"] / want < 2.0, (res, want)


def test_mass_tau_h_scales_with_mass():
    p2 = dict(P, Cm=np.asarray(P["Cm"], float) * 3.0)
    assert mc.mass_tau_h(p2) > 2.5 * mc.mass_tau_h(P)


def test_residuals_cm_target_adds_mass_anchor():
    d = _cooldown_dataset(P, days=4)
    n = len(d["T_o"])
    starts = mc.make_segments(n - 1, 96, 48, ~np.isnan(d["Tz"]).any(axis=1))
    theta = mc.pack(P)
    theta0 = mc.pack(mc.default_params())
    sig = mc.prior_sigma()
    r0 = mc.residuals(theta, d, starts, 96, theta0, sig, 1.0)
    cm_t = 2.0 * float(np.sum(P["Cm"]))
    r1 = mc.residuals(theta, d, starts, 96, theta0, sig, 1.0, cm_target=cm_t, w_cm=1.0)
    assert len(r1) == len(r0) + 1
    assert abs(r1[-1] - np.log(0.5) / 0.3) < 1e-9     # log(sum(Cm)/cm_target)/0.3
    # without a target there is no extra term
    r2 = mc.residuals(theta, d, starts, 96, theta0, sig, 1.0, cm_target=None, w_cm=1.0)
    assert len(r2) == len(r0)


def test_fit_cm_target_pulls_mass_towards_truth():
    """On synthetic data from a known (heavier) house, the fit with the true tau*H anchor lands closer
    to the true total mass than a fit with a wrong anchor."""
    p_true = dict(P, Cm=np.asarray(P["Cm"], float) * 2.5)
    d = _cooldown_dataset(p_true, days=5)
    # add heating excitation so the fit has something to explain (free-run only would not identify Cm)
    rng = np.random.default_rng(11)
    n = len(d["T_o"])
    t = np.arange(n)
    d["Qrad"] = np.where((t // 24) % 2 == 0, 600.0, 0.0)[:, None] * np.ones((1, mc.NC))
    d["I"] = 250.0 + 100.0 * np.sin(2 * np.pi * t / 96)
    d["Tz"] = np.full((n, mc.NZ), 21.0)
    sim = mc.segment_sim(mc.build_system(p_true), p_true, d, np.array([0]), n - 1)[0]
    d["Tz"][1:] = sim + rng.normal(0, 0.03, sim.shape)
    cm_true = float(np.sum(p_true["Cm"]))
    p_good, _ = mc.fit_building(d, iters=15, cm_target=cm_true)
    p_bad, _ = mc.fit_building(d, iters=15, cm_target=4.0 * cm_true)
    err_good = abs(float(np.sum(p_good["Cm"])) / cm_true - 1.0)
    err_bad = abs(float(np.sum(p_bad["Cm"])) / cm_true - 1.0)
    assert err_good < err_bad, (err_good, err_bad)
    assert err_good < 0.6, err_good


# ------------------------------------------------------------------ optimiser preheat penalty
N = 36 * mc.STEPS_PER_H
X0 = np.full(mc.NX, 20.0)
D0 = np.zeros(mc.NZ)


def _peak_scenario():
    t = np.arange(N)
    T_o = 5.0 + 3.0 * np.sin(2 * np.pi * t / 96)
    inp = {"T_o": T_o, "T_att": T_o + 2.0, "S": np.clip(300.0 * np.sin(2 * np.pi * (t - 30) / 96), 0, None),
           "I": np.full(N, 300.0), "Qv": np.full(N, 60.0)}
    sp_base = np.full((N, mc.NC), 21.0)
    sup_base = np.full(N, 40.0)
    price = np.where((t % 96 >= 68) & (t % 96 < 84), 0.60, 0.15)   # evening peak 17-21 h
    ctx = {"pref": sp_base.copy(), "lower": sp_base - 1.0, "upper": sp_base + 1.0,
           "warm": sp_base + 1.0, "price_eff": price}
    return inp, sp_base, sup_base, ctx


def test_preheat_penalty_light_vs_heavy():
    inp, sp_base, sup_base, ctx = _peak_scenario()
    heavy = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, dict(ctx, tau_mass_h=100.0))
    light = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, dict(ctx, tau_mass_h=5.0))
    sh_h = float(np.max(heavy["decisions"]["shift"]))
    sh_l = float(np.max(light["decisions"]["shift"]))
    assert sh_l <= sh_h + 1e-9, (sh_l, sh_h)
    # a light building must not preheat at all under the default weight
    assert sh_l <= 0.0, sh_l


def test_preheat_penalty_scales_with_weight_and_lightness():
    inp, sp_base, sup_base, ctx = _peak_scenario()
    w_off = dict(mc.DEFAULT_WEIGHTS, w_preheat=0.0)
    w_on = dict(mc.DEFAULT_WEIGHTS, w_preheat=5.0)
    base = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, dict(ctx, tau_mass_h=5.0), weights=w_off)
    strong = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, dict(ctx, tau_mass_h=5.0), weights=w_on)
    assert float(np.max(strong["decisions"]["shift"])) <= float(np.max(base["decisions"]["shift"])) + 1e-9
    assert float(np.max(strong["decisions"]["shift"])) <= 0.0
    # heavy building: the penalty fades out completely, independent of the weight
    h1 = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, dict(ctx, tau_mass_h=100.0), weights=w_off)
    h2 = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, dict(ctx, tau_mass_h=100.0), weights=w_on)
    assert np.allclose(h1["decisions"]["shift"], h2["decisions"]["shift"])


def test_tau_mass_h_defaults_to_model_value():
    inp, sp_base, sup_base, ctx = _peak_scenario()
    auto = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base, dict(ctx))
    explicit = mc.optimise(SYS, P, PLANT, X0, D0, inp, sp_base, sup_base,
                           dict(ctx, tau_mass_h=mc.mass_tau_h(P)))
    assert np.allclose(auto["decisions"]["shift"], explicit["decisions"]["shift"])
    assert np.allclose(auto["decisions"]["sup"], explicit["decisions"]["sup"])
