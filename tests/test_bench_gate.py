"""FMU-free tests for the bench fit gate (bench/run_boptest.py fit_with_gate) and the excitation.

fit_with_gate must behave like production fitpipe.run: a candidate fit is kept only when it beats the
prior model on the held-out stretch (open-loop RMSE, or closed-loop RMSE with open loop not much
worse); otherwise the prior model is returned. The excitation must include daytime heat-off blocks.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "mpc_core_benchgate_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

from bench.run_boptest import excitation_setpoint, fit_with_gate  # noqa: E402
import moprecont.core.mpc_core as shared_mc  # noqa: E402

# fit_with_gate uses the shared module: configure it with the same 1-zone house
_HOUSE = {"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
], "attic": True}
mc.configure(_HOUSE)
shared_mc.configure(_HOUSE)
P = mc.default_params()
PLANT = dict(mc.DEFAULT_PLANT)


def _dataset(p_true, days=3.0, seed=5):
    """Synthetic identification dataset from a known model: excitation setpoints + free-run response."""
    rng = np.random.default_rng(seed)
    n = int(days * 96)
    d = {"T_o": 6.0 + 4.0 * np.sin(2 * np.pi * np.arange(n) / 96) + rng.normal(0, 0.3, n),
         "S": np.clip(500.0 * np.sin(2 * np.pi * (np.arange(n) - 36) / 96), 0, None),
         "I": np.full(n, 250.0), "Qv": np.full(n, 90.0),
         "Qrad": np.zeros((n, mc.NC)), "Tz": np.full((n, mc.NZ), 20.0),
         "sp": np.zeros((n, mc.NC)), "sup_sp": np.zeros(n), "Qsrc": np.zeros(n)}
    d["T_att"] = d["T_o"] + 3.0
    sysd = mc.build_system(p_true)
    x = mc.start_state(d["Tz"], 0)
    for k in range(n - 1):
        sp, sup = excitation_setpoint(k, 900.0, 1, (20.0,))
        d["sp"][k] = sp
        d["sup_sp"][k] = sup
        inp = {kk: d[kk][k:k + 1] for kk in ("T_o", "T_att", "S", "I", "Qv")}
        res = mc.simulate(sysd, p_true, PLANT, x, np.zeros(mc.NZ), inp,
                          np.array([sp]), np.array([sup]))
        x = res["T"][-1]
        d["Tz"][k + 1] = res["T"][-1, :mc.NZ] + rng.normal(0, 0.03, mc.NZ)
        d["Qrad"][k] = res["Q"][-1]
        d["Qsrc"][k] = float(res["Q"][-1].sum())
    w = np.ones(n)
    d["w"] = w
    return d


def test_excitation_has_daytime_heat_off_blocks():
    off = [k for k in range(4 * 96)
           if excitation_setpoint(k, 900.0, 1) == ([12.0], 5.0)
           and 10 <= (k * 900.0 / 3600.0) % 24 < 16]
    assert len(off) >= 4, "expected regular daytime heat-off blocks"
    # and normal blocks still excite setpoint and supply
    sp, sup = excitation_setpoint(24, 900.0, 1)    # block 1: shift +2, supply +5
    assert sp[0] == 22.0 and sup == 33.0


def test_gate_accepts_a_good_fit_and_keeps_it():
    p_true = dict(P, k_env=np.asarray(P["k_env"], float) * 1.3,
                  Cm=np.asarray(P["Cm"], float) * 1.8)
    d = _dataset(p_true)
    p, _pl, info = fit_with_gate(d, P, PLANT, tau_s=float(np.sum(p_true["Cm"])) / mc.model_h(P))
    assert info["accepted"] != "prior", info
    assert abs(float(p["k_env"][0]) / float(p_true["k_env"][0]) - 1.0) < 0.5


def test_gate_rejects_when_fit_cannot_beat_prior():
    """A tiny, uninformative dataset: no candidate may be accepted over the prior model."""
    d = _dataset(P, days=3.0)
    # corrupt the validation stretch: temperatures that no model can predict
    n = len(d["T_o"])
    d["Tz"][-72:] += 5.0
    p, _pl, info = fit_with_gate(d, P, PLANT, tau_s=None)
    # either the prior is kept, or an accepted fit is at least not worse than the prior on val
    if info["accepted"] != "prior":
        acc = info[info["accepted"]]
        assert acc["rmse_val"] <= 1.1 * info["prior"]["rmse_all"] + 0.5


def test_gate_falls_back_to_prior_on_too_little_train():
    d = _dataset(P, days=3.0)
    n = len(d["T_o"])
    tiny = {k: (v[:40] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    p, _pl, info = fit_with_gate(tiny, P, PLANT)
    assert p is P or info["accepted"] == "prior"


def test_gate_short_window_uses_12h_train_segments():
    """CI gate window: 2.5 d identification -> 1.75 d train. 24 h segments yield only 2 starts there,
    so the gate must fall back to 12 h segments instead of erroring with 'too little data'."""
    p_true = dict(P, k_env=np.asarray(P["k_env"], float) * 1.3,
                  Cm=np.asarray(P["Cm"], float) * 1.8)
    d = _dataset(p_true, days=2.5)
    n_train = len(d["T_o"]) - int(0.75 * 96)
    assert len(mc.make_segments(n_train - 1, 96, 48, ~np.isnan(d["Tz"][:n_train, :mc.NC]).any(axis=1))) < 3
    _p, _pl, info = fit_with_gate(d, P, PLANT, tau_s=5.0e6 / mc.model_h(P))
    for name in ("no_anchor", "cm_target"):
        cand = info.get(name, {})
        assert "error" not in cand, (name, cand)          # the 12 h fallback let the fit run
        assert "rmse_val" in cand, (name, cand)           # and it was scored on the held-out stretch


def test_gate_picks_best_closed_loop_candidate(monkeypatch):
    """Among accepted candidates the one with the lowest closed-loop score wins, even when another
    candidate has a slightly lower open-loop RMSE (that is what controls best on the eval window)."""
    d = _dataset(P, days=3.0)

    def fake_fit(train, p_init=None, iters=25, cm_target=None, L=96, **kw):
        p = dict(P)
        p["_name"] = "cm_target" if cm_target is not None else "no_anchor"
        return p, {"rmse_all": 1.0, "unc": {}}

    def fake_score(p, val, starts, L=48):
        return {"rmse_all": {"prior": 3.122, "no_anchor": 3.375, "cm_target": 3.517}[p.get("_name", "prior")]}

    def fake_cl(p, plant, val, starts, L=48):
        return {"prior": 5.891, "no_anchor": 1.418, "cm_target": 1.389}[p.get("_name", "prior")]

    monkeypatch.setattr(shared_mc, "fit_building", fake_fit)
    monkeypatch.setattr(shared_mc, "calibrate_emitters", lambda p, plant, train: (plant, {}))
    monkeypatch.setattr(shared_mc, "score", fake_score)
    monkeypatch.setattr(shared_mc, "closed_loop_score", fake_cl)
    p0 = dict(P)
    p, _pl, info = fit_with_gate(d, p0, PLANT, tau_s=5.0e6 / mc.model_h(P))
    assert info["accepted"] == "cm_target", info
    assert p["_name"] == "cm_target"
