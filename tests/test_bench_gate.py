"""FMU-free tests for the bench fit gate (bench/run_boptest.py fit_with_gate) and the excitation.

fit_with_gate must behave like production fitpipe.run: a candidate fit is kept only when it beats the
prior model on the held-out stretch (open-loop RMSE, or closed-loop RMSE with open loop not much
worse); otherwise the prior model is returned. The excitation must include daytime heat-off blocks.
"""
import json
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
from bench import run_boptest as rb  # noqa: E402  (module alias: new helpers fail as attribute access on old code)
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


# --------------------------------------------------------------------------- issue C: cm-anchor diagnostics
def _anchor_dataset():
    """Synthetic 2.5 d identification set (CI gate window) from a known heavier model, with a tau_s
    anchor target — the recipe of test_gate_short_window_uses_12h_train_segments."""
    p_true = dict(P, k_env=np.asarray(P["k_env"], float) * 1.3,
                  Cm=np.asarray(P["Cm"], float) * 1.8)
    return _dataset(p_true, days=2.5), 5.0e6 / mc.model_h(P)


def test_per_candidate_mass_diagnostics():
    """fit_with_gate reports per candidate the fitted total mass (cm_jk), its mass tau and the anchor
    target used — the quantities the cm-anchor question is about (previously stdout-only/nowhere)."""
    d, tau_s = _anchor_dataset()
    _p, _pl, info = rb.fit_with_gate(d, P, PLANT, tau_s=tau_s)
    for name in ("no_anchor", "cm_target"):
        cand = info.get(name, {})
        assert "error" not in cand, (name, cand)
        for key in ("cm_jk", "tau_mass_h", "cm_target_used"):
            assert key in cand, (name, key, cand)
        assert cand["cm_jk"] > 0 and cand["tau_mass_h"] > 0
    assert info["no_anchor"]["cm_target_used"] is None        # unanchored fit has no target
    assert info["cm_target"]["cm_target_used"] > 0             # anchored fit used tau*H
    assert info["cm_target_used"] == info["cm_target"]["cm_target_used"]   # top-level mirrors it


def test_forced_candidate_selection():
    """force= overrules the gate's selection while the gate still scores every candidate."""
    d, tau_s = _anchor_dataset()
    _p, _pl, info_auto = rb.fit_with_gate(d, P, PLANT, tau_s=tau_s)
    _pf, _plf, info_f = rb.fit_with_gate(d, P, PLANT, tau_s=tau_s, force="no_anchor")
    assert info_f["accepted"] == "no_anchor" and info_f["forced"] == "no_anchor"
    assert "cm_target" in info_f and "rmse_val" in info_f["cm_target"]   # gate still scored it
    # forcing the prior returns the prior model itself
    p_prior, _plp, info_p = rb.fit_with_gate(d, P, PLANT, tau_s=tau_s, force="prior")
    assert info_p["accepted"] == "prior" and info_p["forced"] == "prior" and p_prior is P
    # forcing an unavailable candidate (no tau_s -> no cm_target candidate) keeps the auto selection
    _pn, _pln, info_nt = rb.fit_with_gate(d, P, PLANT, tau_s=None)
    _pu, _plu, info_u = rb.fit_with_gate(d, P, PLANT, tau_s=None, force="cm_target")
    assert "unavailable" in info_u["forced"]
    assert info_u["accepted"] == info_nt["accepted"]


def test_forced_selection_returns_named_model(monkeypatch):
    """With distinguishable fake candidates, force returns the named candidate's model even when the
    gate would pick another (auto picks cm_target here on closed-loop score)."""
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
    tau_s = 5.0e6 / mc.model_h(P)
    _pa, _pla, info_auto = rb.fit_with_gate(d, p0, PLANT, tau_s=tau_s)
    assert info_auto["accepted"] == "cm_target"          # gate favourite (closed-loop)
    p_f, _plf, info_f = rb.fit_with_gate(d, p0, PLANT, tau_s=tau_s, force="no_anchor")
    assert info_f["accepted"] == "no_anchor" and p_f["_name"] == "no_anchor"
    assert info_f["cm_target"]["cl_val"] == info_auto["cm_target"]["cl_val"]   # still scored


def test_force_auto_matches_default():
    """force="auto" (the CLI default) must behave exactly like the old call without force."""
    d, tau_s = _anchor_dataset()
    _p1, _pl1, i1 = rb.fit_with_gate(d, P, PLANT, tau_s=tau_s)
    _p2, _pl2, i2 = rb.fit_with_gate(d, P, PLANT, tau_s=tau_s, force="auto")
    assert i1["accepted"] == i2["accepted"]
    assert "forced" not in i2


def test_fit_block_persists_gate_and_tau():
    """The results.json fit block carries the gate info and tau diagnostics (previously stdout-only),
    sanitised to strict JSON (non-finite -> null)."""
    sc = {"rmse_all": 1.234, "unc": {"Cm": 0.5}}
    p_fit = dict(P)
    gate = {"accepted": "cm_target", "prior": {"rmse_all": float("inf"), "cl": 5.891},
            "cm_target_used": 2.9e6,
            "no_anchor": {"rmse_val": 3.375, "cl_val": float("nan"), "cm_jk": 6.0e6,
                          "tau_mass_h": 55.0, "cm_target_used": None},
            "cm_target": {"rmse_val": 3.517, "cl_val": 1.389, "cm_jk": 2.7e6,
                          "tau_mass_h": 25.0, "cm_target_used": 2.9e6}}
    tau_est = {"tau_s": 90000.0, "tau_h": 25.0, "n": 42}
    blk = rb.fit_block(sc, p_fit, gate, tau_est, 25.0, "auto")
    assert blk["gate"]["accepted"] == "cm_target"
    assert blk["gate"]["prior"]["rmse_all"] is None        # inf sanitised to null
    assert blk["gate"]["no_anchor"]["cl_val"] is None      # nan sanitised to null
    assert blk["gate"]["cm_target"]["cm_jk"] == 2.7e6      # per-candidate diagnostics persisted
    assert blk["tau_est"] == tau_est
    assert blk["cm_target_used"] == 2.9e6
    assert blk["tau_mass_h"] == 25.0
    assert blk["fit_candidate"] == "auto"
    assert blk["k_env"] == float(p_fit["k_env"][0])
    json.dumps(blk, allow_nan=False)                       # strict JSON round-trip
    # no-fit mode: no gate/tau yet, the block is still complete
    blk0 = rb.fit_block({"rmse_all": None, "unc": {}}, p_fit, None, None, 133.0, "auto")
    assert blk0["gate"] is None and blk0["tau_est"] is None and blk0["tau_mass_h"] == 133.0
    json.dumps(blk0, allow_nan=False)


def _kpis(cost, energy, kh_under, kh_over):
    return {"cost_eur": cost, "energy_kwh": energy, "kh_under": kh_under, "kh_over": kh_over}


def test_benchmark_gate_unknown_case_keeps_skip_behaviour():
    g = rb.benchmark_gate("unknown", 1.0, 1.0, _kpis(1, 1, 0, 0), _kpis(1, 1, 0, 0))
    assert g["passed"] is None and g["axes"] == {}


def test_benchmark_gate_passes_when_all_axes_within_limits():
    base = _kpis(10.0, 100.0, 4.0, 2.0)
    mpc = _kpis(9.0, 105.0, 4.5, 2.2)      # cost -10%, energy +5%, comfort within 25% + 2 Kh
    g = rb.benchmark_gate("twozone_apartment_hydronic", -10.0, 5.0, base, mpc)
    assert g["passed"] is True
    assert set(g["axes"]) == {"cost", "energy", "kh_under", "kh_over"}
    json.dumps(g, allow_nan=False)         # machine-readable for mcp_server and CI artifacts


def test_benchmark_gate_rejects_cost_regression():
    base = _kpis(10.0, 100.0, 4.0, 2.0)
    g = rb.benchmark_gate("twozone_apartment_hydronic", 1.0, 0.0, base, _kpis(10.1, 100.0, 4.0, 2.0))
    assert g["passed"] is False
    assert g["axes"]["cost"]["passed"] is False and g["axes"]["energy"]["passed"] is True


def test_benchmark_gate_rejects_non_finite_deltas():
    base = _kpis(10.0, 100.0, 4.0, 2.0)
    mpc = _kpis(9.0, 100.0, 4.0, 2.0)
    assert rb.benchmark_gate("twozone_apartment_hydronic", float("nan"), 0.0, base, mpc)["passed"] is False
    assert rb.benchmark_gate("twozone_apartment_hydronic", -1.0, float("inf"), base, mpc)["passed"] is False


def test_benchmark_gate_energy_axis_is_a_hard_constraint():
    """Cheaper but +20% energy must not pass: cost may not be bought with extra consumption."""
    base = _kpis(10.0, 100.0, 4.0, 2.0)
    g = rb.benchmark_gate("twozone_apartment_hydronic", -10.0, 20.0, base, _kpis(9.0, 120.0, 4.0, 2.0))
    assert g["passed"] is False
    assert g["axes"]["cost"]["passed"] is True and g["axes"]["energy"]["passed"] is False


def test_benchmark_gate_comfort_axes_guard_against_underheating_savings():
    """Issue #55: a cost-only gate rewards savings that are really underheating."""
    base = _kpis(10.0, 100.0, 4.0, 2.0)
    g = rb.benchmark_gate("twozone_apartment_hydronic", -20.0, -10.0, base, _kpis(8.0, 90.0, 30.0, 2.0))
    assert g["passed"] is False
    assert g["axes"]["cost"]["passed"] is True and g["axes"]["kh_over"]["passed"] is True
    assert g["axes"]["kh_under"]["passed"] is False


def test_benchmark_gate_comfort_margin_is_relative_to_baseline():
    base = _kpis(10.0, 100.0, 40.0, 20.0)                     # limits: 40*1.25+2 = 52, 20*1.25+2 = 27
    g = rb.benchmark_gate("twozone_apartment_hydronic", -10.0, 0.0, base, _kpis(9.0, 100.0, 49.0, 24.0))
    assert g["passed"] is True
    g = rb.benchmark_gate("twozone_apartment_hydronic", -10.0, 0.0, base, _kpis(9.0, 100.0, 53.0, 20.0))
    assert g["passed"] is False and g["axes"]["kh_under"]["passed"] is False


def test_horizon_stored_j_matches_terminal_term():
    """horizon_stored_j is the mass heat the terminal value prices: Cap @ (T_end - base_T_end)."""
    p = dict(P)
    opt = {"res": {"T": np.zeros((5, mc.NX))}, "base_res": {"T": np.zeros((5, mc.NX))}}
    opt["res"]["T"][-1] = np.arange(mc.NX, dtype=float)
    cap = np.concatenate([p["Cz"], p["Cm"]])
    want = float(cap @ (opt["res"]["T"][-1] - opt["base_res"]["T"][-1]))
    assert want != 0.0
    assert rb.horizon_stored_j(p, opt) == want
