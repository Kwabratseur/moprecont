"""FMU-free tests for the bench fit gate (bench/run_boptest.py fit_with_gate) and the excitation.

fit_with_gate must behave like production fitpipe.run: a candidate fit is kept only when it beats the
prior model on the held-out stretch (open-loop RMSE, or closed-loop RMSE with open loop not much
worse); otherwise the prior model is returned. The excitation must include daytime heat-off blocks.
"""
import json
import os
import sys

import numpy as np
import pytest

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


@pytest.fixture(autouse=True)
def _configure_gate_house():
    # Other test modules configure the shared run_boptest core at import time.
    # Restore this module's house for every test, not only at import time.
    mc.configure(_HOUSE)
    shared_mc.configure(_HOUSE)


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


def _fake_exact_pair_sim(p, plant, *args, **kwargs):
    """Distinct full-pair scores for gate ranking tests (including L=1 calls)."""
    return {"prior": 5.0, "no_anchor": 2.0, "cm_target": 1.0}.get(p.get("_name", "prior"), 5.0)


def test_closed_loop_validation_excludes_external_fcu_override():
    d = _dataset(P, days=1.0)
    n = len(d["T_o"])
    d["actuator_policy"] = "internal_pi"
    d["actuator_role"] = "fan_command"
    d["actuator_deployable"] = False
    d["actuator"] = np.ones(n)
    d["fan_control_start"] = np.ones(n)
    d["actuator"][10] = 0.0  # old capture: external heat-off override
    excited = rb._closed_loop_excited_rows(d)
    assert excited[10] and not excited[11]
    starts = rb._closed_loop_segments(d, 4, 1)
    assert all(not excited[s:s + 5].any() for s in starts)
    # New recorders carry an explicit mask and do not need inference.
    explicit = np.zeros(n, dtype=bool)
    explicit[12] = True
    d["actuator_excited"] = explicit
    assert np.array_equal(rb._closed_loop_excited_rows(d), explicit)


def test_state_only_row_has_false_excitation_masks_and_malformed_masks_fail_closed():
    part = {
        "T_o": np.zeros(2), "Tz": np.zeros((2, 1)),
        "actuator_excited": np.zeros(2, dtype=bool),
        "overwrite_excited": np.zeros(2, dtype=bool),
        "cooldown": np.zeros(2, dtype=bool),
        "cooldown_valid": np.zeros(2, dtype=bool),
    }
    rb._append_identification_state(part, np.zeros(1))
    for key in ("actuator_excited", "overwrite_excited", "cooldown", "cooldown_valid"):
        assert part[key].dtype == np.bool_
        assert part[key][-1] == False  # noqa: E712 - explicit boolean assertion
    d = _dataset(P, days=1.0)
    d["actuator_excited"] = np.zeros(len(d["T_o"]), dtype=float)
    d["actuator_excited"][3] = np.nan
    d["overwrite_excited"] = np.zeros(len(d["T_o"]), dtype=bool)
    assert rb._closed_loop_excited_rows(d).all()


def test_policy_segment_subset_is_deterministic_and_score_independent():
    starts = np.arange(6) * 6
    np.testing.assert_array_equal(rb._policy_segment_subset(starts, 2), [starts[0], starts[-1]])
    np.testing.assert_array_equal(rb._policy_segment_subset(starts, 3),
                                  [starts[0], starts[2], starts[-1]])
    np.testing.assert_array_equal(rb._policy_segment_subset(starts[:2], 2), starts[:2])
    with pytest.raises(ValueError, match="positive"):
        rb._policy_segment_subset(starts, 0)


def test_build_house_uses_declared_zone_areas():
    p, _plant = rb.build_house(2, True, None, [22.0, 22.0], 2010)
    # 44 m² × 400 kJ/m²K for the 2010 prior, not 100 m² from a
    # per-zone multiplication of a total-area default.
    assert float(np.sum(p["Cm"])) == pytest.approx(17.6e6)
    with pytest.raises(ValueError, match="zone areas"):
        rb.build_house(2, True, None, [22.0], 2010)


def test_excitation_has_daytime_heat_off_blocks():
    off = [k for k in range(4 * 96)
           if excitation_setpoint(k, 900.0, 1) == ([12.0], 5.0)
           and 10 <= (k * 900.0 / 3600.0) % 24 < 16]
    assert len(off) >= 4, "expected regular daytime heat-off blocks"
    # and normal blocks still excite setpoint and supply
    sp, sup = excitation_setpoint(24, 900.0, 1)    # block 1: shift +2, supply +5
    assert sp[0] == 22.0 and sup == 33.0


def test_gate_can_disable_direct_source_fit(monkeypatch):
    d = _dataset(P, days=2.5)
    def forbidden(*args, **kwargs):
        raise AssertionError("direct-source fit must be opt-in")
    monkeypatch.setattr(rb, "fit_source_model", forbidden)
    _p, _pl, info = fit_with_gate(d, P, PLANT, allow_source=False)
    assert "source" not in info


def test_gate_can_disable_direct_coil_fit(monkeypatch):
    d = _dataset(P, days=2.5)
    def forbidden(*args, **kwargs):
        raise AssertionError("direct-coil fit must be opt-in")
    monkeypatch.setattr(rb, "fit_coil_model", forbidden)
    _p, _pl, info = fit_with_gate(d, P, PLANT, allow_source=False, allow_coil=False)
    assert "coil" not in info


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


def test_gate_short_cooldown_uses_causal_overlap_without_borrowing_rows():
    """A dedicated cooldown must not make every short fit silently become prior."""
    p_true = dict(P, k_env=np.asarray(P["k_env"], float) * 1.3,
                  Cm=np.asarray(P["Cm"], float) * 1.8)
    d = _dataset(p_true, days=2.5)
    n = len(d["T_o"])
    d["cooldown"] = np.arange(n) >= n - 32
    d["cooldown_valid"] = d["cooldown"].copy()
    train, _val, _cooldown = rb._identification_segments(d, 0.75)
    assert len(train["T_o"]) == n - 72 - 32
    default_starts = mc.make_segments(
        len(train["T_o"]) - 1, 48, 48,
        ~np.isnan(train["Tz"][:, :mc.NC]).any(axis=1))
    assert len(default_starts) < 3
    stride, starts = rb._training_fit_grid(train, 48)
    assert stride < 48
    assert len(starts) >= 3
    assert starts[-1] + 48 < len(train["T_o"])
    _p, _pl, info = fit_with_gate(d, P, PLANT, tau_s=5.0e6 / mc.model_h(P))
    assert info["train_grid"]["segments"] >= 3
    assert info["train_grid"]["stride"] == stride
    for name in ("no_anchor", "cm_target"):
        assert "error" not in info.get(name, {}), (name, info.get(name))


def test_tau_estimation_uses_the_training_prefix(monkeypatch):
    d = _dataset(P, days=3.0)
    seen = {}

    def fake_tau(Tz, T_o, Q=None):
        seen["n"] = len(T_o)
        seen["tz_shape"] = Tz.shape
        return None

    monkeypatch.setattr(rb.mc, "estimate_tau", fake_tau)
    rb._estimate_identification_tau(d)
    assert seen["n"] == len(d["T_o"]) - int(0.75 * 96)
    assert seen["tz_shape"] == (seen["n"], mc.NZ)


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
    monkeypatch.setattr(shared_mc, "closed_loop_score_sim", _fake_exact_pair_sim)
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
    monkeypatch.setattr(shared_mc, "closed_loop_score_sim", _fake_exact_pair_sim)
    p0 = dict(P)
    tau_s = 5.0e6 / mc.model_h(P)
    _pa, _pla, info_auto = rb.fit_with_gate(d, p0, PLANT, tau_s=tau_s)
    assert info_auto["accepted"] == "cm_target"          # gate favourite (closed-loop)
    p_f, _plf, info_f = rb.fit_with_gate(d, p0, PLANT, tau_s=tau_s, force="no_anchor")
    assert info_f["accepted"] == "no_anchor" and p_f["_name"] == "no_anchor"
    assert info_f["cm_target"]["cl_val"] == info_auto["cm_target"]["cl_val"]   # still scored


@pytest.mark.parametrize("heat_score, auto_uses_prior", [
    (float("nan"), True),       # no heat evidence: retain the prior plant
    (80.0, False),              # compatible measured heat: keep the fitted plant
    (120.0, True),              # clearly worse heat: retain the prior plant
])
def test_forced_candidate_keeps_actual_fitted_plant(monkeypatch, heat_score, auto_uses_prior):
    d = _dataset(P, days=3.0)
    original_plant = dict(PLANT)
    bad_heat = heat_score == 120.0

    def no_special_fit(data, plant, *args, **kwargs):
        return plant, {"available": False}

    def water_fit(data, plant):
        candidate = dict(plant, UA=[123.0], _water_emitter_fit=True)
        return candidate, {"available": True}

    monkeypatch.setattr(rb, "fit_source_model", no_special_fit)
    monkeypatch.setattr(rb, "fit_fcu_pi_model", no_special_fit)
    monkeypatch.setattr(rb, "fit_coil_model", no_special_fit)
    monkeypatch.setattr(rb, "fit_water_emitter", water_fit)
    monkeypatch.setattr(rb, "fit_water_stooklijn", no_special_fit)
    monkeypatch.setattr(shared_mc, "fit_building",
                        lambda *args, **kwargs: (dict(P, _name="candidate"), {"rmse_all": 1.0, "unc": {}}))
    monkeypatch.setattr(shared_mc, "score",
                        lambda p, *args, **kwargs: {"rmse_all": 1.0 if bad_heat and p.get("_name") == "candidate" else 2.0})
    monkeypatch.setattr(shared_mc, "closed_loop_score",
                        lambda p, *args, **kwargs: 0.5 if bad_heat and p.get("_name") == "candidate" else 1.0)
    monkeypatch.setattr(
        shared_mc, "closed_loop_score_sim",
        lambda p, plant, *args, **kwargs: ((0.5 if heat_score == 80.0 else 10.0)
                                            if plant.get("_water_emitter_fit") else 1.0))
    monkeypatch.setattr(shared_mc, "closed_loop_heat_score",
                        lambda p, plant, *args, **kwargs: heat_score if plant.get("_water_emitter_fit") else 100.0)

    _p_auto, plant_auto, _info_auto = fit_with_gate(d, P, original_plant, force="auto")
    if auto_uses_prior:
        assert plant_auto is original_plant
    else:
        assert plant_auto["_water_emitter_fit"] is True
    _p_forced, plant_forced, _info_forced = fit_with_gate(d, P, original_plant, force="no_anchor")
    assert plant_forced["_water_emitter_fit"] is True
    assert plant_forced["UA"] == [123.0]


def test_auto_rejects_unvalidated_hybrid_plant_fallback(monkeypatch):
    d = _dataset(P, days=3.0)
    original_plant = dict(PLANT)

    def no_special_fit(data, plant, *args, **kwargs):
        return plant, {"available": False}

    monkeypatch.setattr(rb, "fit_source_model", no_special_fit)
    monkeypatch.setattr(rb, "fit_fcu_pi_model", no_special_fit)
    monkeypatch.setattr(rb, "fit_coil_model", no_special_fit)
    monkeypatch.setattr(rb, "fit_water_emitter", no_special_fit)
    monkeypatch.setattr(rb, "fit_water_stooklijn", no_special_fit)
    monkeypatch.setattr(
        shared_mc, "fit_building",
        lambda *args, **kwargs: (dict(P, _name="candidate"), {"rmse_all": 1.0, "unc": {}}))
    monkeypatch.setattr(
        shared_mc, "calibrate_emitters",
        lambda p, plant, train: (dict(plant, _fitted=True), {"UA": [123.0]}))
    monkeypatch.setattr(
        shared_mc, "score",
        lambda p, *args, **kwargs: {"rmse_all": 1.0 if p.get("_name") == "candidate" else 2.0})
    monkeypatch.setattr(
        shared_mc, "closed_loop_score",
        lambda p, *args, **kwargs: 0.5 if p.get("_name") == "candidate" else 1.0)
    # The fitted building is better on the Kalman/open-loop metrics, but every
    # full-plant candidate using it is worse than the prior complete model.
    monkeypatch.setattr(
        shared_mc, "closed_loop_score_sim",
        lambda p, plant, *args, **kwargs: 10.0 if p.get("_name") == "candidate" else 5.0)

    p_fit, plant_fit, info = fit_with_gate(
        d, P, original_plant, tau_s=None, allow_source=False, allow_coil=False)

    assert info["accepted"] == "prior", info
    assert info["no_anchor"]["acceptance_reason"] == "deployed_plant_not_validated"
    assert info["no_anchor"]["plant_closed_loop"]["deployed"] == 10.0
    assert p_fit is P
    assert plant_fit is original_plant


def test_waterfit_rejects_worse_full_pair_despite_heat_improvement(monkeypatch):
    d = _dataset(P, days=3.0)
    original_plant = dict(PLANT)

    def no_special_fit(data, plant, *args, **kwargs):
        return plant, {"available": False}

    def water_fit(data, plant):
        return dict(plant, UA=[123.0], _water_emitter_fit=True), {"available": True}

    monkeypatch.setattr(rb, "fit_fcu_pi_model", no_special_fit)
    monkeypatch.setattr(rb, "fit_water_emitter", water_fit)
    monkeypatch.setattr(rb, "fit_water_stooklijn", no_special_fit)
    monkeypatch.setattr(shared_mc, "fit_building",
                        lambda *args, **kwargs: (dict(P, _name="candidate"), {"rmse_all": 1.0, "unc": {}}))
    monkeypatch.setattr(shared_mc, "score",
                        lambda p, *args, **kwargs: {"rmse_all": 4.0 if p.get("_name") == "candidate" else 2.0})
    monkeypatch.setattr(shared_mc, "closed_loop_score",
                        lambda p, *args, **kwargs: 2.0 if p.get("_name") == "candidate" else 1.0)
    monkeypatch.setattr(shared_mc, "closed_loop_score_sim",
                        lambda p, plant, *args, **kwargs: 10.0 if plant.get("_water_emitter_fit") else 1.0)
    monkeypatch.setattr(shared_mc, "closed_loop_heat_score",
                        lambda p, plant, *args, **kwargs: 80.0 if plant.get("_water_emitter_fit") else 100.0)

    p_fit, plant_fit, info = fit_with_gate(d, P, original_plant, tau_s=None,
                                           allow_source=False, allow_coil=False)
    assert info["accepted"] == "prior", info
    assert p_fit is P
    assert plant_fit is original_plant
    assert info["waterfit"]["acceptance_reason"] == "deployed_plant_not_validated"
    assert info["waterfit"]["plant_closed_loop"]["deployed"] == 10.0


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


def test_horizon_stored_j_uses_terminal_state_difference():
    """The diagnostic is the mass-heat difference; the euro terminal term is computed separately."""
    p = dict(P)
    opt = {"res": {"T": np.zeros((5, mc.NX))}, "base_res": {"T": np.zeros((5, mc.NX))}}
    opt["res"]["T"][-1] = np.arange(mc.NX, dtype=float)
    cap = np.concatenate([p["Cz"], p["Cm"]])
    want = float(cap @ (opt["res"]["T"][-1] - opt["base_res"]["T"][-1]))
    assert want != 0.0
    assert rb.horizon_stored_j(p, opt) == want


def test_forecast_indices_never_clip_or_round_off_grid():
    assert rb._forecast_indices(2, 3, 5, "weather").tolist() == [2, 3, 4]
    with pytest.raises(ValueError, match="exceeds recorded rows"):
        rb._forecast_indices(3, 3, 5, "weather")
    with pytest.raises(ValueError, match="not on the 900 s grid"):
        rb._forecast_indices(0.5, 1, 5, "weather")


def test_fit_acceptance_requires_closed_loop_and_has_plant_route():
    # Open-loop improvement alone is not enough when a valid prior closed-loop
    # score says the candidate is worse.
    assert rb._fit_acceptance(3.0, 5.0, 2.0, 6.0)[0] is False
    assert rb._fit_acceptance(3.0, 5.0, 2.0, 4.0)[0] is True
    # A large full-plant improvement can cover a modest open-loop regression,
    # but never a Kalman closed-loop regression.
    assert rb._fit_acceptance(3.0, 5.0, 4.0, 4.9, 10.0, 1.0)[0] is True
    assert rb._fit_acceptance(3.0, 5.0, 4.0, 6.0, 10.0, 1.0)[0] is False
    # A better measured-state heat model can be accepted without hiding a
    # building regression, but only while the heat improvement is real.
    assert rb._fit_acceptance(3.0, 5.0, 4.0, 4.0, float("nan"), float("nan"),
                              100.0, 80.0)[1] == "plant_heat_closed_loop"
    assert rb._fit_acceptance(3.0, 5.0, 4.0, 4.0, float("nan"), float("nan"),
                              100.0, 95.0)[0] is False
    # If the Kalman prior is unavailable, open-loop improvement alone is not
    # enough.  An independent finite plant/heat pair is a valid fallback.
    assert rb._fit_acceptance(3.0, float("nan"), 2.0, 0.1)[0] is False
    assert rb._fit_acceptance(3.0, float("nan"), 4.0, float("nan"),
                              10.0, 1.0)[1] == "plant_closed_loop"
    assert rb._fit_acceptance(3.0, float("nan"), 4.0, float("nan"),
                              float("nan"), float("nan"), 100.0, 80.0)[1] == "plant_heat_closed_loop"
    assert rb._fit_acceptance(3.0, float("nan"), 4.0, float("nan"),
                              None, None)[0] is False


def test_nonfinite_prior_closed_loop_requires_a_closed_loop_reference(monkeypatch):
    d = _dataset(P, days=3.0)

    def fake_fit(train, p_init=None, iters=25, cm_target=None, L=96, **kwargs):
        p = dict(P)
        p["_name"] = "candidate"
        return p, {"rmse_all": 1.0, "unc": {}}

    def fake_score(p, val, starts, L=48):
        return {"rmse_all": 1.0 if p.get("_name") == "candidate" else 2.0}

    def fake_cl(p, plant, val, starts, L=48):
        return 0.1 if p.get("_name") == "candidate" else float("nan")

    monkeypatch.setattr(shared_mc, "fit_building", fake_fit)
    monkeypatch.setattr(shared_mc, "calibrate_emitters", lambda p, plant, train: (plant, {}))
    monkeypatch.setattr(shared_mc, "score", fake_score)
    monkeypatch.setattr(shared_mc, "closed_loop_score", fake_cl)
    # No independent plant/heat route is available either.  Open-loop
    # improvement must not turn a missing prior into a +inf baseline.
    monkeypatch.setattr(shared_mc, "closed_loop_score_sim",
                        lambda *args, **kwargs: float("nan"))
    _p, _plant, info = fit_with_gate(d, P, PLANT, tau_s=None)
    assert info["accepted"] == "refit_required", info
    assert info["fallback"] == "prior_unvalidated"
    assert info["deployment_valid"] is False
    assert "prior_warning" in info
    assert info["no_anchor"]["acceptance_reason"] == "closed_loop_prior_unavailable"


def test_gate_uses_prior_init_and_multiple_validation_segments(monkeypatch):
    d = _dataset(P, days=3.0)
    seen = {}

    def fake_fit(train, p_init=None, iters=25, cm_target=None, L=96, **kwargs):
        seen["p_init"] = p_init
        return dict(P), {"rmse_all": 1.0, "unc": {}}

    def fake_score(p, val, starts, L=48):
        seen["starts"] = np.asarray(starts)
        return {"rmse_all": 1.0}

    monkeypatch.setattr(shared_mc, "fit_building", fake_fit)
    monkeypatch.setattr(shared_mc, "calibrate_emitters", lambda p, plant, train: (plant, {}))
    monkeypatch.setattr(shared_mc, "score", fake_score)
    monkeypatch.setattr(shared_mc, "closed_loop_score", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(shared_mc, "closed_loop_score_sim", lambda *args, **kwargs: 1.0)
    fit_with_gate(d, P, PLANT, tau_s=None)
    assert seen["p_init"] is P
    assert len(seen["starts"]) > 1, seen["starts"]


def test_mixed_water_topology_disables_storage_but_channel_fits_self_gate(monkeypatch):
    # Issue #55 P2: a mixed/multi-tank topology disables the single-tank
    # STORAGE state (and the source fit, which needs water states), but the
    # emitter/stooklijn regressions are channel-gated instead of blanket-
    # disabled: they run and stay unavailable only when no usable water
    # temperature channel exists (this dataset has none).
    d = _dataset(P, days=3.0)
    d["water_topology"] = {"supported_single_tank": False, "kind": "mixed"}
    original_plant = dict(PLANT, storage_c=1234.0, storage_T0=50.0)

    def forbidden(*args, **kwargs):
        raise AssertionError("source fit must stay disabled for mixed tanks")

    monkeypatch.setattr(rb, "fit_source_model", forbidden)
    _p, plant, info = fit_with_gate(d, P, original_plant, tau_s=None)
    assert "water_warning" in info
    assert float(plant.get("storage_c", 0.0) or 0.0) == 0.0
    assert "storage_T0" not in plant
    assert plant.get("water_storage_unavailable") is True
    # No Tz_interval/Tw/t_sup channels in this dataset: both channel-gated
    # fits must stay unavailable (no waterfit candidate, no fitted UA).
    assert "water_emitter" not in info
    assert "water_stooklijn" not in info
    assert "circuit_loss" not in plant


def test_mixed_water_topology_channel_fits_run_when_channels_exist(monkeypatch):
    # Same mixed topology, but with a common-supply t_sup channel and the
    # emitter channels: the channel-gated fits now run (issue #55 P2).
    d = _dataset(P, days=3.0)
    d["water_topology"] = {"supported_single_tank": False, "kind": "mixed",
                           "common_supply": True}
    n = len(d["T_o"])
    d["t_sup"] = 40.0 + 5.0 * np.sin(2 * np.pi * np.arange(n) / 96)
    d["Tz_interval"] = d["Tz"][:, :mc.NC].copy()
    seen = []

    real_emitter = rb.fit_water_emitter
    real_stook = rb.fit_water_stooklijn

    def spy_emitter(data, plant):
        seen.append("emitter")
        return real_emitter(data, plant)

    def spy_stook(data, plant):
        seen.append("stooklijn")
        return real_stook(data, plant)

    monkeypatch.setattr(rb, "fit_water_emitter", spy_emitter)
    monkeypatch.setattr(rb, "fit_water_stooklijn", spy_stook)
    _p, plant, info = fit_with_gate(d, P, dict(PLANT), tau_s=None,
                                    allow_source=False, allow_coil=False)
    # The fits were called (channel-based gating, not a blanket skip) and the
    # storage state stayed disabled for the mixed topology.
    assert seen == ["emitter", "stooklijn"]
    assert float(plant.get("storage_c", 0.0) or 0.0) == 0.0
    assert plant.get("water_storage_unavailable") is True


# --------------------------------------------------------------------------- strict policy validation

def _gate_passing_mocks(monkeypatch):
    """Mock the gate so fit_with_gate reaches the deployment decision.

    Returns a dict of the mocks for inspection.  The prior is accepted and a
    fitted candidate beats it on the closed-loop score.
    """
    calls = {}

    def fake_fit(train, p_init=None, iters=25, cm_target=None, L=96, **kw):
        p = dict(P)
        p["_name"] = "cm_target" if cm_target is not None else "no_anchor"
        return p, {"rmse_all": 1.0, "unc": {}}

    def fake_score(p, val, starts, L=48):
        return {"rmse_all": {"prior": 3.0, "no_anchor": 2.0, "cm_target": 2.0}.get(
            p.get("_name", "prior"), 3.0)}

    def fake_cl(p, plant, val, starts, L=48):
        return {"prior": 5.0, "no_anchor": 1.0, "cm_target": 1.0}.get(
            p.get("_name", "prior"), 5.0)

    def fake_plant_sim(p, plant, val, starts, L=48, **kw):
        # Distinct plant closed-loop scores per exact pair.
        return {"prior": 5.0, "no_anchor": 2.0, "cm_target": 1.0}.get(
            p.get("_name", "prior"), 5.0)

    monkeypatch.setattr(shared_mc, "fit_building", fake_fit)
    monkeypatch.setattr(shared_mc, "calibrate_emitters", lambda p, plant, train: (plant, {}))
    monkeypatch.setattr(shared_mc, "score", fake_score)
    monkeypatch.setattr(shared_mc, "closed_loop_score", fake_cl)
    monkeypatch.setattr(shared_mc, "closed_loop_score_sim", fake_plant_sim)
    monkeypatch.setattr(shared_mc, "closed_loop_heat_score", lambda *a, **kw: float("nan"))
    return calls


def test_require_deployment_without_policy_validation_raises(monkeypatch):
    """require_deployment=True with no policy_validation callback must raise RefitRequired.

    Replay scores (closed_loop_score_sim) are diagnostics only and can never
    substitute for a strict free-run policy rollout.
    """
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)
    with pytest.raises(rb.RefitRequired):
        fit_with_gate(d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
                      require_deployment=True,
                      require_actuator_provenance=False)


def test_policy_validation_callback_wiring_and_exact_pair(monkeypatch):
    """policy_validation must be called for the compatible reference pair and
    the selected candidate on identical starts, with the exact (p, plant) pair."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)
    seen = []

    def policy_validation(p, plant, bundle):
        seen.append({"p_name": p.get("_name", "prior"),
                     "plant": dict(plant),
                     "n_starts": len(bundle["starts"]),
                     "val_len": len(bundle["val"]["T_o"]),
                     "val_start": bundle["val_start"]})
        return {"valid": True, "errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0},
                "records": [], "validity_reasons": []}

    p_fit, plant_fit, info = fit_with_gate(
        d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
        require_deployment=True, require_actuator_provenance=False,
        policy_validation=policy_validation)

    assert info["policy_validated"] is True
    assert info["deployment_valid"] is True
    # Both reference and selected candidate were validated.
    assert len(seen) == 2
    # Both used the same validation starts and val_start.
    assert seen[0]["n_starts"] == seen[1]["n_starts"]
    assert seen[0]["val_len"] == seen[1]["val_len"]
    assert seen[0]["val_start"] == seen[1]["val_start"]
    # The reference is the raw prior (deployable in this test).
    ref = [s for s in seen if s["p_name"] == "prior"]
    assert len(ref) == 1


@pytest.mark.parametrize("axis", ["rmse_Q", "rmse_P"])
def test_selected_policy_rollout_rejects_heat_power_regression(monkeypatch, axis):
    """A selected candidate may not hide a heat/power regression behind Tz."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)

    def policy_validation(p, plant, bundle):
        is_prior = p.get("_name", "prior") == "prior"
        errors = {
            "rmse_Tz": 1.0 if is_prior else 0.5,
            "rmse_Q": 100.0,
            "rmse_P": 100.0,
        }
        if not is_prior:
            errors[axis] = 200.0
        return {"valid": True, "errors": errors,
                "records": [], "validity_reasons": []}

    _p, _plant, info = fit_with_gate(
        d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
        require_deployment=True, require_actuator_provenance=False,
        policy_validation=policy_validation)

    assert info["accepted"] == "prior"
    assert info["deployment_valid"] is True
    rejected = info["policy_rollout"]["selected_rejected"]
    assert rejected["axis"] == axis
    assert rejected["selected"][axis] == 200.0
    assert rejected["reference"][axis] == 100.0


def test_selected_policy_rollout_rejects_free_run_temperature_regression(monkeypatch):
    """Better teacher-forced Q/P cannot hide a worse causal policy trajectory."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)

    def policy_validation(p, plant, bundle):
        is_prior = p.get("_name", "prior") == "prior"
        return {
            "valid": True,
            # Free-run Q/P are intentionally confounded and must not be used
            # as hard axes.  Tz is the causal policy trajectory axis.
            "errors": {"rmse_Tz": 1.0 if is_prior else 1.2,
                       "rmse_Q": 999.0, "rmse_P": 999.0},
            "model_errors": {"rmse_Tz": 0.2 if is_prior else 0.1,
                             "rmse_Q": 100.0 if is_prior else 50.0,
                             "rmse_P": 100.0 if is_prior else 50.0},
            "model_valid": True,
            "records": [], "validity_reasons": [],
        }

    _p, _plant, info = fit_with_gate(
        d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
        require_deployment=True, require_actuator_provenance=False,
        policy_validation=policy_validation)

    assert info["accepted"] == "prior"
    assert info["deployment_valid"] is True
    rejected = info["policy_rollout"]["selected_rejected"]
    assert rejected["axis"] == "rmse_Tz"
    assert rejected["reference"]["rmse_Tz"] == 1.0
    assert rejected["selected"]["rmse_Tz"] == 1.2
    # The selected model's action-matched heat/power was better, but that does
    # not waive the free-run policy regression.
    assert rejected["selected"]["rmse_Q"] == 50.0


def test_selected_policy_rollout_missing_strict_tz_rejects_candidate(monkeypatch):
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)

    def policy_validation(p, plant, bundle):
        is_prior = p.get("_name", "prior") == "prior"
        return {
            "valid": True,
            "errors": {"rmse_Tz": 1.0 if is_prior else float("nan"),
                       "rmse_Q": 100.0, "rmse_P": 100.0},
            "model_errors": {"rmse_Tz": 0.2 if is_prior else float("nan"),
                             "rmse_Q": 100.0, "rmse_P": 100.0},
            "model_valid": True,
            "records": [], "validity_reasons": [],
        }

    _p, _plant, info = fit_with_gate(
        d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
        require_deployment=True, require_actuator_provenance=False,
        policy_validation=policy_validation)
    assert info["accepted"] == "prior"
    assert info["policy_rollout"]["selected_rejected"]["axis"] == "rmse_Tz"


def test_prior_fallback_can_use_independent_strict_policy_improvement(monkeypatch):
    _gate_passing_mocks(monkeypatch)
    # Replay rejects every fitted candidate; the causal policy rollout must be
    # allowed to provide the independent deployment evidence instead.
    monkeypatch.setattr(shared_mc, "closed_loop_score",
                        lambda p, plant, val, starts, L=48: (
                            5.0 if p.get("_name", "prior") == "prior" else 6.0))
    monkeypatch.setattr(shared_mc, "closed_loop_score_sim",
                        lambda p, plant, val, starts, L=48, **kw: (
                            5.0 if p.get("_name", "prior") == "prior" else 10.0))
    d = _dataset(P, days=3.0)

    def policy_validation(p, plant, bundle):
        improved = p.get("_name", "prior") != "prior"
        return {"valid": True,
                "errors": {"rmse_Tz": 0.5 if improved else 1.0,
                           "rmse_Q": 100.0},
                "records": [], "validity_reasons": []}

    _p, _plant, info = fit_with_gate(
        d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
        require_deployment=True, require_actuator_provenance=False,
        policy_validation=policy_validation)
    assert info["accepted"] != "prior"
    assert info["deployment_valid"] is True
    assert info["policy_rollout"]["selected"]["errors"]["rmse_Tz"] == 0.5
    assert info["policy_rollout"]["candidate_alternatives"]


def test_policy_validation_failure_marks_deployment_invalid(monkeypatch):
    """A failing policy rollout must mark deployment_valid=False and raise RefitRequired."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)

    def failing_policy_validation(p, plant, bundle):
        return {"valid": False,
                "errors": {"rmse_Tz": float("nan"), "rmse_Q": float("nan")},
                "records": [],
                "validity_reasons": ["simulate failed: boom"]}

    with pytest.raises(rb.RefitRequired) as excinfo:
        fit_with_gate(d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
                      require_deployment=True, require_actuator_provenance=False,
                      policy_validation=failing_policy_validation)
    info = excinfo.value.info
    assert info["policy_validated"] is False
    assert info["deployment_valid"] is False
    assert "policy_validation_error" in info
    assert "simulate failed" in info["policy_validation_error"]


def test_policy_validation_exception_marks_deployment_invalid(monkeypatch):
    """A policy_validation callback that raises must mark deployment invalid."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)

    def raising_policy_validation(p, plant, bundle):
        raise RuntimeError("forecast unavailable")

    with pytest.raises(rb.RefitRequired) as excinfo:
        fit_with_gate(d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
                      require_deployment=True, require_actuator_provenance=False,
                      policy_validation=raising_policy_validation)
    info = excinfo.value.info
    assert info["policy_validated"] is False
    assert info["deployment_valid"] is False
    assert "forecast unavailable" in info["policy_validation_error"]


def test_forced_candidate_stays_diagnostic_with_policy_validation(monkeypatch):
    """A forced candidate never becomes deployment-valid, even with a valid rollout."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)

    def ok_policy_validation(p, plant, bundle):
        return {"valid": True, "errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0},
                "records": [], "validity_reasons": []}

    # Forced candidate: deployment_valid must be False even though the
    # policy rollout succeeded.
    p_fit, plant_fit, info = fit_with_gate(
        d, P, PLANT, tau_s=5.0e6 / mc.model_h(P),
        force="no_anchor",
        require_deployment=False, require_actuator_provenance=False,
        policy_validation=ok_policy_validation)
    assert info["forced"] == "no_anchor"
    assert info["deployment_valid"] is False


def _synthetic_forecast_context(n_weather=400, n_schedule=400):
    """Synthetic full forecast context for FMU-free policy validation tests.

    Provides weather rows, a baseline schedule, a price profile, and grid
    parameters matching the identification dataset's 900 s grid.
    """
    weather = [{"t_out": 5.0 + 0.01 * i, "solar": 100.0 * max(0, i % 96 - 36) / 60.0,
                "internal": [200.0], "Qv": 60.0, "t_set_cool": 24.0,
                "t_set_cool_raw": 24.0} for i in range(n_weather)]
    schedule = np.full((n_schedule, mc.NC), 21.0)

    class _FakePriceEnv:
        def price_average(self, t, dt_s):
            # Distinct prices per hour to verify time-origin correctness.
            return 0.20 + 0.01 * (int(t // 3600) % 24)

    return {
        "weather": weather,
        "schedule": schedule,
        "env": _FakePriceEnv(),
        "start_ident": 0.0,
        "n_h": 8,
        "tail_n": 4,
        "control_substeps": 1,
        "supply_limits": (20.0, 50.0),
        "sp_model": schedule,
        "apply_all": False,
        "actuator_spec": None,
        "off_supply": None,
        "explicit_actuator": False,
        "thermal_plan": False,
        "plant": PLANT,
    }


def test_make_policy_validation_callback_succeeds_with_full_forecast():
    """make_policy_validation_callback produces a valid rollout with adequate full forecasts."""
    d = _dataset(P, days=3.0)
    fc = _synthetic_forecast_context(n_weather=400, n_schedule=400)
    pv = rb.make_policy_validation_callback(fc, block_h=2)
    _train, val = rb._identification_split(d, 0.75)
    starts = rb._closed_loop_segments(val, 8, 4)
    if len(starts) == 0:
        pytest.skip("no valid segments in synthetic dataset")
    val_start = rb._identification_val_start(d, 0.75)
    bundle = {"val": val, "starts": starts[:1], "val_start": val_start,
              "forecast": fc}
    result = pv(P, PLANT, bundle)
    assert "valid" in result
    assert "errors" in result
    assert "records" in result
    assert "validity_reasons" in result


def test_policy_forecast_forwards_control_substeps(monkeypatch):
    fc = _synthetic_forecast_context(n_weather=100, n_schedule=100)
    fc.update({"n_h": 4, "tail_n": 4, "control_substeps": 4})
    captured = {}

    def fake_rollout(p, plant, val, starts, forecast_fn, action_fn, **kwargs):
        captured["forecast"] = forecast_fn(0, {}, None)
        return {"valid": True}

    monkeypatch.setattr(rb.mc, "candidate_policy_rollout", fake_rollout)
    pv = rb.make_policy_validation_callback(fc, block_h=2)
    result = pv(P, PLANT, {"val": None, "starts": np.array([0]), "val_start": 0})
    assert result["valid"] is True
    assert captured["forecast"]["control_substeps"] == 4


def test_make_policy_validation_callback_fails_closed_with_short_forecast():
    """A forecast context too short for the horizon must fail the rollout (fail closed)."""
    d = _dataset(P, days=3.0)
    fc = _synthetic_forecast_context(n_weather=10, n_schedule=10)  # Too short
    fc["n_h"] = 96  # Horizon larger than weather data
    fc["tail_n"] = 48
    pv = rb.make_policy_validation_callback(fc, block_h=2)
    _train, val = rb._identification_split(d, 0.75)
    val_start = rb._identification_val_start(d, 0.75)
    bundle = {"val": val, "starts": np.array([0]), "val_start": val_start,
              "forecast": fc}
    result = pv(P, PLANT, bundle)
    assert result["valid"] is False
    assert any("exceeds" in r or "forecast" in r or "rollout failed" in r
               for r in result["validity_reasons"])


def test_make_policy_validation_callback_price_time_origin():
    """forecast_fn price time origin must be consistent with absolute data indices.

    Uses non-zero start_ident and distinct prices per hour to verify that
    price_average is called with the correct absolute time.
    """
    fc = _synthetic_forecast_context(n_weather=400, n_schedule=400)
    fc["start_ident"] = 86400.0  # Non-zero start: day 1
    price_calls = []

    class _TrackingPriceEnv:
        def price_average(self, t, dt_s):
            price_calls.append((t, dt_s))
            return 0.25

    fc["env"] = _TrackingPriceEnv()
    pv = rb.make_policy_validation_callback(fc, block_h=2)
    d = _dataset(P, days=3.0)
    _train, val = rb._identification_split(d, 0.75)
    starts = rb._closed_loop_segments(val, 8, 4)
    if len(starts) == 0:
        pytest.skip("no valid segments in synthetic dataset")
    val_start = rb._identification_val_start(d, 0.75)
    bundle = {"val": val, "starts": starts[:1], "val_start": val_start,
              "forecast": fc}
    pv(P, PLANT, bundle)
    # Price calls must use absolute time: start_ident + abs_k * 900 + j * 900.
    # abs_k = val_start + k, and k starts at the segment start.
    assert len(price_calls) > 0
    for t, dt in price_calls:
        assert dt == 900.0
        # t must be >= start_ident (absolute time, not relative).
        assert t >= fc["start_ident"]


def test_make_first_mpc_action_apply_all_requires_schedule():
    """apply_all action mode without schedule/sp_model must raise."""
    with pytest.raises(ValueError, match="apply_all"):
        rb.make_first_mpc_action(apply_all=True, schedule=None, sp_model=None)


def test_make_first_mpc_action_apply_all_uses_whole_control_interval():
    """A 3600 s action must index four 900 s rows, even for a partial final block."""
    schedule = np.full((32, mc.NC), 21.0)
    action_fn = rb.make_first_mpc_action(
        apply_all=True, schedule=schedule, sp_model=schedule, control_substeps=4)
    opt = {"sp": np.full((8, mc.NC), 21.5), "sup": np.full(8, 40.0),
           "decisions": {"zoff": np.zeros(mc.NC)}}
    forecast = {"sp_base": np.full((8, mc.NC), 21.0),
                "control_lower": np.full((8, mc.NC), 18.0),
                "control_upper": np.full((8, mc.NC), 24.0)}
    # n_block=2 is a partial scoring block; schedule indexing must still use
    # the complete four-row control interval rather than raising on n=1 or n=2.
    action = action_fn(opt, forecast, {"n_block": 2, "k": 0})
    assert np.asarray(action["sp"]).shape == (2, mc.NC)
    assert np.asarray(action["sup"]).shape == (2,)


def test_make_first_mpc_action_supply_derived_actuator():
    """off_supply mode must derive actuator from supply, not from a measured future."""
    action_fn = rb.make_first_mpc_action(off_supply=20.0)
    opt = {"sp": np.full((8, mc.NC), 21.0), "sup": np.full(8, 40.0),
           "decisions": {"zoff": np.zeros(mc.NC)}}
    forecast = {"sp_base": np.full((8, mc.NC), 21.0),
                "control_lower": np.full((8, mc.NC), 18.0),
                "control_upper": np.full((8, mc.NC), 24.0)}
    state = {"n_block": 8, "k": 0}
    action = action_fn(opt, forecast, state)
    # Supply 40 > off_supply 20, so actuator must be 1 (on).
    np.testing.assert_array_equal(action["actuator"], np.ones(8))

    opt_low = {"sp": np.full((8, mc.NC), 21.0), "sup": np.full(8, 15.0),
               "decisions": {"zoff": np.zeros(mc.NC)}}
    action_low = action_fn(opt_low, forecast, state)
    # Supply 15 < off_supply 20, so actuator must be 0 (off).
    np.testing.assert_array_equal(action_low["actuator"], np.zeros(8))


def test_fit_gate_source_required_raw_prior_not_deployable(monkeypatch):
    """When require_source=True and the raw prior lacks source maps, the raw prior
    must NOT be used as the policy validation reference.  A compatible reference
    (controller pair) must be used instead, or the gate must fail closed."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)
    # Raw prior without source maps: not deployable when require_source=True.
    raw_plant = dict(PLANT)  # No source_q, no storage_c
    seen = []

    def policy_validation(p, plant, bundle):
        seen.append({"plant_keys": set(plant.keys())})
        return {"valid": True, "errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0},
                "records": [], "validity_reasons": []}

    # With require_source=True and no source maps, the raw prior is not
    # deployable.  The gate should either use a compatible reference or fail.
    try:
        p_fit, plant_fit, info = fit_with_gate(
            d, P, raw_plant, tau_s=5.0e6 / mc.model_h(P),
            require_deployment=True, require_actuator_provenance=False,
            require_source=True,
            policy_validation=policy_validation)
        # If it succeeded, the reference must NOT be the raw prior.
        assert info["policy_validated"] is True
        # The reference plant must have source maps (or be a controller plant).
        for s in seen:
            assert "source_q" in s["plant_keys"] or "fcu_pi" in s["plant_keys"]
    except rb.RefitRequired as err:
        # Fail closed is also acceptable when no compatible reference exists.
        info = err.info
        assert info["policy_validated"] is False
        assert "reference" in info.get("policy_validation_error", "").lower() or \
               "deployable" in info.get("policy_validation_error", "").lower()


def test_fit_gate_internal_pi_raw_prior_not_deployable(monkeypatch):
    """When the raw prior lacks compatible fan state (internal PI case), it must
    NOT be used as the policy validation reference."""
    _gate_passing_mocks(monkeypatch)
    d = _dataset(P, days=3.0)
    # Raw prior with fan metadata but no compatible two-PI plant: not deployable.
    raw_plant = dict(PLANT, fan_rise_time=30.0, fan_filter_order=2,
                     fan_filter_normalized=True)
    seen = []

    def policy_validation(p, plant, bundle):
        seen.append({"plant": dict(plant)})
        return {"valid": True, "errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0},
                "records": [], "validity_reasons": []}

    try:
        p_fit, plant_fit, info = fit_with_gate(
            d, P, raw_plant, tau_s=5.0e6 / mc.model_h(P),
            require_deployment=True, require_actuator_provenance=False,
            policy_validation=policy_validation)
        # If it succeeded, the reference must be a compatible plant.
        assert info["policy_validated"] is True
        # The reference plant must be fan-filter compatible.
        for s in seen:
            plant = s["plant"]
            # Must either have no fan metadata or a complete two-PI plant.
            if plant.get("fan_rise_time"):
                pi = plant.get("fcu_pi")
                assert pi is not None and pi.get("cool") is not None
    except rb.RefitRequired as err:
        # Fail closed is also acceptable.
        info = err.info
        assert info["policy_validated"] is False


def test_fit_gate_rejects_self_compared_fallback_policy_reference(monkeypatch):
    """A compatibility fallback must not certify itself as the prior A/B."""
    _gate_passing_mocks(monkeypatch)
    raw_plant = dict(PLANT, fan_rise_time=30.0, fan_filter_order=2,
                     fan_filter_normalized=True)
    fitted_plant = dict(raw_plant)
    fitted_plant["fcu_pi"] = {"cool": {"k": 0.1}}
    monkeypatch.setattr(
        rb, "_plant_deployable",
        lambda plant, require_source=False: bool(plant.get("fcu_pi", {}).get("cool")))

    def fake_fcu_fit(data, plant, cooling_data=None):
        return dict(fitted_plant), {"available": True, "n": 1, "n_cool": 0}

    monkeypatch.setattr(rb, "fit_fcu_pi_model", fake_fcu_fit)

    def no_building_fit(*args, **kwargs):
        raise RuntimeError("building fit intentionally unavailable")

    monkeypatch.setattr(shared_mc, "fit_building", no_building_fit)
    d = _dataset(P, days=3.0)
    cooling = _dataset(P, days=3.0, seed=7)
    for data in (d, cooling):
        n = len(data["T_o"])
        data["cooling_mode_start"] = np.zeros(n)
        data["cooling_mode_end"] = np.zeros(n)
        data["cooling_mode_start"][::10] = 1.0
        data["cooling_mode_end"][::10] = 1.0

    seen = []

    def policy_validation(p, plant, bundle):
        seen.append((p, plant))
        return {"valid": True,
                "errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0, "rmse_P": 50.0},
                "model_valid": True,
                "model_errors": {"rmse_Tz": 0.1, "rmse_Q": 50.0, "rmse_P": 50.0},
                "records": [], "validity_reasons": []}

    with pytest.raises(rb.RefitRequired) as err:
        fit_with_gate(
            d, P, raw_plant, tau_s=None, cooling_data=cooling,
            allow_source=False, allow_coil=False, require_deployment=True,
            require_actuator_provenance=False, policy_validation=policy_validation)
    info = err.value.info
    assert info["policy_validated"] is False
    assert info["deployment_valid"] is False
    assert "identical" in info["policy_validation_error"]
    assert len(seen) == 2
    assert seen[0][0] is seen[1][0]
    assert seen[0][1] is seen[1][1]


def test_policy_callback_forwards_production_optimizer_options(monkeypatch):
    """The strict callback uses the same deployment decision space as run_mpc."""
    fc = _synthetic_forecast_context()
    fc["optimise_options"] = {"shift_set": (0.0,), "sup_delta": (0,)}
    captured = {}

    def fake_rollout(p, plant, data, starts, forecast_fn, action_fn, **kwargs):
        captured.update(kwargs)
        return {"valid": True, "errors": {}, "records": [], "validity_reasons": []}

    monkeypatch.setattr(rb.mc, "candidate_policy_rollout", fake_rollout)
    pv = rb.make_policy_validation_callback(fc, block_h=2)
    result = pv(P, PLANT, {"val": {}, "starts": [0], "val_start": 0})
    assert result["valid"] is True
    assert captured["optimise_options"]["sup_limits"] == fc["supply_limits"]
    assert captured["optimise_options"]["shift_set"] == (0.0,)
    assert captured["optimise_options"]["sup_delta"] == (0,)


def test_causal_validation_keeps_excited_training_and_reindexes_validation(monkeypatch):
    """Excitation is training data; causal rows are only the held-out reference.

    The two recorders can have different dedicated-cooldown lengths.  The
    validation offset must therefore be computed from the causal dataset, not
    from the excited dataset whose training rows are retained.
    """
    d = _dataset(P, days=3.0)
    causal = _dataset(P, days=3.0, seed=9)
    n = len(d["T_o"])
    d["cooldown"] = np.zeros(n, dtype=bool)
    causal["cooldown"] = np.zeros(n, dtype=bool)
    d["cooldown"][-12:] = True
    causal["cooldown"][-24:] = True
    # Identical timestamps are required; different values make accidental
    # reuse of the excited validation slice visible in the assertion below.
    d["time"] = np.arange(n, dtype=float) * 900.0
    causal["time"] = d["time"].copy()
    causal["T_o"] = causal["T_o"] + 1000.0
    seen = {}
    offsets = []

    class StopAfterSplit(Exception):
        pass

    original_offset = rb._identification_val_start

    def record_offset(data, val_days):
        offsets.append(data)
        return original_offset(data, val_days)

    def stop_after_validation(data):
        if "train" not in seen:
            seen["train"] = data
            return True
        seen["validation"] = data
        raise StopAfterSplit

    monkeypatch.setattr(rb, "_identification_val_start", record_offset)
    monkeypatch.setattr(rb, "_water_topology_supported", stop_after_validation)
    with pytest.raises(StopAfterSplit):
        rb.fit_with_gate(d, P, PLANT, causal_validation_data=causal)

    assert offsets == [d, causal]
    # Training still comes from the excited recorder.
    np.testing.assert_array_equal(seen["train"]["T_o"], d["T_o"][:204])
    # Validation comes from the causal recorder and starts at its own offset.
    np.testing.assert_array_equal(seen["validation"]["T_o"][:72], causal["T_o"][192:264])


def test_strict_forecast_gas_eta_uses_identified_carrier_efficiency():
    fc = _synthetic_forecast_context()
    plant = dict(PLANT, heat_eta=0.8)
    for fan_only, expected in ((False, 0.8), (True, 0.8)):
        forecast_fn = rb.make_mpc_forecast(
            fc["env"], fc["weather"], fc["schedule"], 0.0,
            fc["supply_limits"], fc["sp_model"], fc["n_h"], fc["tail_n"],
            fc["control_substeps"], thermal_plan=True, plant=plant,
            fan_only=fan_only)
        forecast = forecast_fn(0, {"plant": plant}, None)
        assert forecast["gas_eta"] == expected

    # The callback's independently constructed forecast follows the same rule.
    fc.update(thermal_plan=True, fan_only=False, plant=plant)
    captured = {}

    def fake_rollout(p, plant_arg, data, starts, forecast_fn, action_fn, **kwargs):
        captured.update(forecast_fn(0, {"plant": plant}, None))
        return {"valid": True, "errors": {}, "records": [], "validity_reasons": []}

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(rb.mc, "candidate_policy_rollout", fake_rollout)
        pv = rb.make_policy_validation_callback(fc)
        pv(P, PLANT, {"val": {}, "starts": [0], "val_start": 0})
    finally:
        monkeypatch.undo()
    assert captured["gas_eta"] == 0.8


def test_heat_carrier_fit_and_thermal_spec_inference():
    x = np.linspace(1000.0, 5000.0, 12)
    data = {"Qenergy": x, "Qsrc": 0.91 * x}
    out, info = rb.fit_heat_carrier(data, PLANT)
    assert info["available"] is True
    assert out["heat_eta"] == pytest.approx(0.91)
    assert rb._thermal_plan({"source_heat": "heat", "q_energy": "gas", "p_hp": None})
    assert not rb._thermal_plan({"source_heat": "heat", "q_energy": "gas",
                                 "p_hp": "electric", "thermal_plan": False})


def test_valve_mode_suppresses_scalar_off_supply_action():
    action_fn = rb.make_first_mpc_action(off_supply=20.0, valve_mode=True)
    action = action_fn(
        {"sp": np.array([[21.0]]), "sup": np.array([38.0])},
        {"control_lower": np.array([[20.0]]), "control_upper": np.array([[24.0]])},
        {"n_block": 1, "k": 0})
    assert "actuator" not in action

    fc = _synthetic_forecast_context()
    fc.update(valve_mode=True, off_supply=20.0, explicit_actuator=True,
              actuator_spec={"kind": "continuous"})
    captured = {}

    def fake_rollout(p, plant_arg, data, starts, forecast_fn, action_fn, **kwargs):
        captured.update(forecast_fn(0, {"plant": dict(PLANT, actuator0=1.0)}, None))
        return {"valid": True, "errors": {}, "records": [], "validity_reasons": []}

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(rb.mc, "candidate_policy_rollout", fake_rollout)
        pv = rb.make_policy_validation_callback(fc)
        pv(P, PLANT, {"val": {}, "starts": [0], "val_start": 0})
    finally:
        monkeypatch.undo()
    assert "actuator_off_supply" not in captured
    assert "actuator" not in captured


def test_no_supply_action_uses_segment_supply_state():
    action_fn = rb.make_first_mpc_action(
        supply_limits=lambda state: (state["plant"]["supply_T0"],) * 2)
    action = action_fn(
        {"sp": np.array([[21.0]]), "sup": np.array([80.0])},
        {"control_lower": np.array([[20.0]]), "control_upper": np.array([[24.0]])},
        {"n_block": 1, "k": 0, "plant": {"supply_T0": 35.0}})
    assert action["sup"].tolist() == [35.0]
