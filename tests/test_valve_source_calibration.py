"""FMU-free tests for the generic valve source-power/emitter calibration (issue #55).

Covers:
- simulate_valve_dynamics honours the optional ``emitter_scale`` /
  ``source_power_scale`` plant keys, stays bit-identical when they are absent
  or exactly 1.0, and fails closed on non-positive/non-finite scales.
- calibrate_valve_source corrects a biased source power map (heat-pump COP)
  using train-split closed-loop measured heat/power only, with physical bounds
  and provenance, and leaves an already-balanced plant untouched.
- The emitter heat axis corrects a systematic heat-balance bias.
- The strict candidate-policy rollout rmse_P decreases after calibration and
  matches the true plant on held-out data.
- Skip paths: non-valve plants, direct-source mode, missing power channel,
  missing valve start states.
- regime_coverage_subset spans supply/flow terciles deterministically and tops
  up on constant regimes.
- fit_with_gate calibrates valve plants (prior mirror + per-candidate) using
  the train split only — no validation rows reach the fit.
"""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

import moprecont.core.mpc_core as mc  # noqa: E402

# Two controlled zones; a fast-coupling building so closed-loop segment
# replays from measured start states are near-exact (the mass node tracks the
# rooms, unlike the heavy-slab default prior).
_HOUSE = {"zones": [
    {"id": "day", "floor": 0, "envelope": 14.0, "emitter": 100.0},
    {"id": "night", "floor": 0, "envelope": 14.0, "emitter": 100.0, "neighbours": ["day"]},
], "attic": True}

mc.configure(_HOUSE)
P = mc.default_params()
P["Cm"] = np.asarray(P["Cm"], float) * 0.02
P["Hm"] = np.asarray(P["Hm"], float) * 20.0


@pytest.fixture(autouse=True)
def _configure_house():
    # Other test modules configure the shared core at import time; restore this
    # module's house for every test.
    mc.configure(_HOUSE)


def _plant(**over):
    plant = dict(mc.DEFAULT_PLANT)
    plant.update({"UA": [100.0, 100.0], "stooklijn": [0.0, 1.0, 0.0],
                  "q_max": 1.0e6, "q_loss": 0.0, "standby": 0.0,
                  "eta": 0.45, "lift": 8.0})
    plant.update(over)
    plant["valve_dynamics"] = {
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
    return plant


def _episode(plant, n_steps, sup_profile, sp_value=21.0, t_out=5.0):
    """Simulate the TRUE plant continuously and record a bench-style dataset.

    Row k describes the transition k -> k+1: ``Tz[k]`` is the measured room
    state at the start of row k, ``Qrad[k]``/``Pelec[k]`` the interval heat and
    electric power, and the valve start states the dynamic state at the start
    of row k.  The final row is state-only (interval channels NaN), mirroring
    the bench recorder.
    """
    n = n_steps + 1
    sup = np.asarray(sup_profile, float).reshape(-1)
    assert len(sup) == n_steps
    sup = np.concatenate([sup, [sup[-1]]])          # state-only row repeats the last value
    inp = {"T_o": np.full(n, t_out), "T_att": np.full(n, t_out + 3.0),
           "S": np.zeros(n), "I": np.full(n, 200.0), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), sp_value)
    res = mc.simulate(mc.build_system(P), P, plant, np.full(mc.NX, 19.0),
                      np.zeros(mc.NZ), inp, sp[:n_steps], sup[:n_steps])
    data = {
        "time": np.arange(n) * 900.0,
        "T_o": inp["T_o"], "T_att": inp["T_att"], "S": inp["S"],
        "I": inp["I"], "Qv": inp["Qv"],
        "Tz": np.asarray(res["T"][:, :mc.NZ], float),
        "Qrad": np.full((n, mc.NC), np.nan),
        "Pelec": np.full(n, np.nan),
        "sp": sp, "sup_sp": sup,
        "valve_filter_start": np.full((n, mc.NC, 2), np.nan),
        "valve_latch_start": np.zeros((n, mc.NC), bool),
        "pump_filter_start": np.full((n, 2), np.nan),
    }
    data["Qrad"][:n_steps] = np.asarray(res["Q"], float)
    data["Pelec"][:n_steps] = np.asarray(res["P"], float)
    data["valve_filter_start"][:n_steps] = np.asarray(res["valve_filter_state"], float)[:n_steps]
    data["valve_latch_start"][:n_steps] = np.asarray(res["valve_latch"], bool)[:n_steps]
    data["pump_filter_start"][:n_steps] = np.asarray(res["pump_filter_state"], float)[:n_steps]
    return data


def _split(data, n_steps, n_train):
    """Disjoint train/validation slices sharing only the boundary state row."""
    train, val = {}, {}
    for k, v in data.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_steps + 1:
            train[k] = v[:n_train]
            val[k] = v[n_train - 1:]
        else:
            train[k] = val[k] = v
    return train, val


def _regime_sup(n_steps):
    """Supply-setpoint profile with distinct low/mid/high regimes."""
    return np.concatenate([np.full(n_steps // 3, 32.0),
                           np.full(n_steps // 3, 40.0),
                           np.full(n_steps - 2 * (n_steps // 3), 48.0)])


def _axis_ratio(plant, data, starts, L=48):
    hp, hm, pp, pm = mc._closed_loop_heat_power_series(P, plant, data, starts, L)
    mq = np.isfinite(hm)
    mp = np.isfinite(pm)
    return (float(hp[mq].sum() / hm[mq].sum()) if mq.any() else float("nan"),
            float(pp[mp].sum() / pm[mp].sum()) if mp.any() else float("nan"))


def _valid_starts(data, L=48, stride=12, cap=6):
    starts = mc.make_segments(len(data["T_o"]) - 1, L, stride,
                              ~np.isnan(data["Tz"][:, :mc.NC]).any(axis=1))
    starts = [s for s in starts if mc._valve_start_state_ok(data, s)]
    return starts[:cap]


# --------------------------------------------------------------------------- simulate scales

def test_valve_scales_bit_identical_when_neutral():
    plant = _plant()
    inp = {"T_o": np.full(4, 5.0), "T_att": np.full(4, 8.0),
           "S": np.zeros(4), "I": np.full(4, 200.0), "Qv": np.full(4, 60.0)}
    sp = np.full((4, mc.NC), 21.0)
    sup = np.full(4, 40.0)
    x0 = np.array([19.0, 19.0, 19.0])
    d0 = np.zeros(mc.NZ)
    base = mc.simulate(mc.build_system(P), P, plant, x0, d0, inp, sp, sup)
    for keys in ({"emitter_scale": 1.0}, {"source_power_scale": 1.0},
                 {"emitter_scale": 1.0, "source_power_scale": 1.0}):
        res = mc.simulate(mc.build_system(P), P, _plant(**keys), x0, d0, inp, sp, sup)
        for key in ("T", "Q", "P", "Tw"):
            np.testing.assert_array_equal(res[key], base[key])   # exact equality


def test_valve_scales_are_honoured_and_fail_closed():
    inp = {"T_o": np.full(4, 5.0), "T_att": np.full(4, 8.0),
           "S": np.zeros(4), "I": np.full(4, 200.0), "Qv": np.full(4, 60.0)}
    sp = np.full((4, mc.NC), 21.0)
    sup = np.full(4, 40.0)
    x0 = np.array([19.0, 19.0, 19.0])
    d0 = np.zeros(mc.NZ)
    base = mc.simulate(mc.build_system(P), P, _plant(), x0, d0, inp, sp, sup)
    # source_power_scale multiplies exactly the heat-pump electric term
    # (q_loss = standby = 0 here, so P is exactly that term).
    doubled = mc.simulate(mc.build_system(P), P, _plant(source_power_scale=2.0),
                          x0, d0, inp, sp, sup)
    np.testing.assert_allclose(doubled["P"], 2.0 * base["P"], rtol=1e-12)
    np.testing.assert_array_equal(doubled["Q"], base["Q"])       # heat untouched
    # emitter_scale raises the delivered heat at the same valve state: with
    # open valves and a single substep the first interval heat grows
    open_plant = _plant()
    open_plant["valve_dynamics"].update({"state0": np.ones((2, 2)),
                                         "latch0": np.ones(2, bool),
                                         "pump_state0": np.ones(2),
                                         "substep_s": 900.0})
    one_inp = {k: v[:1] for k, v in inp.items()}
    base1 = mc.simulate(mc.build_system(P), P, open_plant, x0, d0, one_inp,
                        sp[:1], sup[:1])
    open_hot = _plant(emitter_scale=2.0)
    open_hot["valve_dynamics"].update({"state0": np.ones((2, 2)),
                                       "latch0": np.ones(2, bool),
                                       "pump_state0": np.ones(2),
                                       "substep_s": 900.0})
    hot1 = mc.simulate(mc.build_system(P), P, open_hot, x0, d0, one_inp, sp[:1], sup[:1])
    assert hot1["Q"][0].sum() > base1["Q"][0].sum()
    assert hot1["P"][0] > base1["P"][0]
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="emitter_scale|source_power_scale"):
            mc.simulate(mc.build_system(P), P, _plant(emitter_scale=bad),
                        x0, d0, inp, sp, sup)
        with pytest.raises(ValueError, match="emitter_scale|source_power_scale"):
            mc.simulate(mc.build_system(P), P, _plant(source_power_scale=bad),
                        x0, d0, inp, sp, sup)


# --------------------------------------------------------------------------- calibration

@pytest.fixture(scope="module")
def _calibration_episode():
    n_steps = 4 * 96
    data = _episode(_plant(), n_steps, _regime_sup(n_steps))
    return data, _split(data, n_steps, 3 * 96)


def test_biased_source_power_map_is_corrected_on_train_split(_calibration_episode):
    data, (train, _val) = _calibration_episode
    true_plant = _plant()
    biased = _plant(eta=0.90)                     # COP ~2x -> electric power halved
    starts = _valid_starts(train)
    ratio_before = _axis_ratio(biased, train, starts)
    assert ratio_before[1] < 0.6                  # the bias is visible on the train split

    cal_plant, info = mc.calibrate_valve_source(P, biased, train)

    # the biased power map is corrected, the balanced heat axis is left alone
    assert info["available"] and info["power_fitted"] and not info["heat_fitted"]
    assert 1.8 <= cal_plant["source_power_scale"] <= 2.2
    assert cal_plant.get("emitter_scale", 1.0) == 1.0
    ratio_after = _axis_ratio(cal_plant, train, starts)
    assert abs(np.log(ratio_after[1])) < 0.1      # power energy balance restored
    assert abs(np.log(ratio_after[0])) < abs(np.log(ratio_before[0])) + 1e-9

    # provenance: plant keys, split, channels, bounds, segments
    assert cal_plant["_valve_source_fit"] is True
    assert cal_plant["_valve_source_split"] == "train"
    assert info["split"] == "train" and info["power_channel"] == "Pelec"
    assert info["power_bounds"] == [0.25, 4.0] and info["heat_bounds"] == [0.5, 3.0]
    assert info["n_segments"] == len(info["starts"]) >= 2
    assert info["power_ratio_before"] < 0.6
    assert info["power_ratio_after"] > 0.9


def test_calibration_respects_physical_bounds(_calibration_episode):
    data, (train, _val) = _calibration_episode
    biased = _plant(eta=0.90)
    _cal_plant, info = mc.calibrate_valve_source(P, biased, train,
                                                 power_bounds=(0.5, 1.5))
    assert info["available"] and info["power_fitted"]
    assert 0.5 <= info["source_power_scale"] <= 1.5     # clipped at the bound
    assert info["power_ratio_after"] > info["power_ratio_before"]   # improved but bounded


def test_balanced_plant_stays_untouched(_calibration_episode):
    data, (train, _val) = _calibration_episode
    true_plant = _plant()
    cal_plant, info = mc.calibrate_valve_source(P, true_plant, train)
    assert info["available"] is False
    assert cal_plant is true_plant                # identity preserved, no scales set
    assert "emitter_scale" not in cal_plant and "source_power_scale" not in cal_plant


def test_emitter_heat_axis_corrects_systematic_heat_bias(_calibration_episode):
    data, (train, _val) = _calibration_episode
    biased = _plant(UA=[50.0, 50.0])              # emitters half capacity
    starts = _valid_starts(train)
    ratio_before = _axis_ratio(biased, train, starts)
    cal_plant, info = mc.calibrate_valve_source(P, biased, train)
    assert info["available"] and info["heat_fitted"]
    assert cal_plant["emitter_scale"] > 1.1       # corrects the under-delivery direction
    assert 0.5 <= cal_plant["emitter_scale"] <= 3.0
    ratio_after = _axis_ratio(cal_plant, train, starts)
    assert abs(np.log(ratio_after[0])) < 0.5 * abs(np.log(ratio_before[0]))


def test_calibration_generalizes_to_held_out_split(_calibration_episode):
    data, (train, val) = _calibration_episode
    biased = _plant(eta=0.90)
    cal_plant, _info = mc.calibrate_valve_source(P, biased, train)
    true_plant = _plant()
    val_starts = _valid_starts(val)
    biased_ratio = _axis_ratio(biased, val, val_starts)
    cal_ratio = _axis_ratio(cal_plant, val, val_starts)
    true_ratio = _axis_ratio(true_plant, val, val_starts)
    # on held-out data the calibrated plant matches the true plant, the biased
    # one does not (train-split fit, no validation rows used)
    assert abs(cal_ratio[1] - true_ratio[1]) < 0.15
    assert abs(biased_ratio[1] - true_ratio[1]) > 0.3


# --------------------------------------------------------------------------- rollout rmse_P

def _rollout_fns():
    horizon = 8

    def forecast_fn(k, state, init):
        n = horizon
        return {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0), "S": np.zeros(n),
                "I": np.full(n, 200.0), "Qv": np.full(n, 60.0),
                "sp_base": np.full((n, mc.NC), 21.0), "sup_base": np.full(n, 40.0),
                "price_eff": np.full(n, 0.30)}

    def action_fn(opt, forecast, state):
        n_block = state["n_block"]
        return {"sp": np.full((n_block, mc.NC), 21.0), "sup": np.full(n_block, 40.0)}

    def optimise_fn(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, **kw):
        return {"sp": np.asarray(sp_base).copy(), "sup": np.asarray(sup_base).copy(),
                "decisions": {"sup": np.asarray(sup_base[:1]).copy()}, "res": None}

    return forecast_fn, action_fn, optimise_fn, horizon


def test_rollout_rmse_P_decreases_after_calibration():
    n_steps = 3 * 96
    data = _episode(_plant(), n_steps, np.full(n_steps, 40.0))
    train, val = _split(data, n_steps, 2 * 96)
    biased = _plant(eta=0.90)
    cal_plant, info = mc.calibrate_valve_source(P, biased, train)
    assert info["power_fitted"]
    forecast_fn, action_fn, optimise_fn, horizon = _rollout_fns()

    def run(plant):
        return mc.candidate_policy_rollout(
            P, plant, val, [0, 24, 48], forecast_fn, action_fn,
            block_h=2, action_steps=horizon, horizon_steps=horizon,
            segment_len=48, optimise_fn=optimise_fn, max_workers=1)

    biased_res = run(biased)
    cal_res = run(cal_plant)
    true_res = run(_plant())
    assert biased_res["valid"] and cal_res["valid"] and true_res["valid"]
    # the power-map bias does not touch the thermal axes
    assert biased_res["errors"]["rmse_Tz"] == cal_res["errors"]["rmse_Tz"]
    assert biased_res["errors"]["rmse_Q"] == cal_res["errors"]["rmse_Q"]
    # rollout rmse_P decreases after calibration and matches the true plant
    assert cal_res["errors"]["rmse_P"] < 0.75 * biased_res["errors"]["rmse_P"]
    assert cal_res["errors"]["rmse_P"] <= 1.25 * true_res["errors"]["rmse_P"]


# --------------------------------------------------------------------------- skip paths

def test_calibration_skip_paths(_calibration_episode):
    data, (train, _val) = _calibration_episode
    # non-valve plant: untouched
    plain = dict(mc.DEFAULT_PLANT)
    out, info = mc.calibrate_valve_source(P, plain, train)
    assert out is plain and info["available"] is False
    assert "no valve dynamics" in info["skipped"]
    # direct source mode owns its power map
    src_plant = _plant(source_q=[100.0, 10.0, 50.0])
    out, info = mc.calibrate_valve_source(P, src_plant, train)
    assert out is src_plant and "direct source" in info["skipped"]
    # missing valve start states: no closed-loop replay possible
    no_states = {k: v for k, v in train.items()
                 if k not in ("valve_filter_start", "valve_latch_start", "pump_filter_start")}
    biased = _plant(eta=0.90)
    out, info = mc.calibrate_valve_source(P, biased, no_states)
    assert out is biased and info["available"] is False
    assert "start-state" in info["skipped"]
    # no power channel: the power axis cannot be fitted, the heat axis still can
    no_power = {k: v for k, v in train.items() if k not in ("Pelec", "Psrc")}
    out, info = mc.calibrate_valve_source(P, _plant(eta=0.90), no_power)
    assert info["available"] is False and info["power_channel"] is None
    out, info = mc.calibrate_valve_source(P, _plant(UA=[50.0, 50.0]), no_power)
    assert info["available"] and info["heat_fitted"] and not info["power_fitted"]
    assert info["power_channel"] is None


# --------------------------------------------------------------------------- regime coverage

def test_regime_coverage_subset_spans_terciles_and_tops_up():
    starts = np.arange(0, 240, 12)
    sup = np.concatenate([np.full(120, 30.0), np.full(120, 50.0)])
    flow = np.concatenate([np.full(120, 0.1), np.full(120, 0.9)])
    # deterministic
    a = mc.regime_coverage_subset(starts, sup, flow, L=48, max_segments=6)
    b = mc.regime_coverage_subset(starts, sup, flow, L=48, max_segments=6)
    np.testing.assert_array_equal(a, b)
    assert len(a) == 6
    # the selected segments span both supply regimes (low and high terciles)
    means = np.array([np.mean(sup[s:s + 48]) for s in a])
    assert means.min() < 40.0 and means.max() > 40.0
    # constant regimes: no collapse to a single cell, even deterministic top-up
    const = mc.regime_coverage_subset(starts, np.full(480, 40.0), None, L=48, max_segments=6)
    assert len(const) == 6
    assert list(const) == sorted(const)
    const_again = mc.regime_coverage_subset(starts, np.full(480, 40.0), None, L=48, max_segments=6)
    np.testing.assert_array_equal(const, const_again)
    # fewer candidates than the cap: unchanged
    few = mc.regime_coverage_subset(np.array([0, 12, 24]), sup, flow, L=48, max_segments=6)
    np.testing.assert_array_equal(few, [0, 12, 24])


# --------------------------------------------------------------------------- bench integration

def test_fit_with_gate_calibrates_valve_plants_on_train_split_only(monkeypatch):
    import bench.run_boptest as rb

    n_steps = 3 * 96
    data = _episode(_plant(), n_steps, _regime_sup(n_steps))
    biased_prior = _plant(eta=0.90)
    train_len = len(data["T_o"]) - int(0.75 * 96)   # _identification_segments split

    calls = []
    real = mc.calibrate_valve_source

    def spy(p, plant, d, *args, **kwargs):
        calls.append(len(d["T_o"]))
        return real(p, plant, d, *args, **kwargs)

    monkeypatch.setattr(mc, "calibrate_valve_source", spy)
    _p, plant, info = rb.fit_with_gate(data, P, biased_prior, tau_s=None)

    # the prior mirror and the per-candidate calibration both ran, and every
    # call received the train split only (never the full identification data)
    assert len(calls) >= 2
    assert all(n == train_len for n in calls), calls
    prior_info = info.get("valve_source_prior")
    assert prior_info is not None and prior_info.get("available")
    assert prior_info.get("split") == "train"
    # the corrected power map reaches the deployed plant or a fitted candidate
    candidate_fitted = any(info.get(name, {}).get("valve_source", {}).get("power_fitted")
                           for name in ("no_anchor", "cm_target", "waterfit"))
    assert plant.get("source_power_scale", 1.0) != 1.0 or candidate_fitted
