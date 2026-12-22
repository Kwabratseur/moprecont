"""Tests for model-based terminal cost-to-go and storage-aware block simulation."""
import importlib.util as _ilu
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location("mpc_core_tail_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
mc.configure({"zones": [{"id": "z", "floor": 0, "envelope": 14.0, "emitter": 60.0,
                          "internal": 1.0, "solar": 1.0}], "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)


def _case(n=8):
    plant = dict(mc.DEFAULT_PLANT, storage_c=300 * 4186.0, storage_ua=3.0, storage_T0=30.0)
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0), "S": np.zeros(n),
           "I": np.zeros(n), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 35.0)
    ctx = {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
           "warm": sp + 1.5, "price_eff": np.full(n, 0.30)}
    return plant, inp, sp, sup, ctx


def test_tail_cost_to_go_includes_dynamic_water_storage():
    plant, inp, sp, sup, ctx = _case()
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)
    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)
    cold = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], d0, 25.0,
                              inp, sp, sup, ctx)
    warm = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], d0, 45.0,
                              inp, sp, sup, ctx)
    again = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], d0, 45.0,
                               inp, sp, sup, ctx)
    assert np.isfinite(cold) and np.isfinite(warm)
    assert warm < cold
    assert warm == again


def test_block_simulation_preserves_storage_state(monkeypatch):
    plant, inp, sp, sup, ctx = _case(16)  # two 2 h blocks, so a suffix simulation is exercised
    calls = []
    original = mc.simulate
    def recording_simulate(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, tau_d=6 * 3600.0):
        calls.append((len(sup_arg), float(plant_arg.get("storage_T0", np.nan))))
        return original(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, tau_d)
    monkeypatch.setattr(mc, "simulate", recording_simulate)
    weights = dict(mc.DEFAULT_WEIGHTS, w_term=0.0, w_preheat=0.0)
    mc.optimise(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup, ctx,
                passes=1, shift_set=(0.5,), sup_delta=(2.0,), zone_offsets=(0.5,),
                weights=weights)
    suffix_temperatures = [tw for n, tw in calls if n < len(sup)]
    assert suffix_temperatures
    # A suffix must inherit the water state at its block, not restart at 30 C.
    assert any(abs(tw - plant["storage_T0"]) > 1e-6 for tw in suffix_temperatures)


def test_plan_terms_comfort_weight_preserves_control_interval_duration():
    res = {"T": np.array([[20.0], [21.0], [21.0], [21.0], [19.0]]),
           "P": np.zeros(4), "Q": np.zeros((4, 1))}
    ctx = {"lower": np.full((4, 1), 20.0), "upper": np.full((4, 1), 30.0),
           "pref": np.full((4, 1), 21.0), "price_eff": np.full(4, 0.30),
           "comfort_weight": np.array([0.0, 0.0, 0.0, 4.0])}
    weights = dict(mc.DEFAULT_WEIGHTS, w_under=1.0, w_over=0.0,
                   w_track=0.0, w_warm=0.0)
    terms = mc.plan_terms(res, ctx, weights)
    assert terms["kh_onder"] == pytest.approx(1.0)
    assert terms["comfort"] == pytest.approx(1.5)


def test_gas_plan_terms_price_source_heat_when_storage_is_present():
    plant, inp, sp, sup, ctx = _case()
    ctx.update(heat_carrier="gas", price_gas=np.full(len(sup), 0.20),
               gas_eta=1.0, q_loss_w=0.0)
    res = mc.simulate(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup)
    terms = mc.plan_terms(res, ctx, mc.DEFAULT_WEIGHTS)
    expected_kwh = float(np.sum(res["Qsrc"]) * mc.DT / 3.6e6)
    assert expected_kwh > 0.0
    assert abs(terms["kwh"] - expected_kwh) < 1e-12


def test_emitter_lag_decays_heat_and_returns_end_state():
    plant, inp, sp, _sup, _ctx = _case()
    plant.update(emitter_tau=3600.0, emitter_q0=np.array([1000.0]))
    sp_low = np.full_like(sp, 10.0)
    sup_low = np.full(len(sp), 20.0)
    res = mc.simulate(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                      inp, sp_low, sup_low)
    assert 0.0 < res["Q"][0, 0] < 1000.0
    assert np.allclose(res["emitter_q_end"], res["Q"][-1])


def test_explicit_actuator_takes_precedence_over_supply_gate_in_tail(monkeypatch):
    plant, inp, sp, sup, ctx = _case(8)
    plant["source_q"] = None
    n = len(sup)
    tail_n = 2
    ctx.update({
        "actuator": {"base": np.ones(n), "levels": [0.0, 1.0]},
        "actuator_off_supply": 20.0,
        "tail_n": tail_n,
        "tail_sup": np.full(tail_n, 80.0),
        "tail_actuator": np.array([0.0, 1.0]),
    })
    captured = []

    def fake_tail(*args, **kwargs):
        actuator = kwargs.get("actuator_tail")
        captured.append(None if actuator is None else np.asarray(actuator, float).copy())
        return 0.0

    monkeypatch.setattr(mc, "tail_cost_to_go", fake_tail)
    weights = dict(mc.DEFAULT_WEIGHTS, w_term=1.0, w_preheat=0.0)
    mc.optimise(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup, ctx,
                passes=1, shift_set=(0.0,), sup_delta=(0.0,), zone_offsets=(0.0,),
                weights=weights)
    assert captured
    # The explicit deployable pump plan is [off, on], even though the tail
    # supply is 80 C and the supply-only fallback would produce [on, on].
    assert all(np.array_equal(a, np.array([0.0, 1.0])) for a in captured)


def test_closed_loop_heat_score_recovers_the_measured_emitter_model():
    n = 5
    true_plant = dict(mc.DEFAULT_PLANT, UA=[100.0], stooklijn=[0.0, 1.0, 0.0],
                      constant_flow=True, q_max=12000.0)
    wrong_plant = dict(true_plant, UA=[50.0])
    data = {key: [] for key in ("T_o", "T_att", "S", "I", "Qv", "Qrad", "Tz",
                                "sp", "sup_sp", "actuator", "actuator_meas")}
    x = np.full(mc.NX, 20.0)
    for k in range(n):
        supply = 35.0 + 2.0 * k
        inp = {"T_o": np.array([5.0]), "T_att": np.array([8.0]),
               "S": np.array([0.0]), "I": np.array([0.0]), "Qv": np.array([60.0])}
        sp = np.full((1, mc.NC), 21.0)
        res = mc.simulate(SYS, P, true_plant, x, np.zeros(mc.NZ), inp, sp,
                          np.array([supply]), actuator=np.ones(1))
        data["T_o"].append(5.0)
        data["T_att"].append(8.0)
        data["S"].append(0.0)
        data["I"].append(0.0)
        data["Qv"].append(60.0)
        data["Qrad"].append(res["Q"][0])
        data["Tz"].append(x[:mc.NZ])
        data["sp"].append(sp[0])
        data["sup_sp"].append(supply)
        data["actuator"].append(1.0)
        data["actuator_meas"].append(1.0)
        x = res["T"][-1]
    data["Tz"].append(x[:mc.NZ])
    data = {key: np.asarray(value, float) for key, value in data.items()}
    data["actuator_deployable"] = True
    starts = np.array([0])
    assert mc.closed_loop_heat_score(P, true_plant, data, starts, L=n - 1) < 1e-6
    assert mc.closed_loop_heat_score(P, wrong_plant, data, starts, L=n - 1) > 1.0


def test_terminal_guard_disables_tail_for_infeasible_reference(monkeypatch):
    plant, inp, sp, sup, ctx = _case(8)
    ctx.update(terminal_comfort_guard=True, tail_n=2)
    original = mc.simulate

    def hot_reference(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, *args, **kwargs):
        res = original(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, *args, **kwargs)
        res["T"][-1, 0] = 100.0
        return res

    monkeypatch.setattr(mc, "simulate", hot_reference)
    calls = []
    monkeypatch.setattr(mc, "tail_cost_to_go", lambda *a, **k: calls.append(1) or 0.0)
    weights = dict(mc.DEFAULT_WEIGHTS, w_term=1.0, w_preheat=0.0)
    out = mc.optimise(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup, ctx,
                      passes=1, shift_set=(0.0,), sup_delta=(0.0,), zone_offsets=(0.0,),
                      weights=weights)
    assert not calls
    assert out["terminal"] == 0.0
    assert not out["terminal_enabled"]
    assert not out["terminal_base_feasible"]


def test_terminal_guard_rejects_infeasible_candidate(monkeypatch):
    plant, inp, sp, sup, ctx = _case(8)
    ctx.update(terminal_comfort_guard=True, tail_n=2)
    original = mc.simulate

    def hot_candidate(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, *args, **kwargs):
        res = original(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, *args, **kwargs)
        if float(np.asarray(sup_arg, float)[0]) > 36.0:
            res["T"][-1, 0] = 100.0
        return res

    monkeypatch.setattr(mc, "simulate", hot_candidate)
    monkeypatch.setattr(mc, "tail_cost_to_go", lambda *a, **k: 0.0)
    weights = dict(mc.DEFAULT_WEIGHTS, w_term=1.0, w_preheat=0.0)
    out = mc.optimise(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup, ctx,
                      passes=1, shift_set=(0.0,), sup_delta=(2.0,), zone_offsets=(0.0,),
                      sup_limits=(35.0, 37.0), weights=weights)
    assert out["terminal_base_feasible"]
    assert float(out["sup"][0]) == 35.0


def test_tail_guard_rejects_mid_tail_comfort_excursion(monkeypatch):
    plant, inp, sp, sup, ctx = _case(4)
    ctx["terminal_comfort_guard"] = True
    original = mc.simulate

    def mid_tail_hot(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, *args, **kwargs):
        res = original(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, *args, **kwargs)
        res["T"][2, 0] = 100.0       # endpoint can remain feasible; mid-tail cannot
        return res

    monkeypatch.setattr(mc, "simulate", mid_tail_hot)
    res = original(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup)
    value = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], np.zeros(mc.NZ), 30.0,
                               inp, sp, sup, ctx)
    assert np.isinf(value)


def test_guarded_terminal_uses_energy_only_tail(monkeypatch):
    plant, inp, sp, sup, ctx = _case(8)
    ctx.update(terminal_comfort_guard=True, tail_n=2)
    seen = []

    def fake_tail(*args, **kwargs):
        seen.append(kwargs.get("include_comfort"))
        return 0.0

    monkeypatch.setattr(mc, "tail_cost_to_go", fake_tail)
    weights = dict(mc.DEFAULT_WEIGHTS, w_term=1.0, w_preheat=0.0)
    mc.optimise(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup, ctx,
                passes=1, shift_set=(0.0,), sup_delta=(0.0,), zone_offsets=(0.0,),
                weights=weights)
    assert seen
    assert all(value is False for value in seen)


def test_block_simulation_preserves_emitter_state(monkeypatch):
    plant, inp, sp, sup, ctx = _case(16)
    plant.update(emitter_tau=3600.0, emitter_q0=np.array([1000.0]))
    calls = []
    original = mc.simulate

    def recording_simulate(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, tau_d=6 * 3600.0):
        calls.append((len(sup_arg), np.asarray(plant_arg.get("emitter_q0", np.nan)).copy()))
        return original(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg, tau_d)

    monkeypatch.setattr(mc, "simulate", recording_simulate)
    weights = dict(mc.DEFAULT_WEIGHTS, w_term=0.0, w_preheat=0.0)
    mc.optimise(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup, ctx,
                passes=1, shift_set=(0.5,), sup_delta=(2.0,), zone_offsets=(0.5,),
                weights=weights)
    suffix_states = [q for n, q in calls if n < len(sup)]
    assert suffix_states
    assert any(not np.allclose(q, 1000.0) for q in suffix_states)
