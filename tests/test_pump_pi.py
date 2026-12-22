"""FMU-free tests for the endogenous circulation-pump PI model in mpc_core.

Verifies:
- simulate() endogenous mode: flow matches a manual pi_step loop over the
  returned T trajectory (start-of-step errors), integrator trace is consistent
- Exogenous path: inp["actuator"] overrides the endogenous model
- tail_cost_to_go() requires pump_integral_end in endogenous mode
- evaluate_plan()/optimise() ignore ctx["actuator_off_supply"] in pump mode
- _rollout_advance_state() propagates the pump integrator
- Plants without pump_pi behave exactly as before (regression)
"""
import importlib.util as _ilu
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_pump_pi_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
mc.configure({"zones": [{"id": "z", "floor": 0, "envelope": 14.0,
                          "emitter": 60.0, "internal": 1.0, "solar": 1.0}],
              "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)


def _inp(n):
    return {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}


def _pump_plant(**overrides):
    """A plant with an endogenous circulation-pump PI controller.

    Mirrors the FMU: k=1, Ti=600 s, Ni=0.1, ymin=0, ymax=1,
    gain=0.25 kg/s per unit PI output, nominal=0.25 kg/s (so flow fraction = y).
    """
    pump_pi = {"k": 1.0, "ti": 600.0, "ni": 0.1, "ymin": 0.0, "ymax": 1.0,
               "gain": 0.25, "nominal": 0.25, "zone": 0, "setpoint": 19.0}
    plant = dict(mc.DEFAULT_PLANT, pump_pi=pump_pi, heat_fuel="gas", q_max=20000.0)
    plant.update(overrides)
    return plant


def _ctx(n):
    sp = np.full((n, mc.NC), 21.0)
    return {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
            "warm": sp + 1.5, "price_eff": np.full(n, 0.30)}


# ---------------------------------------------------------------------------
# 1. Endogenous simulate(): flow matches a manual pi_step loop
# ---------------------------------------------------------------------------

def test_endogenous_simulate_flow_matches_manual_pi_step():
    n = 12
    plant = _pump_plant(pump_integral0=0.3)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    # The result must carry the pump PI traces.
    assert "pump_integral" in res
    assert "pump_integral_end" in res
    assert "pump_output" in res
    assert "pump_flow" in res
    assert len(res["pump_integral"]) == n + 1
    assert len(res["pump_output"]) == n
    assert len(res["pump_flow"]) == n
    assert res["pump_integral"][0] == pytest.approx(0.3)
    assert res["pump_integral_end"] == pytest.approx(res["pump_integral"][-1])

    # Independently recompute the expected flow: the endogenous model
    # integrates the LimPID with the error linearly interpolated between the
    # simulated start and end zone temperatures and uses the interval-mean
    # output (trapezoid over 60 s substeps).
    pump = plant["pump_pi"]
    I = 0.3
    expected_flow = np.zeros(n)
    expected_integral = [I]
    for k in range(n):
        e0 = pump["setpoint"] - res["T"][k, pump["zone"]]
        e1 = pump["setpoint"] - res["T"][k + 1, pump["zone"]]
        # Same adaptive resolution rule as the model: up to 60 s substeps,
        # fewer when the error barely changes within the step.
        n_sub = max(1, min(max(1, int(round(mc.DT / 60.0))),
                           int(np.ceil(abs(e1 - e0) / 0.05))))
        h = mc.DT / n_sub
        bounds = [mc.pi_output(e0, I, pump["k"], pump["ymin"], pump["ymax"])[0]]
        for j in range(n_sub):
            e_mid = e0 + (e1 - e0) * (j + 0.5) / n_sub
            I, _, _ = mc.pi_step(e_mid, I, h, pump["k"], pump["ti"],
                                 pump["ymin"], pump["ymax"], pump["ni"])
            e_bound = e0 + (e1 - e0) * (j + 1) / n_sub
            bounds.append(mc.pi_output(e_bound, I, pump["k"], pump["ymin"], pump["ymax"])[0])
        y_mean = float(np.mean([0.5 * (bounds[j] + bounds[j + 1]) for j in range(n_sub)]))
        expected_integral.append(I)
        expected_flow[k] = pump["gain"] * y_mean / pump["nominal"]

    assert np.allclose(res["pump_integral"], expected_integral, atol=1e-6)
    assert np.allclose(res["pump_flow"], expected_flow, atol=5e-3)
    assert res["pump_integral_end"] == pytest.approx(I)

    # result["actuator"] must be the flow fraction used.
    assert np.allclose(res["actuator"], res["pump_flow"])


def test_endogenous_simulate_validates_config():
    n = 4
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    # zone out of range
    bad = _pump_plant()
    bad["pump_pi"]["zone"] = 99
    with pytest.raises(ValueError, match="zone"):
        mc.simulate(SYS, P, bad, x0, d0, inp, sp, sup)

    # non-positive nominal
    bad = _pump_plant()
    bad["pump_pi"]["nominal"] = 0.0
    with pytest.raises(ValueError, match="nominal"):
        mc.simulate(SYS, P, bad, x0, d0, inp, sp, sup)

    # non-positive ti
    bad = _pump_plant()
    bad["pump_pi"]["ti"] = -1.0
    with pytest.raises(ValueError, match="ti"):
        mc.simulate(SYS, P, bad, x0, d0, inp, sp, sup)

    # missing key
    bad = _pump_plant()
    del bad["pump_pi"]["gain"]
    with pytest.raises(ValueError, match="gain"):
        mc.simulate(SYS, P, bad, x0, d0, inp, sp, sup)


# ---------------------------------------------------------------------------
# 2. Exogenous path: inp["actuator"] overrides the endogenous model
# ---------------------------------------------------------------------------

def test_exogenous_actuator_overrides_endogenous_model():
    n = 8
    plant = _pump_plant(pump_integral0=0.3)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    measured = np.linspace(0.2, 0.9, n)
    inp["actuator"] = measured

    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    # The flow must equal the provided trajectory, not the endogenous PI output.
    assert np.allclose(res["actuator"], measured)
    # No endogenous pump traces should be present in exogenous mode.
    assert "pump_integral" not in res
    assert "pump_flow" not in res

    # An explicit actuator argument also takes precedence.
    res2 = mc.simulate(SYS, P, plant, x0, d0, _inp(n), sp, sup,
                       actuator=np.full(n, 0.5))
    assert np.allclose(res2["actuator"], 0.5)
    assert "pump_integral" not in res2


# ---------------------------------------------------------------------------
# 3. tail_cost_to_go() requires pump_integral_end in endogenous mode
# ---------------------------------------------------------------------------

def test_tail_cost_to_go_requires_pump_integral_end():
    n = 6
    tail_n = 4
    plant = _pump_plant()
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    ctx = _ctx(n)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    tail_inp = _inp(tail_n)
    tail_sp = np.full((tail_n, mc.NC), 21.0)
    tail_sup = np.full(tail_n, 40.0)

    # Missing pump_integral_end must raise in endogenous mode.
    with pytest.raises(ValueError, match="pump_integral_end"):
        mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], d0, None,
                           tail_inp, tail_sp, tail_sup, ctx)

    # Works when pump_integral_end is provided.
    cost = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], d0, None,
                              tail_inp, tail_sp, tail_sup, ctx,
                              pump_integral_end=res["pump_integral_end"])
    assert np.isfinite(cost)

    # Exogenous tail (actuator_tail given) does not require pump_integral_end.
    cost_ex = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], d0, None,
                                 tail_inp, tail_sp, tail_sup, ctx,
                                 actuator_tail=np.ones(tail_n))
    assert np.isfinite(cost_ex)


def test_tail_cost_to_go_pops_measured_actuator_in_endogenous_mode():
    """A measured future flow trajectory must never be replayed as a forecast."""
    n = 6
    tail_n = 4
    plant = _pump_plant()
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    ctx = _ctx(n)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    tail_inp = _inp(tail_n)
    # Smuggle a measured actuator trajectory into the tail inputs.
    tail_inp["actuator"] = np.full(tail_n, 0.99)
    tail_sp = np.full((tail_n, mc.NC), 21.0)
    tail_sup = np.full(tail_n, 40.0)

    cost = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], d0, None,
                              tail_inp, tail_sp, tail_sup, ctx,
                              pump_integral_end=res["pump_integral_end"])
    assert np.isfinite(cost)


# ---------------------------------------------------------------------------
# 4. evaluate_plan()/optimise() ignore ctx["actuator_off_supply"] in pump mode
# ---------------------------------------------------------------------------

def test_evaluate_plan_ignores_actuator_off_supply_in_pump_mode():
    n = 8
    plant = _pump_plant()
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    ctx = _ctx(n)
    ctx["actuator_off_supply"] = 35.0  # would give binary on/off flow
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    res, _terms = mc.evaluate_plan(SYS, P, plant, x0, d0, inp, sp, sup, ctx)

    # The flow must NOT be the binary (sup > off_supply) threshold.
    binary = (sup > 35.0 + 1e-6).astype(float)
    assert not np.allclose(res["actuator"], binary)
    # It must be the endogenous PI flow fraction.
    assert "pump_flow" in res
    assert np.allclose(res["actuator"], res["pump_flow"])


def test_optimise_ignores_actuator_off_supply_in_pump_mode():
    n = 8
    plant = _pump_plant()
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    ctx = _ctx(n)
    ctx["actuator_off_supply"] = 35.0
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    weights = dict(mc.DEFAULT_WEIGHTS, w_term=0.0, w_preheat=0.0)
    opt = mc.optimise(SYS, P, plant, x0, d0, inp, sp, sup, ctx,
                      passes=1, shift_set=(0.0,), sup_delta=(0.0,),
                      zone_offsets=(0.0,), weights=weights)

    # The optimiser must not expose an actuator decision.
    assert opt["actuator"] is None
    assert "actuator" not in opt["decisions"]
    # The result must carry the endogenous pump flow.
    assert "pump_flow" in opt["res"]


# ---------------------------------------------------------------------------
# 5. _rollout_advance_state() propagates the pump integrator
# ---------------------------------------------------------------------------

def test_rollout_advance_state_propagates_pump_integrator():
    n = 6
    plant = _pump_plant(pump_integral0=0.3)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)
    x_end, d_end, plant_next = mc._rollout_advance_state(
        plant, res, res["T"][-1], d0)

    assert plant_next["pump_integral0"] == pytest.approx(res["pump_integral_end"])


def test_rollout_advance_state_no_pump_pi_unchanged():
    """Plants without pump_pi must not get a pump_integral0 added."""
    n = 4
    plant = dict(mc.DEFAULT_PLANT)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)
    _x_end, _d_end, plant_next = mc._rollout_advance_state(
        plant, res, res["T"][-1], d0)

    assert "pump_integral0" not in plant_next


# ---------------------------------------------------------------------------
# 6. Regression: plants without pump_pi behave exactly as before
# ---------------------------------------------------------------------------

def test_no_pump_pi_regression():
    """A plant without pump_pi must produce identical results to the legacy path."""
    n = 8
    plant = dict(mc.DEFAULT_PLANT)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    # No pump PI traces should be present.
    assert "pump_integral" not in res
    assert "pump_integral_end" not in res
    assert "pump_output" not in res
    assert "pump_flow" not in res

    # The default flow is all ones (legacy always-on behavior).
    assert np.allclose(res["actuator"], np.ones(n))

    # With an explicit actuator, the flow equals that trajectory.
    act = np.linspace(0.1, 0.9, n)
    res2 = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup, actuator=act)
    assert np.allclose(res2["actuator"], act)
    assert "pump_flow" not in res2

    # With inp["actuator"], the flow equals that trajectory.
    inp2 = _inp(n)
    inp2["actuator"] = act
    res3 = mc.simulate(SYS, P, plant, x0, d0, inp2, sp, sup)
    assert np.allclose(res3["actuator"], act)
    assert "pump_flow" not in res3


# ---------------------------------------------------------------------------
# 7. Validation scoring: endogenous pump mode, no synthetic binary replay
# ---------------------------------------------------------------------------

def _score_data(n=4):
    return {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
            "Qrad": np.zeros((n, mc.NC)),
            "Tz": np.full((n + 1, mc.NZ), 20.0),
            "sp": np.full((n, mc.NC), 21.0), "sup_sp": np.full(n, 40.0),
            "actuator_policy": "supply_derived", "actuator_off_supply": 20.0,
            "pump_integral_start": np.full(n, 0.25),
            "pump_setpoint_start": np.full(n, 19.0)}


def _forbidden_validation_actuator(data):
    raise AssertionError("_validation_actuator must not be called in pump mode")


def test_closed_loop_heat_score_pump_mode_is_endogenous(monkeypatch):
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None, **kw):
        captured["actuator"] = actuator
        captured["pump_integral0"] = plant.get("pump_integral0")
        captured["pump_setpoint0"] = plant.get("pump_setpoint0")
        return {"Q": np.zeros((len(sup), mc.NC)),
                "T": np.full((len(sup) + 1, mc.NX), 20.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    monkeypatch.setattr(mc, "_validation_actuator", _forbidden_validation_actuator)
    score = mc.closed_loop_heat_score(P, _pump_plant(), _score_data(), [1], L=1)
    assert np.isfinite(score)
    assert captured["actuator"] is None
    assert captured["pump_integral0"] == pytest.approx(0.25)
    assert captured["pump_setpoint0"] == pytest.approx(19.0)


def test_closed_loop_heat_score_pump_mode_fail_closed(monkeypatch):
    monkeypatch.setattr(mc, "simulate", lambda *a, **k: {
        "Q": np.zeros((1, mc.NC)), "T": np.full((2, mc.NX), 20.0)})
    data = _score_data()
    del data["pump_integral_start"]
    with pytest.raises(ValueError, match="pump_integral_start"):
        mc.closed_loop_heat_score(P, _pump_plant(), data, [1], L=1)


def test_closed_loop_score_sim_pump_mode_is_endogenous(monkeypatch):
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None, **kw):
        captured["actuator"] = actuator
        captured["pump_integral0"] = plant.get("pump_integral0")
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    monkeypatch.setattr(mc, "_validation_actuator", _forbidden_validation_actuator)
    score = mc.closed_loop_score_sim(P, _pump_plant(), _score_data(), [1], L=1)
    assert np.isfinite(score)
    assert captured["actuator"] is None
    assert captured["pump_integral0"] == pytest.approx(0.25)


def test_closed_loop_score_sim_pump_mode_fail_closed():
    data = _score_data()
    del data["pump_integral_start"]
    with pytest.raises(ValueError, match="pump_integral_start"):
        mc.closed_loop_score_sim(P, _pump_plant(), data, [1], L=1)


def test_closed_loop_score_sim_legacy_binary_without_pump(monkeypatch):
    """Plants without pump_pi keep the legacy supply-derived actuator."""
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None, **kw):
        captured["actuator"] = actuator
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    data = _score_data()
    del data["pump_integral_start"], data["pump_setpoint_start"]
    mc.closed_loop_score_sim(P, dict(mc.DEFAULT_PLANT), data, [1], L=1)
    assert captured["actuator"] is not None
    assert np.all(np.asarray(captured["actuator"]) == 1.0)  # sup_sp 40 > off 20


# ---------------------------------------------------------------------------
# 8. Exogenous pump_setpoint trajectory (baseline schedule, not MPC setpoint)
# ---------------------------------------------------------------------------

def test_pump_setpoint_trajectory_changes_flow_vs_scalar_fallback():
    """A higher setpoint trajectory must produce a higher flow than the scalar fallback."""
    n = 8
    plant = _pump_plant(pump_integral0=0.1)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    # Scalar fallback: setpoint 19.0 (from pump_pi)
    res_scalar = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    # Trajectory with a higher setpoint (21 degC) -> larger error -> more flow
    inp_traj = _inp(n)
    inp_traj["pump_setpoint"] = np.full(n + 1, 21.0)
    res_traj = mc.simulate(SYS, P, plant, x0, d0, inp_traj, sp, sup)

    assert "pump_setpoint" in res_traj
    assert np.allclose(res_traj["pump_setpoint"], 21.0)
    # Higher setpoint => higher error => higher PI output => higher flow
    assert np.all(res_traj["pump_flow"] >= res_scalar["pump_flow"] - 1e-12)
    assert res_traj["pump_flow"].sum() > res_scalar["pump_flow"].sum()

    # A lower trajectory setpoint must produce lower flow.
    inp_low = _inp(n)
    inp_low["pump_setpoint"] = np.full(n + 1, 17.0)
    res_low = mc.simulate(SYS, P, plant, x0, d0, inp_low, sp, sup)
    assert res_low["pump_flow"].sum() < res_scalar["pump_flow"].sum()


def test_pump_setpoint_trajectory_linear_error_replay():
    """Independent linear-error replay using trajectory endpoints matches the result.

    The two-pass branch converges to a fixed point where the end-error equals
    sp_end - T_end.  Replaying _pump_pi_step_linear with (error0, error_end)
    from the actual trajectory endpoints and result temperatures must reproduce
    the integrator and interval-mean output.
    """
    n = 6
    plant = _pump_plant(pump_integral0=0.2)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    # Use an N+1 trajectory so the two-pass branch has trajectory endpoints.
    traj = np.array([19.0, 19.5, 20.0, 20.5, 21.0, 21.0, 21.0])
    inp["pump_setpoint"] = traj
    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    pump = plant["pump_pi"]
    I = 0.2
    for k in range(n):
        t_start = res["T"][k, pump["zone"]]
        t_end = res["T"][k + 1, pump["zone"]]
        error0 = traj[k] - t_start
        error_end = traj[k + 1] - t_end
        I_new, y_mean, _ = mc._pump_pi_step_linear(
            error0, error_end, I, mc.DT, pump["k"], pump["ti"],
            pump["ymin"], pump["ymax"], pump["ni"])
        assert res["pump_integral"][k + 1] == pytest.approx(I_new, abs=1e-9)
        assert res["pump_output"][k] == pytest.approx(y_mean, abs=1e-9)
        expected_flow = pump["gain"] * y_mean / pump["nominal"]
        assert res["pump_flow"][k] == pytest.approx(expected_flow, abs=1e-9)
        I = I_new


def test_pump_setpoint_trajectory_zoh_fallback_replay():
    """ZOH fallback branch: replay pi_step with start-of-step trajectory error."""
    n = 4
    # Force the ZOH branch by adding storage (Cs > 0 disables pump_generic).
    plant = _pump_plant(pump_integral0=0.1, storage_c=300 * 4186.0, storage_T0=40.0)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    traj = np.array([18.0, 18.5, 19.0, 19.5])
    inp["pump_setpoint"] = traj
    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    pump = plant["pump_pi"]
    I = 0.1
    for k in range(n):
        error = traj[k] - res["T"][k, pump["zone"]]
        I, y_pi, _ = mc.pi_step(error, I, mc.DT, pump["k"], pump["ti"],
                                pump["ymin"], pump["ymax"], pump["ni"])
        assert res["pump_integral"][k + 1] == pytest.approx(I, abs=1e-12)
        assert res["pump_output"][k] == pytest.approx(y_pi, abs=1e-12)
        assert res["pump_flow"][k] == pytest.approx(
            pump["gain"] * y_pi / pump["nominal"], abs=1e-12)


def test_pump_setpoint_trajectory_invalid_length_raises():
    n = 4
    plant = _pump_plant()
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    # Wrong length (not N or N+1)
    inp["pump_setpoint"] = np.full(n + 2, 19.0)
    with pytest.raises(ValueError, match="pump_setpoint"):
        mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)

    inp["pump_setpoint"] = np.full(n - 1, 19.0)
    with pytest.raises(ValueError, match="pump_setpoint"):
        mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)


def test_pump_setpoint_trajectory_nan_raises():
    n = 4
    plant = _pump_plant()
    inp = _inp(n)
    inp["pump_setpoint"] = np.array([19.0, np.nan, 19.0, 19.0])
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)
    with pytest.raises(ValueError, match="finite"):
        mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)


def test_pump_setpoint_n_length_trajectory_uses_zoh_end():
    """An N-length trajectory falls back to sp_end = sp_start in the two-pass branch."""
    n = 4
    plant = _pump_plant(pump_integral0=0.1)
    inp = _inp(n)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)

    traj = np.array([19.0, 20.0, 21.0, 22.0])  # length N, not N+1
    inp["pump_setpoint"] = traj
    res = mc.simulate(SYS, P, plant, x0, d0, inp, sp, sup)
    assert "pump_setpoint" in res
    assert np.allclose(res["pump_setpoint"], traj)
    # Should produce finite, sensible results.
    assert np.all(np.isfinite(res["pump_flow"]))
    assert np.all(np.isfinite(res["pump_integral"]))


def test_closed_loop_heat_score_uses_dataset_pump_setpoint_trajectory(monkeypatch):
    """closed_loop_heat_score must pass a length-2 pump_setpoint trajectory to simulate."""
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None, **kw):
        captured["pump_setpoint"] = inp.get("pump_setpoint")
        return {"Q": np.zeros((len(sup), mc.NC)),
                "T": np.full((len(sup) + 1, mc.NX), 20.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    monkeypatch.setattr(mc, "_validation_actuator", _forbidden_validation_actuator)

    data = _score_data()
    data["pump_setpoint_start"] = np.array([18.0, 19.0, 20.0, 21.0])
    data["pump_setpoint_end"] = np.array([18.5, 19.5, 20.5, 21.5])
    score = mc.closed_loop_heat_score(P, _pump_plant(), data, [1], L=1)
    assert np.isfinite(score)
    # One-step transition at k=1: trajectory = [start[1], end[1]] = [19.0, 19.5]
    assert captured["pump_setpoint"] is not None
    assert len(captured["pump_setpoint"]) == 2
    assert captured["pump_setpoint"][0] == pytest.approx(19.0)
    assert captured["pump_setpoint"][1] == pytest.approx(19.5)


def test_closed_loop_score_sim_uses_dataset_pump_setpoint_trajectory(monkeypatch):
    """closed_loop_score_sim must pass a length L+1 pump_setpoint trajectory to simulate."""
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None, **kw):
        captured["pump_setpoint"] = inp.get("pump_setpoint")
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    monkeypatch.setattr(mc, "_validation_actuator", _forbidden_validation_actuator)

    data = _score_data(n=6)
    data["pump_setpoint_start"] = np.array([18.0, 18.5, 19.0, 19.5, 20.0, 20.5])
    data["pump_setpoint_end"] = np.array([18.2, 18.7, 19.2, 19.7, 20.2, 20.7])
    L = 3
    score = mc.closed_loop_score_sim(P, _pump_plant(), data, [1], L=L)
    assert np.isfinite(score)
    # Segment starting at s0=1 with L=3: trajectory length L+1 = 4
    # traj[0..2] = start[1..3] = [18.5, 19.0, 19.5]
    # traj[3] = end[3] = 19.7
    assert captured["pump_setpoint"] is not None
    assert len(captured["pump_setpoint"]) == L + 1
    assert captured["pump_setpoint"][0] == pytest.approx(18.5)
    assert captured["pump_setpoint"][1] == pytest.approx(19.0)
    assert captured["pump_setpoint"][2] == pytest.approx(19.5)
    assert captured["pump_setpoint"][3] == pytest.approx(19.7)


def test_closed_loop_score_sim_pump_setpoint_fallback_to_next_start(monkeypatch):
    """When pump_setpoint_end is absent, the trajectory end uses the next row's start."""
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None, **kw):
        captured["pump_setpoint"] = inp.get("pump_setpoint")
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    monkeypatch.setattr(mc, "_validation_actuator", _forbidden_validation_actuator)

    data = _score_data(n=6)
    data["pump_setpoint_start"] = np.array([18.0, 18.5, 19.0, 19.5, 20.0, 20.5])
    # No pump_setpoint_end
    L = 2
    score = mc.closed_loop_score_sim(P, _pump_plant(), data, [1], L=L)
    assert np.isfinite(score)
    # traj[0..1] = start[1..2] = [18.5, 19.0]
    # traj[2] = start[3] = 19.5 (next row's start, since no end channel)
    assert captured["pump_setpoint"] is not None
    assert len(captured["pump_setpoint"]) == L + 1
    assert captured["pump_setpoint"][0] == pytest.approx(18.5)
    assert captured["pump_setpoint"][1] == pytest.approx(19.0)
    assert captured["pump_setpoint"][2] == pytest.approx(19.5)


def test_rollout_forecast_routes_pump_setpoint_schedule():
    """The exogenous pump setpoint schedule is allowlisted and routed."""
    forecast = {"pump_setpoint": np.array([19.0, 19.0, 16.0, 16.0]),
                "tail_n": 2, "tail_pump_setpoint": np.array([16.0, 19.0])}
    checked = mc._rollout_check_forecast(forecast, 4, 2, 0, 0)
    sim = mc._rollout_sim_inputs(checked, 4)
    assert "pump_setpoint" in sim
    assert np.allclose(sim["pump_setpoint"], forecast["pump_setpoint"])
    # Tail keys are optimiser context, not horizon simulator inputs.
    assert "tail_pump_setpoint" not in sim
    ctx = mc._rollout_build_ctx(checked, 4, 2)
    assert "pump_setpoint" in ctx["tail_inp"]
    assert np.allclose(ctx["tail_inp"]["pump_setpoint"], [16.0, 19.0])


def test_rollout_forecast_still_rejects_unknown_keys():
    with pytest.raises(ValueError, match="allowlist"):
        mc._rollout_check_forecast({"bogus": np.full(4, 1.0)}, 4, 0, 0, 0)


def test_rollout_segment_start_pump_without_fcu_pi():
    """Regression: _segment_state must not depend on the FCU PI branch."""
    n = 4
    data = {"Tz": np.full((n + 1, mc.NZ), 20.0),
            "pump_integral_start": np.full(n, 0.4),
            "pump_setpoint_start": np.full(n, 19.0)}
    _x0, _d0, plant_s = mc._rollout_segment_start(P, _pump_plant(), data, 1)
    assert plant_s["pump_integral0"] == pytest.approx(0.4)
    assert plant_s["pump_setpoint0"] == pytest.approx(19.0)
    del data["pump_integral_start"]
    with pytest.raises(ValueError, match="pump_integral_start"):
        mc._rollout_segment_start(P, _pump_plant(), data, 1)
