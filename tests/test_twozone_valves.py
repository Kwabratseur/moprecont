"""FMU-free regressions for the twozone valve/emitter integration."""
import importlib.util as _ilu
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_twozone_valves_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
mc.configure({"zones": [
    {"id": "day", "floor": 0, "envelope": 14.0, "emitter": 100.0},
    {"id": "night", "floor": 0, "envelope": 14.0, "emitter": 100.0,
     "neighbours": ["day"]},
], "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)


def _plant():
    plant = dict(mc.DEFAULT_PLANT, UA=[100.0, 100.0], stooklijn=[0.0, 1.0, 0.0],
                 q_max=1.0e6, q_loss=0.0, standby=0.0)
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


def _inp(n=1):
    return {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}


def _fine_zoh(state, command, dt, rate, n=12000):
    """Independent RK4 reference for a constant-command filter interval."""
    x = np.asarray(state, float).copy()
    h = dt / n
    integral = np.zeros(2)

    def derivative(y):
        return np.array([rate * (command - y[0]), rate * (y[0] - y[1])])

    for _ in range(n):
        k1 = derivative(x)
        k2 = derivative(x + 0.5 * h * k1)
        k3 = derivative(x + 0.5 * h * k2)
        k4 = derivative(x + h * k3)
        integral += 0.5 * h * (x + x + h * k4)
        x += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return x, integral / dt


def test_valve_rate_phi_and_onoff_latch_match_fmu_law():
    rate = mc._valve_filter_rate(240.0, 2, True)
    assert rate == pytest.approx(0.0324359799231895, rel=0.0, abs=1.0e-15)
    np.testing.assert_allclose(
        mc._valve_phi(np.array([0.0, 0.01, 0.5, 1.0])),
        [1.0e-4, 50.0 ** -0.99, 50.0 ** -0.5, 1.0], rtol=1.0e-12)
    previous = np.array([False, True])
    # Below sp-1 opens; inside the band latches; above sp+1 closes.
    np.testing.assert_array_equal(
        mc._onoff_latch(previous, [19.0, 21.0], [21.0, 21.0], [2.0, 2.0]),
        [True, True])
    np.testing.assert_array_equal(
        mc._onoff_latch([True, True], [20.5, 22.1], [21.0, 21.0], [2.0, 2.0]),
        [True, False])
    np.testing.assert_array_equal(
        mc._onoff_latch([True, False], [21.0, 19.0], [21.0, 21.0], [2.0, 2.0]),
        [True, True])


def test_valve_zoh_filter_endpoint_and_interval_mean_match_independent_reference():
    rate = mc._valve_filter_rate(240.0, 2, True)
    end, mean = mc._valve_filter_interval((0.0, 0.0), 1.0, 60.0, rate)
    expected_end, expected_mean = _fine_zoh((0.0, 0.0), 1.0, 60.0, rate)
    np.testing.assert_allclose(end, expected_end, atol=1.0e-9, rtol=0.0)
    np.testing.assert_allclose(mean, expected_mean, atol=2.0e-7, rtol=0.0)
    # A shutdown must use the integral, not an endpoint trapezoid.
    end, mean = mc._valve_filter_interval((1.0, 1.0), 0.0, 240.0, rate)
    expected_end, expected_mean = _fine_zoh((1.0, 1.0), 0.0, 240.0, rate)
    np.testing.assert_allclose(end, expected_end, atol=1.0e-9, rtol=0.0)
    np.testing.assert_allclose(mean, expected_mean, atol=2.0e-7, rtol=0.0)
    assert mean[1] < 0.5


def test_simulate_regenerates_commands_and_ignores_oracle_trajectories():
    plant = _plant()
    plant["constant_flow"] = True  # must not re-enable the scalar twozone model
    inp = _inp(1)
    oracle_inp = dict(inp, actuator=np.array([0.0]),
                      valve_command=np.array([[0.0, 0.0]]),
                      pump_request=np.array([999.0]))
    args = (SYS, P, plant, np.array([19.0, 23.0, 20.0]), np.zeros(2))
    first = mc.simulate(*args, inp, np.array([[21.0, 21.0]]), np.array([45.0]),
                        actuator=np.array([1.0]))
    second = mc.simulate(*args, oracle_inp, np.array([[21.0, 21.0]]), np.array([45.0]),
                         actuator=np.array([0.0]))
    for key in ("T", "Q", "valve_command", "valve_filter_state", "pump_filter_state"):
        np.testing.assert_allclose(first[key], second[key], rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(first["valve_latch_end"], [True, False])
    assert first["valve_filter_state"].shape == (2, 2, 2)
    assert first["pump_filter_state"].shape == (2, 2)
    assert first["valve_filter_state_end"][0, 1] > 0.99
    assert first["pump_filter_state_end"][1] > 0.0
    assert np.all(np.isfinite(first["Q"]))


def test_optimizer_suffix_inherits_predicted_valve_and_pump_boundary_states(monkeypatch):
    plant = _plant()
    n = 4
    inp = _inp(n)
    sp = np.full((n, 2), 21.0)
    sup = np.full(n, 35.0)
    ctx = {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
           "warm": sp + 1.5, "price_eff": np.full(n, 0.30)}
    original = mc.simulate
    history = []
    suffix_count = [0]

    def recording_simulate(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg,
                           tau_d=6 * 3600.0, actuator=None, feedback=False):
        length = len(sup_arg)
        state = np.asarray(plant_arg["valve_dynamics"]["state0"], float).copy()
        if length < n:
            suffix_count[0] += 1
            k0 = n - length
            # cur_res is always one of the earlier full/suffix results.  Check
            # both the building state and every dynamic state at that boundary.
            assert any(
                np.allclose(result["T"][k0], x0, atol=1.0e-12, rtol=0.0)
                and np.allclose(result["valve_filter_state"][k0], state,
                                atol=1.0e-12, rtol=0.0)
                for result in history)
        result = original(sys, p, plant_arg, x0, d0, inp_arg, sp_arg, sup_arg,
                          tau_d, actuator=actuator, feedback=feedback)
        history.append(result)
        return result

    monkeypatch.setattr(mc, "simulate", recording_simulate)
    weights = dict(mc.DEFAULT_WEIGHTS, w_term=0.0, w_preheat=0.0)
    mc.optimise(SYS, P, plant, np.array([19.0, 23.0, 20.0]), np.zeros(2),
                inp, sp, sup, ctx, passes=1, block_h=0.25,
                shift_set=(0.0, 0.1), sup_delta=(0.0,), zone_offsets=(0.0,),
                sup_limits=(35.0, 35.0), weights=weights)
    assert suffix_count[0] > 0


def test_tail_requires_and_accepts_complete_valve_terminal_state():
    plant = _plant()
    inp = _inp(1)
    sp = np.array([[21.0, 21.0]])
    sup = np.array([35.0])
    ctx = {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
           "warm": sp + 1.5, "price_eff": np.array([0.30])}
    res = mc.simulate(SYS, P, plant, np.array([19.0, 23.0, 20.0]), np.zeros(2),
                      inp, sp, sup)
    value = mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], np.zeros(2), None,
                               inp, sp, sup, ctx, valve_state_end=res["valve_state_end"])
    assert np.isfinite(value)
    closed_state = {"filter": np.zeros((2, 2)), "latch": np.zeros(2, bool),
                    "pump_filter": np.zeros(2)}
    closed_value = mc.tail_cost_to_go(
        SYS, P, plant, res["T"][-1], np.zeros(2), None, inp, sp, sup, ctx,
        valve_state_end=closed_state)
    assert not np.isclose(value, closed_value)
    with pytest.raises(ValueError, match="end states"):
        mc.tail_cost_to_go(SYS, P, plant, res["T"][-1], np.zeros(2), None,
                           inp, sp, sup, ctx)


def test_optimizer_tail_cache_accepts_complete_valve_states():
    plant = _plant()
    inp = _inp(1)
    sp = np.full((1, 2), 21.0)
    sup = np.full(1, 35.0)
    ctx = {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
           "warm": sp + 1.5, "price_eff": np.full(1, 0.30)}
    out = mc.optimise(SYS, P, plant, np.array([19.0, 23.0, 20.0]), np.zeros(2),
                      inp, sp, sup, ctx, passes=1, block_h=0.25,
                      shift_set=(0.0,), sup_delta=(0.0,), zone_offsets=(0.0,),
                      sup_limits=(35.0, 35.0))
    assert np.isfinite(out["cost"])
    assert out["res"]["valve_state_end"]["filter"].shape == (2, 2)


def _score_data(n=4):
    data = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
            "Qrad": np.zeros((n, 2)), "Tz": np.full((n, 2), 20.0),
            "sp": np.full((n, 2), 21.0), "sup_sp": np.full(n, 35.0),
            "actuator": np.ones(n), "actuator_meas": np.ones(n),
            "actuator_policy": "explicit_override", "actuator_deployable": True,
            "valve_metadata": {"nominal_zone_flow": np.array([0.1722222222] * 2)},
            "valve_filter_start": np.zeros((n, 2, 2)),
            "valve_latch_start": np.zeros((n, 2), bool),
            "pump_filter_start": np.zeros((n, 2))}
    for k in range(n):
        data["valve_filter_start"][k] = 0.01 * (k + 1)
        data["valve_latch_start"][k] = [bool(k % 2), not bool(k % 2)]
        data["pump_filter_start"][k] = [0.1 + 0.01 * k, 0.2 + 0.01 * k]
    return data


def test_closed_loop_validation_uses_only_segment_start_and_no_actuator_oracle(monkeypatch):
    plant = _plant()
    data = _score_data()
    captured = []

    def fake_simulate(sys, p, plant_arg, x0, d0, inp, sp, sup,
                      tau_d=6 * 3600.0, actuator=None, feedback=False):
        captured.append((np.asarray(plant_arg["valve_dynamics"]["state0"]).copy(), actuator))
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0),
                "Q": np.zeros((len(sup), mc.NC)),
                "Qp": np.zeros((len(sup), mc.NZ - mc.NC))}

    monkeypatch.setattr(mc, "simulate", fake_simulate)
    mc.closed_loop_score_sim(P, plant, data, [1], L=1)
    mc.closed_loop_heat_score(P, plant, data, [1], L=1)
    assert len(captured) == 2
    for state, actuator in captured:
        np.testing.assert_allclose(state, data["valve_filter_start"][1])
        assert actuator is None
        assert not np.allclose(state, data["valve_filter_start"][2])


def test_emitter_fit_uses_each_zones_own_flow(monkeypatch):
    import bench.run_boptest as rb

    # Use this test module's private two-zone core, not the process-global
    # house configured by another test.
    monkeypatch.setattr(rb, "mc", mc)
    n = 30
    nominal = np.array([0.1722222222, 0.1722222222])
    branch_flow = np.column_stack([np.full(n, nominal[0]), np.full(n, 0.5 * nominal[1])])
    data = {"Tw": np.full((n, 1), 35.0),
            "Tz_interval": np.full((n, 2), 20.0),
            "Qrad": np.column_stack([np.full(n, 1800.0), np.full(n, 900.0)]),
            "valve_flow": branch_flow,
            "valve_metadata": {"nominal_zone_flow": nominal},
            "actuator_meas": np.ones(n), "w": np.ones(n)}
    out, info = rb.fit_water_emitter(data, {"UA": [50.0, 50.0]})
    assert info["available"] is True
    assert info["per_zone_flow"] is True
    np.testing.assert_allclose(out["UA"], [120.0, 120.0], rtol=1.0e-10)
    mismatched = dict(data, valve_flow=branch_flow[:, :1])
    _, mismatch_info = rb.fit_water_emitter(mismatched, {"UA": [50.0, 50.0]})
    assert mismatch_info["available"] is False


def test_fmu_observation_fields_and_interval_average_without_fmu():
    from bench.boptest_env import BoptestEnv, TESTCASES

    env = object.__new__(BoptestEnv)
    env.spec = TESTCASES["twozone_apartment_hydronic"]

    def strings(value):
        if isinstance(value, dict):
            for child in value.values():
                yield from strings(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from strings(child)
        elif isinstance(value, str):
            yield value

    env.vr = set(strings(env.spec["valve_dynamics"]))
    values = {name: 1.0 for name in env.vr}
    day = env.spec["valve_dynamics"]["zones"][0]
    night = env.spec["valve_dynamics"]["zones"][1]
    values[day["state"][0]], values[day["state"][1]] = 0.1, 0.2
    values[night["state"][0]], values[night["state"][1]] = 0.3, 0.4
    values[day["nominal_zone_flow"]] = values[night["nominal_zone_flow"]] = 0.2
    values[day["flow"]], values[night["flow"]] = 0.1, 0.2
    values[env.spec["valve_dynamics"]["pump"]["nominal"]] = 0.4
    values[env.spec["valve_dynamics"]["pump"]["state"][0]] = 0.5
    values[env.spec["valve_dynamics"]["pump"]["state"][1]] = 0.6
    env._get = lambda name: values[name]
    env._get_boolean = lambda name: bool(values[name] >= 0.5)
    obs = env._valve_observation()
    assert obs["valve_filter_state"].shape == (2, 2)
    np.testing.assert_allclose(obs["valve_flow_normalized"], [0.5, 1.0])
    np.testing.assert_allclose(obs["pump_filter_state"], [0.5, 0.6])
    before = {"time": 0.0, "valve_filter_state": np.zeros((2, 2)),
              "valve_actual": np.zeros(2), "pump_filter_state": np.zeros(2)}
    after = {"time": 60.0, "valve_filter_state": np.ones((2, 2)),
             "valve_actual": np.ones(2), "pump_filter_state": np.ones(2)}
    env.price_average = lambda t, dt: 0.3
    interval = env._interval_observation(before, after, 60.0)
    np.testing.assert_allclose(interval["valve_filter_state"], 0.5)
    np.testing.assert_allclose(interval["valve_actual"], 0.5)
    np.testing.assert_allclose(interval["pump_filter_state"], 0.5)
