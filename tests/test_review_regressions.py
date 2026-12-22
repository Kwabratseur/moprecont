"""Regression tests for state, forecast and energy-channel review findings."""
import importlib.util as _ilu
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_review_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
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


def test_extend_inputs_fills_scalars_and_rejects_empty_arrays():
    out = mc.extend_inputs({"T_o": 5.0, "Iz": np.ones((2, mc.NZ))}, 5)
    assert np.array_equal(out["T_o"], np.full(5, 5.0))
    assert out["Iz"].shape == (5, mc.NZ)
    with pytest.raises(ValueError, match="empty forecast"):
        mc.extend_inputs({"T_o": np.array([])}, 2)


def test_short_actuator_forecast_is_an_error_not_an_edge_hold():
    with pytest.raises(ValueError, match="actuator forecast"):
        mc.simulate(SYS, P, mc.DEFAULT_PLANT, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                    _inp(2), np.full((2, mc.NC), 21.0), np.full(2, 40.0),
                    actuator=np.array([1.0]))


def _pi_plant(two_pi=False):
    pi = {"k": 0.1, "ti": 120.0, "ni": 0.9, "ymin": 0.0, "ymax": 1.0,
          "gain": 19.0, "ua": 600.0, "offset": 21.0, "t_min": 21.0, "t_max": 40.0}
    if two_pi:
        pi["cool"] = {"k": 0.1, "ti": 120.0, "ni": 0.9, "ymin": 0.0, "ymax": 1.0,
                      "offset": 24.0, "gain": -12.0, "t_min": 12.0, "t_max": 24.0}
    return dict(mc.DEFAULT_PLANT, fcu_pi=pi, heat_fuel="gas", q_max=20000.0)


def test_fan_filter_requires_a_complete_state_propagating_two_pi_plant():
    metadata = {"fan_rise_time": 30.0, "fan_filter_order": 2,
                "fan_filter_normalized": True, "fan_filter_state0": np.array([0.2, 0.2])}
    raw = dict(mc.DEFAULT_PLANT, **metadata)
    with pytest.raises(ValueError, match="complete two-PI"):
        mc.simulate(SYS, P, raw, np.full(mc.NX, 20.0), np.zeros(mc.NZ), _inp(1),
                    np.full((1, mc.NC), 21.0), np.array([40.0]))
    single = dict(_pi_plant(), **metadata)
    with pytest.raises(ValueError, match="complete two-PI"):
        mc.simulate(SYS, P, single, np.full(mc.NX, 20.0), np.zeros(mc.NZ), _inp(1),
                    np.full((1, mc.NC), 21.0), np.array([40.0]))
    complete = dict(_pi_plant(two_pi=True), **metadata)
    res = mc.simulate(SYS, P, complete, np.full(mc.NX, 20.0), np.zeros(mc.NZ), _inp(1),
                      np.full((1, mc.NC), 21.0), np.array([40.0]), actuator=np.array([1.0]))
    assert np.asarray(res["fan_filter_state_end"]).shape == (2,)
    assert np.all(np.isfinite(res["fan_filter_state_end"]))


def test_single_pi_and_generic_coil_honour_measured_supply_override():
    inp = _inp(1)
    inp["supply_override"] = np.array([True])
    x0 = np.full(mc.NX, 20.0)
    res = mc.simulate(SYS, P, _pi_plant(), x0, np.zeros(mc.NZ), inp,
                      np.full((1, mc.NC), 21.0), np.array([40.0]), actuator=np.array([1.0]))
    assert res["Tw"][0] == pytest.approx(40.0)

    coil = dict(mc.DEFAULT_PLANT, coil_ua=600.0, coil_target=[0.0, 1.0, 0.0],
                coil_min=21.0, coil_max=40.0)
    res = mc.simulate(SYS, P, coil, x0, np.zeros(mc.NZ), inp,
                      np.full((1, mc.NC), 21.0), np.array([40.0]), actuator=np.array([1.0]))
    assert res["Tw"][0] == pytest.approx(40.0)


def _score_data(n=4):
    return {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
            "Qrad": np.arange(n, dtype=float)[:, None] * 100.0,
            "Tz": np.full((n, mc.NZ), 20.0),
            "sp": np.full((n, mc.NC), 21.0), "sup_sp": np.full(n, 40.0),
            "Tw_start": np.full((n, 1), np.nan), "Tw": np.full((n, 1), 30.0)}


def _fake_score_sim(captured):
    def fake(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        captured.update(plant)
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0)}
    return fake


def test_closed_loop_emitter_state_uses_previous_transition(monkeypatch):
    captured = {}
    monkeypatch.setattr(mc, "simulate", _fake_score_sim(captured))
    data = _score_data()
    plant = dict(mc.DEFAULT_PLANT, storage_c=0.0, emitter_tau=3600.0)
    mc.closed_loop_score_sim(P, plant, data, [1], L=1)
    # Qrad[1] belongs to transition 1 -> 2; the state at the start of
    # transition 1 is the heat delivered during transition 0 -> 1.
    assert captured["emitter_q0"] == pytest.approx(data["Qrad"][0])
    with pytest.raises(ValueError, match="emitter_q_start"):
        mc.closed_loop_score_sim(P, plant, data, [0], L=1)


def test_closed_loop_water_nan_falls_back_to_interval_water(monkeypatch):
    captured = {}
    monkeypatch.setattr(mc, "simulate", _fake_score_sim(captured))
    data = _score_data()
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0)
    mc.closed_loop_score_sim(P, plant, data, [1], L=1)
    assert captured["storage_T0"] == pytest.approx(30.0)


def test_closed_loop_water_interval_fallback_is_not_deployment_valid():
    data = _score_data()  # NaN Tw_start, finite interval-average Tw
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0)
    with pytest.raises(ValueError, match="Tw_start"):
        mc.closed_loop_score_sim(P, plant, data, [1], L=1,
                                 require_measured_start=True)


def test_closed_loop_heat_score_missing_water_state_is_an_error(monkeypatch):
    data = _score_data()
    data.pop("Tw_start")
    data.pop("Tw")
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0, storage_T0=55.0)
    with pytest.raises(ValueError, match="no finite water state"):
        mc.closed_loop_heat_score(P, plant, data, [1], L=1, storage_c=100.0)


def test_closed_loop_water_state_uses_matching_start_mass_and_temperature(monkeypatch):
    captured = {}
    monkeypatch.setattr(mc, "simulate", _fake_score_sim(captured))
    data = _score_data()
    data["Tw_start"] = np.array([[30.0, 50.0], [30.0, 50.0], [30.0, 50.0], [30.0, 50.0]])
    data["water_mass_start"] = np.array([[1.0, 3.0], [1.0, 3.0], [1.0, 3.0], [1.0, 3.0]])
    plant = dict(mc.DEFAULT_PLANT, storage_c=999.0, storage_T0=99.0)
    mc.closed_loop_score_sim(P, plant, data, [1], L=1)
    assert captured["storage_c"] == pytest.approx(4.0 * 4186.0)
    assert captured["storage_T0"] == pytest.approx(45.0)


def test_closed_loop_heat_score_honours_explicit_capacity_without_mass_channel(monkeypatch):
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        captured.update(plant)
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0),
                "Q": np.zeros((len(sup), mc.NC))}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    data = _score_data()
    plant = dict(mc.DEFAULT_PLANT, storage_c=100.0)
    mc.closed_loop_heat_score(P, plant, data, [1], L=1, storage_c=200.0)
    assert captured["storage_c"] == pytest.approx(200.0)
    assert captured["storage_T0"] == pytest.approx(30.0)


def test_closed_loop_missing_pi_state_is_not_silently_reused(monkeypatch):
    monkeypatch.setattr(mc, "simulate", _fake_score_sim({}))
    data = _score_data()
    with pytest.raises(ValueError, match="heating PI integrator"):
        mc.closed_loop_score_sim(P, _pi_plant(), data, [1], L=1)


def test_evaluate_plan_forwards_actuator_and_handles_scalar_fan_with_co2(monkeypatch):
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        captured["actuator"] = actuator
        n = len(sup)
        return {"P": np.zeros(n), "T": np.full((n + 1, mc.NX), 20.0),
                "Q": np.zeros((n, mc.NC)), "Pfan": np.array([7.0])}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    monkeypatch.setattr(mc, "plan_terms", lambda *args: {})
    ctx = {"fan": {"qv_a": 0.0, "qv_b": 60.0, "power_w": 100.0},
           "actuator": np.array([0.25, 0.75]),
           "co2": {"C0": 400.0, "E": np.zeros(2), "qinf": 45.0, "V": 268.0, "cout": 420.0}}
    res, _ = mc.evaluate_plan(None, None, {}, None, None, _inp(2),
                              np.full((2, mc.NC), 21.0), np.full(2, 35.0), ctx,
                              fan_pct=50.0)
    assert np.array_equal(captured["actuator"], ctx["actuator"])
    assert res["Pfan"] == pytest.approx([21.5, 21.5])
    assert res["C"].shape == (3,)


def test_autonomy_coasts_source_and_excludes_gas_from_battery_load(monkeypatch):
    calls = []

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        calls.append(None if actuator is None else np.asarray(actuator, float).copy())
        n = len(sup)
        hold = len(calls) > 1
        return {"T": np.full((n + 1, mc.NX), 20.0),
                "Q": np.full((n, mc.NC), 100.0 if hold else 0.0),
                "P": np.full(n, 10.0), "Pheat": np.full(n, 100.0),
                "Pfan": np.full(n, 5.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    plant = dict(mc.DEFAULT_PLANT, source_q=[1.0, 0.0, 0.0], storage_c=100.0,
                 heat_fuel="gas")
    result = mc.autonomy(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                         _inp(4), days=1)
    assert np.array_equal(calls[0], np.zeros(96))
    # Only 10 W electric + 5 W fan loads the battery; 100 W Pheat is gas.
    # autonomy rounds this diagnostic to 0.1 kWh (15 W * 24 h = 0.36 kWh).
    assert result["heat_kwh_24h"] == pytest.approx(0.4, abs=1e-9)


def test_continuous_pump_flow_scales_emitter_heat_once():
    plant = dict(mc.DEFAULT_PLANT, UA=[100.0], constant_flow=True, q_max=1.0e6,
                 stooklijn=[0.0, 1.0, 0.0])
    res = mc.simulate(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                      _inp(1), np.full((1, mc.NC), 20.0), np.array([40.0]),
                      actuator=np.array([0.5]))
    # UA*(Tw-Tz)*flow = 100*20*0.5 W; flow must not be applied twice.
    assert res["Q"][0, 0] == pytest.approx(1000.0)


def test_prescribed_flow_input_is_exogenous_and_explicit_actuator_wins():
    plant = dict(mc.DEFAULT_PLANT, UA=[100.0], constant_flow=True, q_max=1.0e6,
                 stooklijn=[0.0, 1.0, 0.0])
    inp = _inp(1)
    inp["actuator"] = np.array([0.5])
    args = (SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp,
            np.full((1, mc.NC), 20.0), np.array([40.0]))
    res = mc.simulate(*args)
    assert res["Q"][0, 0] == pytest.approx(1000.0)
    explicit = mc.simulate(*args, actuator=np.array([0.25]))
    assert explicit["Q"][0, 0] == pytest.approx(500.0)


def test_thermostat_flow_scales_capacity_not_heat_demand():
    plant = dict(mc.DEFAULT_PLANT, UA=[100.0], constant_flow=False, q_max=1.0e6,
                 stooklijn=[0.0, 1.0, 0.0])
    args = (SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), _inp(1),
            np.full((1, mc.NC), 20.0), np.array([40.0]))
    design = mc.simulate(*args, actuator=np.array([1.0]))
    half = mc.simulate(*args, actuator=np.array([0.5]))
    design_heat = design["Q"][0, 0]
    design_capacity = 100.0 * (40.0 - 20.0)
    assert 0.0 < design_heat < design_capacity
    # The thermostat asks for design_heat watts.  Half flow halves the
    # emitter capacity, not the watt requirement when capacity suffices.
    assert half["Q"][0, 0] == pytest.approx(min(design_heat, 0.5 * design_capacity))


def test_machine_cap_is_not_scaled_by_pump_flow():
    plant = dict(mc.DEFAULT_PLANT, UA=[100.0], constant_flow=True, q_max=1500.0,
                 stooklijn=[0.0, 1.0, 0.0])
    res = mc.simulate(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                      _inp(1), np.full((1, mc.NC), 20.0), np.array([40.0]),
                      actuator=np.array([0.5]))
    # Delivery is min(0.5 * 100 * 20, 1500) = 1000 W, not min(..., 750).
    assert res["Q"][0, 0] == pytest.approx(1000.0)


def test_emitter_lag_filters_delivered_heat_at_partial_flow():
    plant = dict(mc.DEFAULT_PLANT, UA=[100.0], constant_flow=True, q_max=1.0e6,
                 stooklijn=[0.0, 1.0, 0.0], storage_c=0.0,
                 emitter_tau=3600.0, emitter_q0=np.array([1000.0]))
    res = mc.simulate(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                      _inp(1), np.full((1, mc.NC), 20.0), np.array([40.0]),
                      actuator=np.array([0.5]))
    alpha = float(np.exp(-mc.DT / 3600.0))
    delivered_demand = 0.5 * 100.0 * (40.0 - 20.0)
    expected = alpha * 1000.0 + (1.0 - alpha) * delivered_demand
    assert res["Q"][0, 0] == pytest.approx(expected)


def test_fcu_machine_cap_is_not_scaled_by_fan_flow():
    plant = _pi_plant()
    plant.update(q_max=1000.0, pi_integral0=10.0, actuator_heat_binary=False,
                 storage_c=0.0, emitter_tau=0.0)
    res = mc.simulate(SYS, P, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                      _inp(1), np.full((1, mc.NC), 21.0), np.array([40.0]),
                      actuator=np.array([0.5]))
    # The PI requests more than 1000 W; the machine limit is 1000 W even
    # though the fan is at half flow.
    assert res["Qheat"][0, 0] == pytest.approx(1000.0)


@pytest.mark.parametrize("deployable", [False, np.bool_(False), 0])
def test_non_override_validation_does_not_use_future_measurement(monkeypatch, deployable):
    data = _score_data()
    data["actuator_deployable"] = deployable
    data["actuator"] = np.array([0.0, 1.0, 0.0, 1.0])
    data["actuator_meas"] = np.array([1.0, 0.0, 1.0, 0.0])
    captured = {}

    def fake_sim(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
        captured["actuator"] = None if actuator is None else np.asarray(actuator, float).copy()
        return {"T": np.full((len(sup) + 1, mc.NX), 20.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    mc.closed_loop_score_sim(P, mc.DEFAULT_PLANT, data, [1], L=1)
    # Segment 1 uses deployable command 1, not measured future value 0.
    assert np.array_equal(captured["actuator"], np.array([1.0]))

    data["actuator_deployable"] = True
    mc.closed_loop_score_sim(P, mc.DEFAULT_PLANT, data, [1], L=1)
    # Explicitly overrideable actuators retain the measured-flow validation.
    assert np.array_equal(captured["actuator"], np.array([0.0]))
