"""FMU-free tests for the identified direct heat-source and water model."""
import importlib.util as _ilu
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location("mpc_core_source_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
sys.path.insert(0, _ROOT)
from bench import run_boptest as rb  # noqa: E402

# run_boptest imports its own mpc_core module instance; configure both copies.
_SOURCE_HOUSE = {"zones": [{"id": "z", "floor": 0, "envelope": 14.0, "emitter": 60.0,
                             "internal": 1.0, "solar": 1.0}], "attic": True}
mc.configure(_SOURCE_HOUSE)


@pytest.fixture(autouse=True)
def _configure_source_house():
    # Do not leak this module's shared-core configuration into other test
    # modules (or inherit another module's configuration at import time).
    rb.build_house(1, True, None, 25.0, 2018)
    mc.configure(_SOURCE_HOUSE)


def _source_data(n=60):
    rng = np.random.default_rng(4)
    u = np.tile([0.0, 0.5, 1.0, 1.0], n // 4)
    tz = np.full(n, 20.0) + rng.normal(0.0, 0.05, n)
    delta = np.array([1.0, 7.0, 12.0, 12.0])[np.arange(n) % 4]
    cq = np.array([12000.0, -1000.0, 100.0])
    cs = np.array([13000.0, -1000.0, 10.0])
    cp = np.array([5000.0, -2000.0])
    q = cq[0] * u + cq[1] * u * u + cq[2] * delta
    qs = cs[0] * u + cs[1] * u * u + cs[2] * delta
    mass = np.full((n, 1), 100.0)
    capacity = mass[:, 0] * 4186.0
    dt = np.full(n, 900.0)
    # Choose start/end so that both the mean water/room difference and the
    # reconstructed water input equal the values used to generate q/qs.
    change = (qs - q) * dt / capacity
    tw0 = tz + delta - 0.5 * change
    tw1 = tz + delta + 0.5 * change
    return {
        "actuator": u.copy(), "actuator_meas": u.copy(),
        "Qrad": q[:, None], "Psrc": cp[0] * u + cp[1] * u * u,
        "Tw_start": tw0[:, None], "Tw_end": tw1[:, None],
        "water_mass": mass, "Tz_interval": tz[:, None], "dt_s": dt,
        "w": np.ones(n),
    }, cq, cs, cp


def test_source_fit_recovers_physical_maps_and_water_capacity():
    data, cq, cs, cp = _source_data()
    plant, info = rb.fit_source_model(data, {"UA": [80.0], "q_max": 12000.0})
    assert info["available"] is True
    assert plant["source_q"] == pytest.approx(cq, rel=1e-6)
    assert plant["source_input_q"] == pytest.approx(cs, rel=1e-6)
    assert plant["source_p"] == pytest.approx(cp, rel=1e-6)
    assert plant["storage_c"] == pytest.approx(100.0 * 4186.0)
    assert info["rmse_q"] < 1e-6
    assert info["rmse_p"] < 1e-6


def test_source_fitted_plant_passes_deployability_with_two_power_coefficients():
    data, _cq, _cs, _cp = _source_data()
    plant, info = rb.fit_source_model(data, {"UA": [80.0], "q_max": 12000.0})
    assert info["available"] is True
    assert rb._plant_deployable(plant, require_source=True) is True
    assert rb._plant_deployable({k: v for k, v in plant.items() if k != "source_p"},
                                require_source=True) is False
    assert rb._plant_deployable(dict(plant, storage_c=0.0), require_source=True) is False
    assert rb._plant_deployable(dict(plant, source_p=[1.0, 2.0, 3.0]),
                                require_source=True) is False
    assert rb._plant_deployable(dict(plant, source_q=[1.0, float("nan"), 2.0]),
                                require_source=True) is False
    assert rb._plant_deployable({"UA": [50.0], "storage_c": 707003.0},
                                require_source=True) is False


def _simulation_case(actuator):
    plant = dict(mc.DEFAULT_PLANT)
    plant.update(source_q=[10000.0, -1000.0, 100.0],
                 source_input_q=[11000.0, -1000.0, 10.0],
                 source_p=[5000.0, -2000.0],
                 storage_c=100.0 * 4186.0, storage_T0=25.0,
                 storage_ua=0.0, q_max=20000.0)
    n = len(actuator)
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), 20.0)
    sup = np.full(n, 35.0)
    return plant, inp, sp, sup, np.asarray(actuator, float)


def test_source_simulation_heats_water_and_scales_electrical_power():
    plant, inp, sp, sup, actuator = _simulation_case([1.0, 1.0])
    res = mc.simulate(mc.build_system(mc.default_params()), mc.default_params(), plant,
                      np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup,
                      actuator=actuator)
    assert res["P"][0] == pytest.approx(3000.0)
    assert res["Qsrc"][0] > res["Q"][0, 0]       # net charging of the water
    assert res["Tw_end"] > 25.0
    assert res["Q"][0, 0] > 0.0


def test_source_simulation_off_state_has_no_compressor_power_and_cools_water():
    plant, inp, sp, sup, actuator = _simulation_case([0.0, 0.0])
    res = mc.simulate(mc.build_system(mc.default_params()), mc.default_params(), plant,
                      np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup,
                      actuator=actuator)
    assert np.all(res["P"] == 0.0)
    assert res["Q"][0, 0] == pytest.approx(500.0)  # passive UA*(25-20)
    assert res["Tw_end"] < 25.0


def test_source_feedback_follows_setpoint_without_changing_open_loop_plant():
    plant, inp, sp, sup, _ = _simulation_case([1.0, 1.0])
    args = (mc.build_system(mc.default_params()), mc.default_params(), plant,
            np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup)
    open_loop = mc.simulate(*args, actuator=np.ones(2))
    feedback = mc.simulate(*args, actuator=np.ones(2), feedback=True)
    # The direct-source FMU really is open-loop; the feedback policy is only
    # for a reference tail and must not alter that plant prediction.
    assert open_loop["T"][-1, 0] > 25.0
    assert feedback["T"][-1, 0] == pytest.approx(20.0 - mc.THERMOSTAT_OFFSET, abs=0.05)
    assert np.all(feedback["actuator"] < 1.0)


def test_source_feedback_tail_values_heat_instead_of_replaying_overheating():
    plant, inp, sp, sup, _ = _simulation_case([1.0] * 8)
    ctx = {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
           "warm": sp + 1.5, "price_eff": np.full(8, 0.30)}
    def tail(temp, water):
        return mc.tail_cost_to_go(
            mc.build_system(mc.default_params()), mc.default_params(), plant,
            np.full(mc.NX, temp), np.zeros(mc.NZ), water, inp, sp, sup, ctx,
            include_comfort=True, actuator_tail=np.ones(8), feedback=True)
    cold = tail(18.0, 20.0)
    warm = tail(20.0, 25.0)
    assert np.isfinite(cold) and np.isfinite(warm)
    assert warm < cold


def _coil_data(n=140):
    # Seven repeating phases with three steady on targets at different setpoints
    # and outdoor temperatures.  Transition rows are down-weighted for target
    # fitting but still identify the lag; steady rows identify target and UA.
    u = np.tile([0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 1.0], n // 7)
    sp = np.tile([12.0, 20.0, 21.0, 12.0, 22.0, 18.0, 19.0], n // 7)
    t_out = np.tile([5.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0], n // 7)
    tz = np.full(n, 20.0)
    t_min = 21.0
    coef = np.array([0.0, 1.5, -0.2])
    alpha_on, alpha_off = 0.5, 1.0
    target = np.where(u > 0.1, coef[0] + coef[1] * sp + coef[2] * t_out, t_min)
    target = np.maximum(target, t_min)
    phase = np.arange(n) % 7
    tw0 = np.where(phase == 0, t_min, np.where(phase == 3, 30.0,
                    np.where(phase == 2, 24.0, np.where(phase == 5, 26.0, target))))
    alpha = np.where(u > 0.1, alpha_on, alpha_off)
    tw1 = target + (tw0 - target) * alpha
    w = np.where((phase == 2) | (phase == 3) | (phase == 5), 0.3, 1.0)
    ua = 617.0
    q = ua * np.maximum(tw0 - tz, 0.0) * (u > 0.1)
    return {
        "actuator": u.copy(), "actuator_meas": u.copy(), "Qrad": q[:, None],
        "Tw_start": tw0[:, None], "Tw_end": tw1[:, None], "Tz_interval": tz[:, None],
        "sp": sp[:, None], "T_o": t_out, "w": w,
    }, coef, ua, t_min, alpha_on


def test_coil_fit_recovers_emitter_target_and_lag():
    data, coef, ua, t_min, alpha_on = _coil_data()
    plant, info = rb.fit_coil_model(data, {"UA": [80.0], "q_max": 12000.0})
    assert info["available"] is True
    assert plant["coil_ua"] == pytest.approx(ua)
    assert plant["coil_target"] == pytest.approx(coef)
    assert plant["coil_min"] == pytest.approx(t_min)
    assert plant["coil_max"] >= float(np.max(data["Tw_end"]))


def _fcu_pi_data(n=60):
    k, ti, ymin, ymax, gain, ua = 0.1, 120.0, 0.0, 1.0, 19.0, 617.0
    ni, offset, t_min, t_max = 0.9, 21.0, 21.0, 40.0
    u = np.tile([0.0, 0.5, 1.0, 0.5], n // 4)
    sp = np.full(n, 21.0)
    tz0 = np.full(n, 20.0)
    tzi = np.full(n, 20.0)
    i0 = np.full(n, 1.0)
    dt = np.full(n, 900.0)
    error0 = sp - tz0
    error = sp - tzi
    y0 = np.clip(k * (error0 + i0), ymin, ymax)
    i1 = np.array([mc.pi_step(error[j], i0[j], dt[j], k, ti, ymin, ymax, ni)[0]
                   for j in range(n)])
    y1 = np.clip(k * (error + i1), ymin, ymax)
    t_sup = np.clip(offset + gain * y1, t_min, t_max)
    q = u * ua * np.maximum(t_sup - tzi, 0.0)
    return {
        "actuator": u.copy(), "actuator_meas": u.copy(), "Qrad": q[:, None],
        "pi_integral_start": i0, "pi_integral_end": i1,
        "pi_output_start": y0, "pi_output_end": y1,
        "pi_k": np.full(n, k), "pi_ti": np.full(n, ti), "pi_ni": np.full(n, ni),
        "pi_ymin": np.full(n, ymin), "pi_ymax": np.full(n, ymax),
        "pi_offset": np.full(n, offset), "pi_gain": np.full(n, gain),
        "pi_t_min": np.full(n, t_min), "pi_t_max": np.full(n, t_max),
        "Tz": tz0[:, None], "Tz_end": tzi[:, None], "Tz_interval": tzi[:, None], "sp": sp[:, None],
        "Tw_end": t_sup[:, None], "dt_s": dt, "w": np.ones(n),
    }, (k, ti, ymin, ymax, gain, ua)


def test_fcu_pi_fit_validates_controller_and_recovers_gain_ua():
    data, (k, ti, ymin, ymax, gain, ua) = _fcu_pi_data()
    plant, info = rb.fit_fcu_pi_model(data, {"UA": [80.0], "q_max": 20000.0})
    assert info["available"] is True
    assert plant["fcu_pi"]["k"] == pytest.approx(k)
    assert plant["fcu_pi"]["ti"] == pytest.approx(ti)
    assert plant["fcu_pi"]["gain"] == pytest.approx(gain)
    assert plant["fcu_pi"]["ua"] == pytest.approx(ua)
    assert info["rmse_pi_output"] < 1e-9
    assert info["rmse_pi_integral"] < 1e-9
    assert info["rmse_q"] < 1e-6


def test_pi_simulation_replicates_integrator_and_coil_heat():
    plant = dict(mc.DEFAULT_PLANT)
    plant.update(fcu_pi={"k": 0.1, "ti": 120.0, "ni": 0.9, "ymin": 0.0, "ymax": 1.0,
                         "gain": 19.0, "ua": 600.0, "offset": 21.0,
                         "t_min": 21.0, "t_max": 40.0},
                 pi_integral0=1.0, actuator_heat_binary=True, q_max=20000.0)
    actuator = np.array([1.0, 1.0, 0.0])
    n = len(actuator)
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 35.0)
    res = mc.simulate(mc.build_system(mc.default_params()), mc.default_params(), plant,
                      np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup,
                      actuator=actuator)
    y_start, _ = mc.pi_output(1.0, 1.0, 0.1, 0.0, 1.0)
    t_sup_start = float(np.clip(21.0 + 19.0 * y_start, 21.0, 40.0))
    assert res["Tw"][0] == pytest.approx(t_sup_start)
    assert res["Q"][0, 0] > 0.0       # interval-average heat from coupled substeps
    assert res["Q"][-1, 0] == 0.0     # fan off
    # Without an explicit fuel type the FCU fallback is electric: heating must
    # not become a free energy source.
    assert np.allclose(res["P"], res["Pheat"] + res["Pcool"])
    assert res["P"][-1] == 0.0
    assert res["pi_integral"][0] == pytest.approx(1.0)
    assert res["pi_integral_end"] == pytest.approx(res["pi_integral"][-1])
    y_end, _ = mc.pi_output(21.0 - res["T"][-1, 0], res["pi_integral_end"], 0.1, 0.0, 1.0)
    assert res["Tw_end"] == pytest.approx(float(np.clip(21.0 + 19.0 * y_end, 21.0, 40.0)))


def test_pi_step_reproduces_saturated_anti_windup_equilibrium():
    # With a large negative error the lower limiter is active.  The exact
    # Buildings anti-windup law approaches (Ni-1)*error, rather than winding
    # up without bound or being frozen by an Euler approximation.
    error, ni, ti = -5.0, 0.9, 120.0
    equilibrium = (ni - 1.0) * error
    i_end, y_end, _ = mc.pi_step(error, 0.0, 3600.0, 0.1, ti, 0.0, 1.0, ni)
    assert i_end == pytest.approx(equilibrium, abs=1e-9)
    assert y_end == 0.0


def test_coil_simulation_uses_fan_gate_and_algebraic_coil_setpoint():
    plant = dict(mc.DEFAULT_PLANT)
    plant.update(coil_ua=600.0, coil_target=[0.0, 1.0, 0.0], coil_min=21.0,
                 coil_max=40.0, actuator_heat_binary=True, q_max=20000.0)
    actuator = np.array([1.0, 1.0, 0.0])
    n = len(actuator)
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), 22.0)
    sp[-1, 0] = 12.0
    sup = np.full(n, 35.0)
    res = mc.simulate(mc.build_system(mc.default_params()), mc.default_params(), plant,
                      np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup,
                      actuator=actuator)
    assert res["Q"][0, 0] == pytest.approx(1200.0)  # 600*(22-20), fan on
    assert res["Q"][-1, 0] == 0.0                  # fan off
    assert np.all(res["P"] == 0.0)
    assert res["Tw"][0] == pytest.approx(22.0)
    assert res["Tw_end"] == pytest.approx(21.0)     # clipped algebraic setpoint


def _two_pi_plant():
    plant = dict(mc.DEFAULT_PLANT)
    plant.update(
        fcu_pi={"k": 0.1, "ti": 120.0, "ni": 0.9, "ymin": 0.0, "ymax": 1.0,
                "gain": 19.0, "ua": 600.0, "offset": 21.0,
                "t_min": 21.0, "t_max": 40.0,
                "cool": {"k": 0.1, "ti": 120.0, "ni": 0.9, "ymin": 0.0, "ymax": 1.0,
                         "offset": 24.0, "gain": -12.0, "t_min": 12.0, "t_max": 24.0}},
        pi_integral0=0.0, pi_cool_integral0=0.0, cooling_mode0=False,
        q_max=20000.0, cool_q_max=20000.0, heat_eta=0.9, cool_cop=3.0,
        heat_fuel="gas", storage_c=0.0, emitter_tau=0.0, actuator_power_w=None)
    return plant


def _two_pi_simulation(zone_temp, raw_setpoint=24.0, override_setpoint=23.0,
                       supply_override=None, supply=35.0, cool_q_max=None):
    plant = _two_pi_plant()
    if cool_q_max is not None:
        plant["cool_q_max"] = cool_q_max
    n = 1
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
           "T_set_cool": np.full(n, override_setpoint),
           "T_set_cool_raw": np.full(n, raw_setpoint)}
    if supply_override is not None:
        inp["supply_override"] = np.asarray(supply_override, bool)
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, supply)
    x0 = np.full(mc.NX, 20.0)
    x0[0] = zone_temp
    p = mc.default_params()
    return mc.simulate(mc.build_system(p), p, plant, x0, np.zeros(mc.NZ), inp, sp, sup,
                       actuator=np.ones(n))


def test_two_pi_switch_uses_raw_schedule_not_cooling_override():
    # At 23.5 C the cooling PI asks for cooling (23 C override), but the raw
    # 24 C hysteresis input is still in its -1..0 K retention band.
    res = _two_pi_simulation(23.5)
    assert res["cooling_mode"][0] is False or not bool(res["cooling_mode"][0])
    assert res["Tw"][0] == pytest.approx(21.0)       # heating map, not cooling map
    assert res["Q"][0, 0] < 0.0                       # 21 C supply still cools a warm room
    assert res["Qcool"][0, 0] > 0.0

    # Above the raw 24 C threshold the switch selects the cooling map.  Limit
    # the synthetic cooling capacity so the test observes the mode at interval
    # end as well as the initial supply map.
    res = _two_pi_simulation(25.0, cool_q_max=10.0)
    assert bool(res["cooling_mode"][1])
    assert res["Tw"][0] == pytest.approx(21.6)        # 24 - 12*0.2
    assert res["Q"][0, 0] < 0.0


def test_two_pi_supply_override_is_explicit_and_signed_energy_is_preserved():
    normal = _two_pi_simulation(25.0, supply=40.0)
    assert normal["Tw"][0] == pytest.approx(21.6)     # sup is not silently used as an override
    assert normal["Qcool"][0, 0] > 0.0

    overridden = _two_pi_simulation(25.0, supply=40.0, supply_override=[True])
    assert overridden["Tw"][0] == pytest.approx(40.0)
    assert overridden["Qheat"][0, 0] > 0.0
    assert overridden["Qcool"][0, 0] == pytest.approx(0.0)
    assert overridden["Q"][0, 0] == pytest.approx(
        overridden["Qheat"][0, 0] - overridden["Qcool"][0, 0])


def test_closed_loop_score_uses_one_estimator_update_per_transition():
    p = mc.default_params()
    data = {"T_o": np.array([5.0, 5.0]), "T_att": np.array([8.0, 8.0]),
            "S": np.zeros(2), "I": np.zeros(2), "Qv": np.full(2, 60.0),
            "Qrad": np.zeros((2, 1)), "Tz": np.array([[20.0], [20.1]])}
    got = mc.closed_loop_score(p, {}, data, np.array([0]), L=1)
    est = mc.Estimator(p)
    est.init(data["Tz"][0, :mc.NZ])
    tm = est.T[:mc.NZ]
    known, hv = mc.zone_heat_inputs(p, np.array([data["S"][0]]),
                                    np.array([data["I"][0]]), np.array([data["Qv"][0]]), tm)
    q = (data["Qrad"][0] + np.asarray(known).ravel()[:mc.NZ]
         + np.asarray(hv).ravel()[:mc.NZ] * (data["T_o"][0] - tm))
    y = data["Tz"][1, :mc.NZ]
    est.step(data["T_o"][0], data["T_att"][0], q, y)
    expected = est.T_predict[:mc.NZ] - y
    assert got == pytest.approx(float(np.sqrt(np.mean(expected ** 2))))


def test_optimise_suffix_preserves_two_pi_controller_state(monkeypatch):
    p = mc.default_params()
    plant = _two_pi_plant()
    plant.update(pi_integral0=0.0, pi_cool_integral0=0.0, cooling_mode0=False)
    n = 12
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
           "T_set_cool": np.full(n, 23.0), "T_set_cool_raw": np.full(n, 24.0)}
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 35.0)
    x0 = np.full(mc.NX, 20.0)
    x0[0] = 25.0
    sys = mc.build_system(p)
    expected = mc.simulate(sys, p, plant, x0, np.zeros(mc.NZ), inp, sp, sup)
    ctx = {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
           "price_eff": np.full(n, 0.3), "tail_n": 1}
    real_simulate = mc.simulate
    suffix_calls = []

    def recording_simulate(sys_arg, p_arg, plant_arg, x0_arg, d0_arg, inp_arg,
                           sp_arg, sup_arg, *args, **kwargs):
        if len(sup_arg) < n:
            suffix_calls.append({"k0": n - len(sup_arg), "plant": plant_arg})
        return real_simulate(sys_arg, p_arg, plant_arg, x0_arg, d0_arg, inp_arg,
                             sp_arg, sup_arg, *args, **kwargs)

    # Keep the initial plan unbeatable so every suffix starts from the same
    # reference trajectory; this test is about state propagation, not search.
    monkeypatch.setattr(mc, "simulate", recording_simulate)
    monkeypatch.setattr(mc, "plan_terms", lambda *args, **kwargs: {
        "totaal": 0.0, "energie": 0.0, "comfort": 0.0, "kwh": 0.0})
    mc.optimise(sys, p, plant, x0, np.zeros(mc.NZ), inp, sp, sup, ctx,
                block_h=2, shift_set=(0.0,), sup_delta=(0,), sup_limits=(30.0, 40.0),
                weights={"w_term": 0.0}, passes=1, zone_offsets=(0.0,))
    assert suffix_calls
    for call in suffix_calls:
        k0 = call["k0"]
        plant_arg = call["plant"]
        assert plant_arg["pi_integral0"] == pytest.approx(expected["pi_integral"][k0])
        assert plant_arg["pi_cool_integral0"] == pytest.approx(expected["pi_cool_integral"][k0])
        assert bool(plant_arg["cooling_mode0"]) == bool(expected["cooling_mode"][k0])


def test_tail_two_pi_requires_and_forwards_cooling_end_state(monkeypatch):
    p = mc.default_params()
    plant = _two_pi_plant()
    n = 1
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
           "T_set_cool": np.full(n, 23.0), "T_set_cool_raw": np.full(n, 24.0)}
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 35.0)
    ctx = {"pref": sp, "lower": sp - 1.0, "upper": sp + 2.0,
           "price_eff": np.full(n, 0.3)}
    seen = []
    real_simulate = mc.simulate

    def recording_simulate(sys_arg, p_arg, plant_arg, *args, **kwargs):
        seen.append(plant_arg)
        return real_simulate(sys_arg, p_arg, plant_arg, *args, **kwargs)

    monkeypatch.setattr(mc, "simulate", recording_simulate)
    with pytest.raises(ValueError, match="cooling integrator"):
        mc.tail_cost_to_go(mc.build_system(p), p, plant, np.full(mc.NX, 20.0),
                           np.zeros(mc.NZ), 35.0, inp, sp, sup, ctx,
                           pi_integral_end=0.2)
    mc.tail_cost_to_go(mc.build_system(p), p, plant, np.full(mc.NX, 20.0),
                       np.zeros(mc.NZ), 35.0, inp, sp, sup, ctx,
                       pi_integral_end=0.2, pi_cool_integral_end=0.3,
                       cooling_mode_end=True)
    assert seen[-1]["pi_cool_integral0"] == pytest.approx(0.3)
    assert bool(seen[-1]["cooling_mode0"]) is True


def test_evaluate_plan_adds_ventilation_power_to_fcu_power(monkeypatch):
    monkeypatch.setattr(mc, "simulate", lambda *args, **kwargs: {"Pfan": np.array([7.0])})
    monkeypatch.setattr(mc, "plan_terms", lambda *args, **kwargs: {})
    fan = {"qv_a": 0.0, "qv_b": 60.0, "power_w": 100.0}
    res, _ = mc.evaluate_plan(None, None, {}, None, None,
                               {"T_o": np.array([5.0]), "S": np.array([0.0]),
                                "I": np.array([0.0]), "Qv": np.array([60.0])},
                               np.array([[21.0]]), np.array([35.0]),
                               {"fan": fan}, fan_pct=np.array([50.0]))
    # FCU 7 W + ventilation 100*(0.5^3)+2 W = 14.5 W.
    assert res["Pfan"][0] == pytest.approx(21.5)


def test_source_fit_keeps_monotone_concave_power_without_linear_fallback():
    data, _cq, _cs, _cp = _source_data()
    u = data["actuator_meas"]
    # This response is concave and positive but decreases at the far endpoint;
    # the constrained fit must retain curvature while remaining monotone.
    data["Psrc"] = 9000.0 * u - 9000.0 * u * u
    plant, info = rb.fit_source_model(data, {"UA": [80.0], "q_max": 12000.0})
    assert info["available"] is True
    c0, c1 = plant["source_p"]
    assert c1 < 0.0
    grid = np.linspace(0.0, 1.0, 101)
    values = c0 * grid + c1 * grid * grid
    assert np.all(values >= -1.0e-6)
    assert np.all(np.diff(values) >= -1.0e-6)


def test_source_off_gate_is_inferred_and_freezes_identified_off_event():
    data, _cq, _cs, _cp = _source_data()
    zero = data["actuator_meas"] == 0.0
    data["Qrad"][zero] = 0.0
    data["Psrc"][zero] = 0.0
    data["Tw_end"][zero] = data["Tw_start"][zero]
    plant, info = rb.fit_source_model(data, {"UA": [80.0], "q_max": 12000.0})
    assert plant["source_off_gate"] is True
    assert info["off_rows"] == int(zero.sum())

    sim_plant, inp, sp, sup, actuator = _simulation_case([0.0, 0.0])
    sim_plant["source_off_gate"] = True
    res = mc.simulate(mc.build_system(mc.default_params()), mc.default_params(), sim_plant,
                      np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp, sp, sup,
                      actuator=actuator)
    np.testing.assert_array_equal(res["Q"], np.zeros_like(res["Q"]))
    np.testing.assert_array_equal(res["P"], np.zeros_like(res["P"]))
    assert res["Tw_end"] == pytest.approx(25.0)
