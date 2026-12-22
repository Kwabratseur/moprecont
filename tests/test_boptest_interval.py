"""FMU-free checks for interval alignment in the BOPTEST identification harness."""
import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.run_boptest import run_identification  # noqa: E402
from bench import run_boptest as rb  # noqa: E402
from bench.boptest_env import BoptestEnv  # noqa: E402


class _OneStepEnv:
    spec = {"zones": ["z"]}

    def reset(self, start_time, period_s):
        self.t = float(start_time)
        self.period_s = float(period_s)
        self.done = False

    def _obs(self):
        n = len(self.spec["zones"])
        return {"time": self.t, "temp": np.full(n, 10.0 + self.t / 900.0),
                "q_energy": 999.0, "qrad": np.full(n, 999.0), "t_sup": 33.0,
                "t_set": np.linspace(20.0, 21.0, n)}

    def step(self, action):
        self.action = action
        self.t += 900.0
        self.done = True
        obs = self._obs()
        n = len(self.spec["zones"])
        obs["interval"] = {"q_energy": 1234.0, "qrad": np.full(n, 567.0),
                           "temp": np.full(n, 10.5)}
        return obs, 0.0, True, False, {}

    def close(self):
        pass


def test_grouped_water_observation_is_mass_weighted_and_separates_boiler():
    env = object.__new__(BoptestEnv)
    env.spec = {"water_groups": [
        {"temp": ["t1", "t2"], "mass": ["m1", "m2"], "zone": True},
        {"temp": ["t3"], "mass": ["m3"], "zone": False},
    ]}
    values = {"t1": 293.15, "t2": 303.15, "m1": 1.0, "m2": 3.0,
              "t3": 313.15, "m3": 2.0}
    env._get = lambda name: (values[name] if isinstance(name, str)
                             else np.array([values[item] for item in name], float))
    zone, total, mass = env._water_observation()
    assert zone.tolist() == [pytest.approx(27.5)]
    assert total[0] == pytest.approx((27.5 * 4.0 + 40.0 * 2.0) / 6.0)
    assert mass.tolist() == [6.0]


def test_direct_source_fit_is_explicit_for_compressor_not_boiler_pump():
    from bench.boptest_env import TESTCASES
    assert TESTCASES["bestest_hydronic_heat_pump"]["inputs"]["actuator"]["direct_source"] is True
    assert not TESTCASES["bestest_hydronic"]["inputs"]["actuator"].get("direct_source", False)
    assert TESTCASES["bestest_air"]["fan_only"] is True
    assert not TESTCASES["bestest_hydronic"].get("fan_only", False)


def test_hydronic_channels_separate_emitter_heat_source_heat_and_gas_input():
    from bench.boptest_env import TESTCASES
    spec = copy.deepcopy(TESTCASES["bestest_hydronic"])
    spec["inputs"] = {"actuator": None, "supply": "oveTSetSup"}
    spec["t_sup"] = "reaTRoo_y"  # keep measured water/room temperature distinct in this test
    values = {
        "reaTRoo_y": 293.15,
        "weaSta_reaWeaTDryBul_y": 283.15,
        "oveTSetHea_y": 294.15,
        "oveTSetSup_y": 311.15,
        "mod.rad.Q_flow": -1234.0,
        "mod.hea.Q_flow": 1800.0,
        "reaQHea_y": 2000.0,
        "reaPPum_y": 12.0,
    }
    for i in range(1, 6):
        values[f"mod.rad.vol[{i}].T"] = 303.15
        values[f"mod.rad.vol[{i}].dynBal.m"] = 5.0

    def get(name):
        if isinstance(name, list):
            return np.array([get(item) for item in name], float)
        return values.get(name, 0.0)

    env = object.__new__(BoptestEnv)
    env.spec = spec
    env.t = 0.0
    env.vr = {"oveTSetSup_y": 1}
    env._get = get
    obs = env._obs()
    # The heat port is negative for heat delivered to the room; gas input and
    # heater-to-water heat remain separate physical channels.
    assert obs["qrad"].tolist() == [1234.0]
    assert obs["q_heat"].tolist() == [1234.0]
    assert obs["source_heat"] == 1800.0
    assert obs["q_energy"] == 2000.0
    assert obs["t_sup"] == pytest.approx(20.0)


def test_schedule_control_and_comfort_rows_are_adjacent_not_step_shifted():
    control, comfort = rb._schedule_forecast_indices(8, 3, 20, "schedule")
    assert control.tolist() == [8, 9, 10]
    assert comfort.tolist() == [9, 10, 11]
    with pytest.raises(ValueError, match="comfort"):
        rb._schedule_forecast_indices(8, 3, 11, "schedule")


def test_control_schedule_repeats_actuation_and_scores_only_interval_endpoints():
    starts, ends, weights = rb._control_schedule_forecast_indices(8, 8, 30, 4, "schedule")
    assert starts.tolist() == [8, 8, 8, 8, 12, 12, 12, 12]
    assert ends.tolist() == [12, 12, 12, 12, 16, 16, 16, 16]
    assert weights.tolist() == [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0]
    with pytest.raises(ValueError, match="whole control intervals"):
        rb._control_schedule_forecast_indices(8, 7, 30, 4, "schedule")
    with pytest.raises(ValueError, match="exceeds"):
        rb._control_schedule_forecast_indices(8, 8, 15, 4, "schedule")


def test_identification_rows_describe_the_same_interval_transition():
    weather = [{"t_out": 5.0, "solar": 100.0, "internal": [200.0]},
               {"t_out": 6.0, "solar": 101.0, "internal": [201.0]}]
    d = run_identification(_OneStepEnv(), weather, 0.0, 1.0 / 96.0, 900.0, 1,
                           (20.0,), lumped=True, cooldown_h=0.0)
    assert d["Tz"][0, 0] == 10.0       # start state, not the post-step 11.0
    assert d["T_o"][0] == 5.0          # weather at interval start
    assert d["Qsrc"][0] == 1234.0      # interval average, not raw endpoint 999
    assert d["Qrad"][0, 0] == 1234.0
    assert d["t_sup"][0] == 33.0       # measured supply, not the requested setpoint


def test_identification_records_every_controlled_zone_setpoint():
    env = _OneStepEnv()
    env.spec = {"zones": ["z1", "z2"],
                "inputs": {"setpoints": ["sp1", "sp2"], "supply": "sup"}}
    weather = [{"t_out": 5.0, "solar": 100.0, "internal": [200.0]},
               {"t_out": 6.0, "solar": 101.0, "internal": [201.0]}]
    d = run_identification(env, weather, 0.0, 1.0 / 96.0, 900.0, 2,
                           (20.0, 21.0), lumped=False, cooldown_h=0.0)
    assert d["sp"].shape == (1, 2)
    assert d["sp"][0].tolist() == [20.0, 21.0]
    assert env.action["setpoints"] == [20.0, 21.0]


@pytest.mark.parametrize(
    ("override", "internal_control", "expected"),
    [(False, False, False), (True, True, False), (True, False, True)],
)
def test_identification_deployability_precedes_actuator_clearing(
        override, internal_control, expected):
    env = _OneStepEnv()
    env.spec = {
        "zones": ["z"],
        "internal_fcu_control": internal_control,
        "inputs": {
            "setpoints": ["sp"],
            "supply": "sup",
            "actuator": {"key": "pump", "kind": "continuous",
                         "override": override, "excite": True},
        },
    }
    weather = [{"t_out": 5.0, "solar": 100.0, "internal": [200.0]},
               {"t_out": 6.0, "solar": 101.0, "internal": [201.0]}]
    d = run_identification(env, weather, 0.0, 1.0 / 96.0, 900.0, 1,
                           (20.0,), lumped=True, cooldown_h=0.0)
    assert d["actuator_deployable"] is expected


def test_bench_estimator_uses_every_substep():
    p, _plant = rb.build_house(1, False, None, 25.0, 1995)
    est = rb.mc.Estimator(p)
    est.init(np.array([20.0]))
    calls = []
    original = est.step
    def recording_step(*args):
        calls.append(args)
        return original(*args)
    est.step = recording_step
    sample = {
        "start": {"t_out": 5.0, "solar": 100.0, "internal": np.array([200.0])},
        "end": {"t_out": 5.0, "solar": 100.0, "internal": np.array([200.0]),
                "temp": np.array([20.1])},
        "interval": {"qrad": np.array([1000.0]), "q_energy": 1000.0},
    }
    rb.advance_bench_estimator(est, [sample, sample], p)
    assert len(calls) == 2
    assert calls[0][2].shape == (rb.mc.NZ,)
    assert calls[0][3].shape == (rb.mc.NZ,)


def test_fine_fmu_samples_are_aggregated_to_the_estimator_grid():
    p, _plant = rb.build_house(1, False, None, 25.0, 1995)
    samples = []
    for k in range(15):
        start, end = k * 60.0, (k + 1) * 60.0
        samples.append({
            "start": {"time": start},
            "end": {"time": end, "temp": np.array([20.0 + 0.01 * (k + 1)])},
            "interval": {"start_time": start, "end_time": end, "dt_s": 60.0,
                         "qrad": np.array([1000.0 + k]), "q_energy": 1000.0 + k,
                         "t_out": 5.0 + k + 0.5, "solar": 100.0 + k + 0.5,
                         "internal": np.array([200.0 + k + 0.5])},
        })
    groups = rb._estimator_groups(samples, 900.0)
    assert len(groups) == 1
    assert groups[0]["interval"]["dt_s"] == 900.0
    assert groups[0]["interval"]["qrad"][0] == 1007.0
    assert groups[0]["interval"]["t_out"] == 12.5

    est = rb.mc.Estimator(p)
    est.init(np.array([20.0]))
    calls = []
    est.step = lambda *args: calls.append(args)
    rb.advance_bench_estimator(est, samples, p)
    assert len(calls) == 1
    assert calls[0][2].shape == (rb.mc.NZ,)


def _timed_sample(start, end):
    return {"start": {"time": start},
            "end": {"time": end, "temp": np.array([20.0])},
            "interval": {"start_time": start, "end_time": end, "dt_s": end - start,
                         "qrad": np.array([0.0]), "q_energy": 0.0,
                         "t_out": 5.0, "solar": 0.0, "internal": np.array([0.0])}}


def test_estimator_groups_reject_crossing_and_partial_intervals():
    with pytest.raises(ValueError, match="crosses"):
        rb._estimator_groups([_timed_sample(0.0, 70.0), _timed_sample(70.0, 910.0)], 900.0)
    with pytest.raises(ValueError, match="incomplete"):
        rb._estimator_groups([_timed_sample(0.0, 450.0)], 900.0)


def test_storage_plant_uses_fmu_water_mass_and_temperature():
    plant = {"storage_ua": 2.0}
    out = rb._storage_plant(plant, {"water_mass": np.array([5.0, 5.0]),
                                    "water": np.array([30.0, 40.0])})
    assert out["storage_c"] == 10.0 * 4186.0
    assert out["storage_T0"] == 35.0
    assert out["storage_ua"] == 2.0
    assert "storage_c" not in plant


def test_water_emitter_fit_recovers_physical_ua():
    rb.build_house(1, False, None, 25.0, 1995)
    n = 30
    data = {"Tw": np.full((n, 1), 35.0), "Tz_interval": np.full((n, 1), 20.0),
            "Qrad": np.full((n, 1), 1800.0)}  # UA = 1800 / 15 = 120 W/K
    out, info = rb.fit_water_emitter(data, {"UA": [50.0]})
    assert info["available"] is True
    assert out["UA"][0] == pytest.approx(120.0)
    assert out["_water_emitter_fit"] is True


def test_water_stooklijn_fit_uses_measured_water_temperature():
    n = 30
    sup = np.linspace(5.0, 45.0, n)
    data = {"Tw": 17.0 + 0.45 * sup, "sup_sp": sup, "T_o": np.full(n, 5.0)}
    out, info = rb.fit_water_stooklijn(data, {"stooklijn": [0.0, 1.0, 0.0]})
    assert info["available"] is True
    assert out["stooklijn"][1] == pytest.approx(0.45)
    assert out["stooklijn"][2] == 0.0
    assert out["_water_stooklijn_fit"] is True


def test_stooklijn_constant_supply_keeps_unit_slope():
    n = 30
    sup = np.full(n, 35.0)
    t_out = np.linspace(0.0, 10.0, n)
    data = {"Tw": 45.0 - 0.5 * t_out, "sup_sp": sup, "T_o": t_out,
            "actuator_meas": np.ones(n), "w": np.ones(n)}
    out, info = rb.fit_water_stooklijn(data, {"stooklijn": [0.0, 1.0, 0.0]})
    assert info["available"] is True
    assert out["stooklijn"] == pytest.approx([10.0, 1.0, -0.5])


def test_json_safe_handles_numpy_arrays_and_booleans():
    assert rb._json_safe({"a": np.array([1.0, np.nan]), "b": np.bool_(False)}) == {
        "a": [1.0, None], "b": False}


def test_supply_temperature_fallback_supports_multiple_zones():
    rb.build_house(2, True, None, 50.0, 2010)
    try:
        n = 30
        data = {"Tw": np.full((n, 1), np.nan), "t_sup": np.full(n, 35.0),
                "Tz_interval": np.full((n, 2), 20.0),
                "Qrad": np.full((n, 2), 1800.0), "actuator_meas": np.ones(n)}
        out, info = rb.fit_water_emitter(data, {"UA": [50.0, 50.0]})
        assert info["available"] is True
        assert out["UA"] == pytest.approx([120.0, 120.0])
    finally:
        rb.build_house(1, False, None, 25.0, 1995)


def test_stooklijn_fit_can_use_measured_supply_without_water_state():
    n = 30
    sup = np.linspace(5.0, 45.0, n)
    data = {"Tw": np.full(n, np.nan), "t_sup": 17.0 + 0.45 * sup,
            "sup_sp": sup, "T_o": np.full(n, 5.0), "actuator_meas": np.ones(n)}
    out, info = rb.fit_water_stooklijn(data, {"stooklijn": [0.0, 1.0, 0.0]})
    assert info["available"] is True
    assert out["stooklijn"][1] == pytest.approx(0.45)
    assert out["stooklijn"][2] == 0.0


def test_emitter_fit_rejects_out_of_bounds_regression():
    rb.build_house(1, False, None, 25.0, 1995)
    n = 30
    q = np.linspace(100.0, 20000.0, n)
    data = {"Tw": np.full(n, 35.0), "Tz_interval": np.full((n, 1), 20.0),
            "Qrad": q[:, None], "actuator_meas": np.ones(n)}
    out, info = rb.fit_water_emitter(data, {"UA": [50.0]})
    assert info["available"] is False
    assert out["UA"] == [50.0]
    assert "_water_emitter_fit" not in out


def test_stooklijn_fit_rejects_poorly_explained_variation():
    n = 30
    sup = np.linspace(5.0, 45.0, n)
    data = {"Tw": 20.0 + 0.2 * sup + 10.0 * ((-1.0) ** np.arange(n)),
            "sup_sp": sup, "T_o": np.full(n, 5.0), "actuator_meas": np.ones(n)}
    out, info = rb.fit_water_stooklijn(data, {"stooklijn": [0.0, 1.0, 0.0]})
    assert info["available"] is False
    assert "_water_stooklijn_fit" not in out


def test_internal_gains_use_fmu_floor_area_and_sensible_components():
    env = object.__new__(BoptestEnv)
    env.spec = {"internal": ["radiant_w_m2", "convective_w_m2"],
                "internal_scale": "floor_area"}
    values = {"radiant_w_m2": 11.505, "convective_w_m2": 8.736666666666668,
              "floor_area": 48.0}
    env._get = lambda names: (np.array([values[n] for n in names])
                              if isinstance(names, list) else values[names])
    # Occupied Case600/900: (radiant + convective) W/m² × 48 m² = 971.6 W.
    assert env._internal_gains(1)[0] == pytest.approx(971.6)


def test_native_overwrites_activate_and_release_without_changing_units():
    class FakeFmu:
        def __init__(self):
            self.calls = []
        def setReal(self, refs, values):
            self.calls.append((list(refs), list(values)))
    env = object.__new__(BoptestEnv)
    env.vr = {"probe_activate": 10, "probe_u": 11}
    env.fmu = FakeFmu()
    env._apply_overwrites({"probe": 296.15})
    env._apply_overwrites({"probe": None})
    assert env.fmu.calls == [([10], [1.0]), ([11], [296.15]),
                             ([10], [0.0])]


@pytest.mark.parametrize("override", [False, True])
def test_pump_actuator_convention(monkeypatch, override):
    p, plant = rb.build_house(1, False, None, 25.0, 1995)
    n = 20
    weather = [{"t_out": 5.0, "solar": 0.0, "internal": [0.0], "Qv": 60.0,
                "t_set_cool": 24.0, "t_set_cool_raw": 24.0} for _ in range(n)]
    schedule = np.full((n, 1), 21.0)

    class Env:
        spec = {"zones": ["z"], "inputs": {
            "setpoints": ["sp"], "supply": "sup",
            "actuator": {"key": "pump", "kind": "continuous", "override": override}}}

        def __init__(self):
            self.t = 0.0
            self.last_samples = []
            self.actions = []

        def reset(self, start_time, period_s):
            self.t = float(start_time)
            self.last_samples = []

        def _obs(self):
            return {"time": self.t, "temp": np.array([20.0]), "t_sup": 20.0,
                    "actuator": 0.5, "water": np.array([]), "water_mass": np.array([]),
                    "qrad": np.array([0.0]), "q_energy": 0.0, "t_set": np.array([21.0])}

        def supply_limits(self):
            # Non-default limits make an actuator-independent fallback visible.
            return (25.0, 45.0)

        def price_average(self, t, dt):
            return 0.3

        def price_at(self, t):
            return 0.3

        def step(self, action):
            self.actions.append(action)
            self.t += 900.0
            obs = self._obs()
            obs["interval"] = {"p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0,
                               "q_energy": 0.0, "q_heat": np.array([0.0]),
                               "q_cool": np.array([0.0]), "p_heat": 0.0,
                               "p_cool": 0.0, "price": 0.3, "dt_s": 900.0}
            return obs, 0.0, True, False, {}

        def kpis(self):
            return {}

        def close(self):
            pass

    captured = {}

    def fake_optimise(sys, p_arg, plant_arg, x0, d0, inp, sp, sup, ctx, *args, **kwargs):
        captured["inp"] = inp
        captured["ctx"] = ctx
        captured["kwargs"] = kwargs
        captured["sup"] = np.asarray(sup, float).copy()
        n_h = len(sup)
        res = {"T": np.full((n_h + 1, rb.mc.NX), 20.0),
               "Q": np.zeros((n_h, rb.mc.NC)), "P": np.zeros(n_h),
               "Tw": np.full(n_h, 20.0)}
        return {"decisions": {"zoff": np.zeros(rb.mc.NC)},
                "shift_blocks": np.zeros(1), "sup": np.full(n_h, 38.0),
                "actuator": np.ones(n_h), "res": res, "base_res": res,
                "terminal": 0.0}

    monkeypatch.setattr(rb.mc, "optimise", fake_optimise)
    monkeypatch.setattr(rb, "advance_bench_estimator", lambda *args, **kwargs: None)
    env = Env()
    rb.run_mpc(env, weather, schedule, p, plant, 0.0, 1.0 / 96.0, 900.0,
               horizon_h=1.0, tail_h=1.0)
    # No future baseline flow is injected into the plant inputs.  An
    # overrideable pump is an explicit MPC decision; a non-override pump is
    # instead derived from each candidate supply by the optimiser.
    assert "actuator" not in captured["inp"]
    assert "actuator" not in captured["ctx"]["tail_inp"]
    assert captured["ctx"]["actuator_off_supply"] == 20.0
    assert captured["kwargs"]["sup_limits"] == (25.0, 45.0)
    assert captured["sup"].tolist() == [38.0] * 4
    assert captured["ctx"]["tail_sup"].tolist() == [38.0] * 4
    if override:
        assert captured["ctx"]["actuator"]["base"].tolist() == [0.5] * 4
        assert captured["ctx"]["tail_actuator"].tolist() == [0.5] * 4
        assert env.actions[0]["pump"] == 1.0
    else:
        assert "actuator" not in captured["ctx"]
        assert "pump" not in env.actions[0]


def test_internal_fcu_control_leaves_fan_to_pi_and_uses_setpoint_decisions(monkeypatch):
    class StopAfterOptimise(Exception):
        pass

    class Env:
        spec = {"zones": ["z"], "fan_only": True, "internal_fcu_control": True,
                "inputs": {"setpoints": ["sp"], "supply": None,
                           "actuator": {"key": "fan", "kind": "continuous", "override": True}}}

        def reset(self, start_time, period_s):
            self.t = float(start_time)

        def _obs(self):
            return {"time": self.t, "temp": np.array([20.0]), "t_sup": 21.0,
                    "actuator": 1.0, "water": np.array([]), "water_mass": np.array([]),
                    "qrad": np.array([0.0]), "q_energy": 0.0, "t_set": np.array([21.0])}

        def supply_limits(self):
            return (20.0, 50.0)

        def price_average(self, t, dt):
            return 0.3

    captured = {}

    def fake_optimise(sys, p_arg, plant_arg, x0, d0, inp, sp, sup, ctx, *args, **kwargs):
        captured["ctx"] = ctx
        captured["kwargs"] = kwargs
        raise StopAfterOptimise

    monkeypatch.setattr(rb.mc, "optimise", fake_optimise)
    p, plant = rb.build_house(1, False, None, 25.0, 1995)
    weather = [{"t_out": 5.0, "solar": 0.0, "internal": [0.0], "Qv": 60.0,
                "t_set_cool": 24.0, "t_set_cool_raw": 24.0} for _ in range(20)]
    schedule = np.full((20, 1), 21.0)
    with pytest.raises(StopAfterOptimise):
        rb.run_mpc(Env(), weather, schedule, p, plant, 0.0, 1.0 / 96.0, 900.0,
                   horizon_h=1.0, tail_h=1.0)
    # No independent fan trajectory is sent to the optimiser or FMU.  The
    # normal setpoint ranges remain available because the PI owns the fan.
    assert "actuator" not in captured["ctx"]
    assert "tail_actuator" not in captured["ctx"]
    assert not {"shift_set", "zone_offsets", "sup_delta"}.intersection(captured["kwargs"])


def test_mpc_grid_rejects_partial_control_horizon_before_scan():
    assert rb._mpc_grid_sizes(3600.0, 36.0, 24.0) == (144, 96, 4)
    with pytest.raises(ValueError, match="whole .*control intervals"):
        rb._mpc_grid_sizes(4500.0, 36.0, 24.0)
    with pytest.raises(ValueError, match="whole multiples"):
        rb._mpc_grid_sizes(900.0, 1.1, 1.0)


def test_control_band_uses_endpoint_kpi_when_start_and_end_bands_are_disjoint():
    lower, upper = rb._control_band_intersection(np.array([[22.0]]), np.array([[17.0]]))
    # The start band is not scored by BoptestEnv; a night setback must remain
    # feasible instead of raising an empty-intersection error.
    assert lower.tolist() == [[16.0]]
    assert upper.tolist() == [[20.0]]
    lower, upper = rb._control_band_intersection(np.array([[21.0]]), np.array([[20.0]]))
    assert lower.tolist() == [[20.0]]
    assert upper.tolist() == [[23.0]]


def test_common_setpoint_command_preserves_planned_mean_and_zone_bands():
    sp = np.array([20.0, 22.0])
    lower = np.array([19.0, 21.0])
    upper = np.array([23.0, 25.0])
    out = rb._common_setpoint_command(sp, 21.5, lower, upper)
    assert np.mean(out) == pytest.approx(21.5)
    assert np.all(out >= lower) and np.all(out <= upper)
    assert out[1] - out[0] == pytest.approx(sp[1] - sp[0])
    with pytest.raises(ValueError, match="outside the feasible"):
        rb._common_setpoint_command(sp, 30.0, lower, upper)


def test_safe_band_history_requires_a_real_one_hour_prediction():
    rb.build_house(1, False, None, 25.0, 1995)
    try:
        predicted = np.zeros((10, rb.mc.NX))
        predicted[:, 0] = np.arange(10)
        history = [{"origin": 0.0, "T": predicted, "apply_all": False}]
        obs = {"temp": np.array([4.0])}
        assert rb._safe_band_prediction_error(history, obs, 1800.0) is None
        error = rb._safe_band_prediction_error(history, obs, 3600.0)
        # Row four is the one-hour prediction; row eight would be two hours.
        assert error.tolist() == [(4.0 - 4.0) ** 2]
        hourly = {}
        rb._update_safe_band_history(hourly, np.array([4.0]), 3600.0)
        rb._update_safe_band_history(hourly, np.array([0.0]), 7200.0)
        assert len(hourly) == 2
        rb._update_safe_band_history(hourly, np.array([1.0]), 50 * 3600.0)
        assert all(key * 3600.0 >= 2 * 3600.0 for key in hourly)
    finally:
        rb.build_house(1, False, None, 25.0, 1995)


class _LongStepEnv:
    spec = {"zones": ["z"], "inputs": {"setpoints": ["sp"], "supply": "sup"}}

    def __init__(self, step_s, period_s):
        self.step_s = float(step_s)
        self.period_s = float(period_s)
        self.actions = []
        self.last_samples = []

    def reset(self, start_time, period_s):
        self.t = float(start_time)
        self.end = self.t + float(period_s)
        self.last_samples = []

    def _obs(self):
        return {"time": self.t, "temp": np.array([self.t / 900.0]), "t_sup": 38.0,
                "actuator": 1.0, "water": np.array([]), "water_mass": np.array([]),
                "qrad": np.array([0.0]), "q_energy": 0.0, "t_set": np.array([21.0])}

    def supply_limits(self):
        return (20.0, 50.0)

    def price_average(self, t, dt):
        return 0.3

    def price_at(self, t):
        return 0.3

    def step(self, action):
        self.actions.append(action)
        dt = min(self.step_s, self.end - self.t)
        self.t += dt
        self.last_samples = []
        obs = self._obs()
        obs["interval"] = {"p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0,
                           "q_energy": 0.0, "q_heat": np.array([0.0]),
                           "q_cool": np.array([0.0]), "p_heat": 0.0,
                           "p_cool": 0.0, "price": 0.3, "dt_s": dt}
        return obs, 0.0, self.t >= self.end, dt < self.step_s, {}

    def kpis(self):
        return {}

    def close(self):
        pass


def _long_step_optimise(captured, planned_sp=23.0):
    def fake(sys, p_arg, plant_arg, x0, d0, inp, sp, sup, ctx, *args, **kwargs):
        captured.append(kwargs)
        n_h = len(sup)
        temp = np.zeros((n_h + 1, rb.mc.NX))
        temp[:, 0] = np.arange(n_h + 1)
        res = {"T": temp, "Q": np.zeros((n_h, rb.mc.NC)), "P": np.zeros(n_h),
               "Tw": np.full(n_h, 20.0)}
        return {"decisions": {"zoff": np.zeros(rb.mc.NC)},
                "shift_blocks": np.zeros(1), "sup": np.full(n_h, 38.0),
                "actuator": np.ones(n_h), "sp": np.full((n_h, rb.mc.NC), planned_sp),
                "res": res, "base_res": res, "terminal": 0.0}
    return fake


def _long_step_inputs(period_s):
    weather = [{"t_out": 5.0, "solar": 0.0, "internal": [0.0], "Qv": 60.0,
                "t_set_cool": 24.0, "t_set_cool_raw": 24.0} for _ in range(400)]
    schedule = np.full((400, 1), 21.0)
    return weather, schedule


def test_long_control_step_uses_covering_block_and_planned_setpoint(monkeypatch):
    p, plant = rb.build_house(1, False, None, 25.0, 1995)
    weather, schedule = _long_step_inputs(10800.0)
    captured = []
    monkeypatch.setattr(rb.mc, "optimise", _long_step_optimise(captured))
    monkeypatch.setattr(rb, "advance_bench_estimator", lambda *args, **kwargs: None)
    env = _LongStepEnv(10800.0, 10800.0)
    _kpi, log, _opt = rb.run_mpc(env, weather, schedule, p, plant, 0.0, 10800.0 / 86400.0,
                                 10800.0, horizon_h=12.0, tail_h=6.0)
    assert captured[0]["block_h"] == 3
    assert env.actions[0]["setpoints"] == [23.0]
    assert log[0]["T_pred"][0] == pytest.approx(12.0)


def test_final_short_control_interval_uses_actual_prediction_row(monkeypatch):
    p, plant = rb.build_house(1, False, None, 25.0, 1995)
    weather, schedule = _long_step_inputs(4500.0)
    captured = []
    monkeypatch.setattr(rb.mc, "optimise", _long_step_optimise(captured))
    monkeypatch.setattr(rb, "advance_bench_estimator", lambda *args, **kwargs: None)
    env = _LongStepEnv(3600.0, 4500.0)
    _kpi, log, _opt = rb.run_mpc(env, weather, schedule, p, plant, 0.0, 4500.0 / 86400.0,
                                 3600.0, horizon_h=12.0, tail_h=6.0)
    assert len(log) == 2
    assert log[1]["t"] == pytest.approx(4500.0)
    # The second FMU interval is 900 s, so row 1—not nominal row 4—is correct.
    assert log[1]["T_pred"][0] == pytest.approx(1.0)


def test_mixed_water_topology_disables_storage_instead_of_averaging_tanks():
    env = object.__new__(BoptestEnv)
    env.spec = {"water_groups": [{"temp": ["t1"], "mass": ["m1"], "zone": True},
                                  {"temp": ["t2"], "mass": ["m2"], "zone": False}]}
    topology = env._water_topology()
    assert topology["supported_single_tank"] is False
    plant = {"UA": [50.0], "storage_c": 1234.0, "storage_T0": 50.0}
    out = rb._storage_plant(plant, {"water_topology": topology,
                                    "water_mass": np.array([2.0]),
                                    "water": np.array([40.0])})
    assert "storage_c" not in out and "storage_T0" not in out
    assert out["water_storage_unavailable"] is True

    env.spec = {"water_temp": ["t1", "t2"], "water_mass": ["m1", "m2"]}
    topology = env._water_topology()
    assert topology["supported_single_tank"] is True
    out = rb._storage_plant({"UA": [50.0]}, {"water_topology": topology,
                                             "water_mass": np.array([2.0, 3.0]),
                                             "water": np.array([40.0, 50.0]),
                                             "temp": np.array([20.0])})
    assert out["storage_c"] == pytest.approx(5.0 * 4186.0)
    assert out["storage_T0"] == pytest.approx(46.0)


def test_water_fit_mixed_topology_channel_gating():
    # Issue #55 P2: a mixed/multi-tank topology no longer blanket-disables the
    # emitter fit.  A single common supply (common_supply) may be broadcast to
    # the zones; independent tank temperatures without a common supply are
    # never averaged or mapped onto zones.  The fit itself no longer strips
    # storage (storage disabling stays with the caller's _disable_water_storage).
    rb.build_house(2, False, None, 25.0, 1995)   # NC = NZ = 2
    try:
        plant = {"UA": [50.0, 50.0], "storage_c": 1234.0}
        n = 60
        t_sup = 40.0 + 5.0 * np.sin(2 * np.pi * np.arange(n) / 24)
        tz = np.column_stack([20.0 + 0.5 * np.sin(2 * np.pi * np.arange(n) / 24),
                              21.0 + 0.5 * np.cos(2 * np.pi * np.arange(n) / 24)])
        # Q = UA * (T_water - T_zone) with a known UA of 40 W/K per zone.
        qrad = 40.0 * (t_sup[:, None] - tz)
        data = {"Tz_interval": tz, "Qrad": qrad, "t_sup": t_sup,
                "water_topology": {"supported_single_tank": False, "common_supply": True}}
        out, info = rb.fit_water_emitter(data, plant)
        assert info["available"] is True
        assert out.get("_water_emitter_fit") is True
        assert np.allclose(out["UA"], [40.0, 40.0])
        assert "storage_c" in out      # the fit no longer strips storage

        # Independent tank temperatures, no common supply, no t_sup: skipped.
        data2 = {"Tz_interval": tz, "Qrad": qrad,
                 "Tw": np.column_stack([np.full(n, 40.0), np.full(n, 55.0)]),
                 "water_topology": {"supported_single_tank": False, "common_supply": False}}
        out2, info2 = rb.fit_water_emitter(data2, plant)
        assert info2["available"] is False
        assert out2["UA"] == [50.0, 50.0]
        assert "storage_c" in out2

        # Same but with a single common supply temperature: broadcast allowed.
        data3 = dict(data2)
        data3["water_topology"] = {"supported_single_tank": False, "common_supply": True}
        data3["t_sup"] = t_sup
        out3, info3 = rb.fit_water_emitter(data3, plant)
        assert info3["available"] is True
    finally:
        rb.build_house(1, False, None, 25.0, 1995)


@pytest.mark.parametrize("override,policy,deployable", [
    (True, "explicit_override", True),
    (False, "supply_derived", False),
])
def test_actuator_measurement_provenance_is_not_invented(override, policy, deployable):
    env = _OneStepEnv()
    env.spec = {"zones": ["z"], "inputs": {
        "setpoints": ["sp"], "supply": "sup",
        "actuator": {"key": "pump", "kind": "continuous", "override": override,
                     "excite": True},
    }}
    weather = [{"t_out": 5.0, "solar": 100.0, "internal": [200.0]},
               {"t_out": 6.0, "solar": 101.0, "internal": [201.0]}]
    d = run_identification(env, weather, 0.0, 1.0 / 96.0, 900.0, 1,
                           (20.0,), lumped=True, cooldown_h=0.0)
    assert d["actuator_policy"] == policy
    assert d["actuator_deployable"] is deployable
    assert d["actuator_role"] == "pump_flow"
    assert np.isnan(d["actuator_meas"][0])


def test_env_partial_step_reports_actual_dt_truncation_and_schedule_endpoint():
    env = object.__new__(BoptestEnv)
    env.spec = {"zones": ["z"], "inputs": {"setpoints": ["sp"], "supply": None}}
    env.step_s = 3600.0
    env.integration_step_s = 900.0
    env.start_time = 0.0
    env.t = 0.0
    env.end = 4500.0
    env.n_steps = 0
    env._kpi = {}
    env.last_samples = []
    env.comfort_schedule = None
    env.price_average = lambda t, dt: 0.3

    class FakeFmu:
        def doStep(self, currentCommunicationPoint, communicationStepSize):
            return None

    env.fmu = FakeFmu()
    env._obs = lambda: {"time": env.t, "temp": np.array([20.0 + env.t / 900.0]),
                        "t_set": np.array([21.0]), "p_hp": 0.0, "p_pump": 0.0,
                        "p_ele": 0.0, "q_energy": 0.0, "qrad": np.array([0.0])}
    env._interval_observation = lambda before, after, dt: {
        "start_time": before["time"], "end_time": after["time"], "dt_s": dt,
        "p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0, "q_energy": 0.0,
        "q_heat": np.array([0.0]), "q_cool": np.array([0.0]),
        "p_heat": 0.0, "p_cool": 0.0, "price": 0.3,
    }
    cost_calls = []
    def fake_cost(obs, **kwargs):
        cost_calls.append(kwargs)
        return 0.0
    env._step_cost = fake_cost

    _obs, _reward, terminated, truncated, _info = env.step(None)
    assert not terminated and not truncated
    assert cost_calls[-1]["schedule_index"] == pytest.approx(4.0)
    _obs, _reward, terminated, truncated, _info = env.step(None)
    assert terminated and truncated
    assert _obs["interval"]["dt_s"] == pytest.approx(900.0)
    assert _obs["interval"]["start_time"] == pytest.approx(3600.0)
    assert _obs["interval"]["end_time"] == pytest.approx(4500.0)
    assert cost_calls[-1]["schedule_index"] == pytest.approx(5.0)


def test_safe_band_history_rejects_zone_shape_changes():
    history = {}
    rb._update_safe_band_history(history, np.array([1.0, 2.0]), 3600.0)
    result = rb._update_safe_band_history(history, np.array([3.0, 4.0]), 3660.0)
    assert result[0].tolist() == pytest.approx([2.0, 3.0])
    with pytest.raises(ValueError, match="dimension changed"):
        rb._update_safe_band_history(history, np.array(1.0), 3660.0)
    with pytest.raises(ValueError, match="dimension changed"):
        rb._update_safe_band_history(history, np.array([1.0, 2.0, 3.0]), 7200.0)
