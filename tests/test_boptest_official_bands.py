import json
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

import moprecont.core.mpc_core as mc  # noqa: E402
from bench import run_boptest as rb  # noqa: E402
from bench.boptest_env import BoptestEnv, zone_bindings  # noqa: E402
from bench.boptest_kpi import DEFAULT_YEAR_S, compute_comfort  # noqa: E402


_HOUSE = {"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0,
     "internal": 0.6, "solar": 0.6},
    {"id": "z2", "floor": 0, "envelope": 14.0, "emitter": 60.0,
     "internal": 0.6, "solar": 0.6},
    {"id": "passive", "floor": 0, "controlled": False, "envelope": 12.0,
     "emitter": 50.0, "internal": 0.0, "solar": 0.0},
], "attic": True}


@pytest.fixture(autouse=True)
def _configure_house():
    mc.configure(_HOUSE)


def _spec():
    # Official source order below is B, A, Hal, deliberately different from
    # the model order z1, z2, passive.
    return {
        "zones": ["z1", "z2", "passive"],
        "temp": ["roomA_y", "roomB_y", "roomH_y"],
        "inputs": {"setpoints": ["sp_a", "sp_b"]},
        "t_set": ["set_a", "set_b"],
        "uncontrolled_zones": [{"id": "passive", "controlled": False}],
    }


def _mapping():
    return {
        "AirZoneTemperature[B]": ["roomB_y"],
        "AirZoneTemperature[A]": ["roomA_y"],
        "AirZoneTemperature[Hal]": ["roomH_y"],
    }


def _write_resources(root, mapping=None, csv_text=None):
    resources = root / "resources"
    resources.mkdir(parents=True)
    (resources / "kpis.json").write_text(
        json.dumps(mapping or _mapping()), encoding="utf-8"
    )
    (resources / "categories.json").write_text(json.dumps({"setpoints": {
        "LowerSetp": {"Unit": "degC"}, "UpperSetp": {"Unit": "degC"}
    }}), encoding="utf-8")
    (resources / "setpoints.csv").write_text(csv_text or (
        "time,LowerSetp[B],UpperSetp[B],LowerSetp[A],UpperSetp[A],"
        "LowerSetp[Hal],UpperSetp[Hal]\n"
        "0,20,25,21,24,19,30\n"
        "1000,20,25,21,24,19,30\n"
        "2000,20,25,21,24,19,30\n"
        "3000,20,25,21,24,19,30\n"
        "4000,20,25,21,24,19,30\n"
    ), encoding="utf-8")
    return resources


def _env(tmp_path, spec=None, mapping=None, csv_text=None):
    root = tmp_path / "fmu"
    _write_resources(root, mapping=mapping, csv_text=csv_text)
    env = object.__new__(BoptestEnv)
    env.testcase = "synthetic"
    env.spec = dict(_spec() if spec is None else spec)
    env._zone_bindings = zone_bindings(env.spec)
    env._init_official_kpi(str(root))
    return env


def _score_map():
    return {
        "signals": ("roomB_y", "roomA_y", "roomH_y"),
        "model_zone_indices": (1, 0, 2),
        "error_zone_indices": (0, 1, 2),
    }


def test_official_score_map_uses_exact_signal_order_and_passive_zone(tmp_path):
    env = _env(tmp_path)
    rb.build_house(2, False, None, [25.0, 25.0], 1995,
                   extra_zones=_HOUSE["zones"][2:], zone_ids=["z1", "z2"])
    fields = rb._official_band_fields(
        env, np.array([0, 1]), np.array([1, 2]), 1000.0, year_start=0.0
    )
    assert fields["score_map"]["model_zone_indices"] == (1, 0, 2)
    assert fields["score_map"]["controlled"] == (True, True, False)
    assert fields["score_map"]["error_zone_indices"] == (0, 1, 2)
    assert fields["score_lower"].shape == (2, 3)
    assert fields["lower"].shape == (2, 2)
    assert fields["control_lower"].shape == (2, 2)
    # Official order is B, A, Hal; controlled model order is A, B.
    assert fields["score_lower"][0].tolist() == pytest.approx([20.0, 21.0, 19.0])
    assert fields["lower"][0].tolist() == pytest.approx([21.0, 20.0])
    # Active setpoint lookup also follows the declared setpoint channel, not
    # the official source or temperature array position.
    assert env._official_active_setpoint_indices == {"B": 1, "A": 0}


def test_official_score_band_grid_can_be_per_model_row(tmp_path):
    spec = {
        "zones": ["z1"], "temp": ["temp_x"],
        "inputs": {"setpoints": ["sp_x"]}, "t_set": ["set_x"],
    }
    mapping = {"AirZoneTemperature[1]": ["temp_x"]}
    csv = (
        "time,LowerSetp[1],UpperSetp[1]\n"
        "0,20,25\n900,21,26\n1800,22,27\n"
        "2700,23,28\n3600,24,29\n"
    )
    env = _env(tmp_path, spec=spec, mapping=mapping, csv_text=csv)
    fields = rb._official_band_fields(
        env, np.zeros(4, dtype=int), np.full(4, 4, dtype=int), 0.0,
        year_start=0.0, model_zone_ids=["z1"],
        score_end_s_idx=np.array([1, 2, 3, 4]),
    )
    # The held command still uses the block-end band, while the physical
    # score/guard view uses each row's own right endpoint.
    assert fields["score_lower"][:, 0].tolist() == pytest.approx([21.0, 22.0, 23.0, 24.0])
    assert fields["score_upper"][:, 0].tolist() == pytest.approx([26.0, 27.0, 28.0, 29.0])
    assert fields["lower"][:, 0].tolist() == pytest.approx([24.0, 24.0, 24.0, 24.0])


def test_official_initialization_fails_closed_when_controlled_zone_is_missing(tmp_path):
    mapping = {
        "AirZoneTemperature[B]": ["roomB_y"],
        "AirZoneTemperature[Hal]": ["roomH_y"],
    }
    csv = (
        "time,LowerSetp[B],UpperSetp[B],LowerSetp[Hal],UpperSetp[Hal]\n"
        "0,20,25,19,30\n1000,20,25,19,30\n"
    )
    with pytest.raises(ValueError, match="do not cover controlled zones"):
        _env(tmp_path, mapping=mapping, csv_text=csv)


def test_plan_terms_official_score_matches_compute_comfort_and_keeps_tracking(tmp_path):
    env = _env(tmp_path)
    n = 4
    time_s = np.arange(n + 1, dtype=float) * mc.DT
    # Rows are initial + four 900 s endpoints.  Model columns are z1, z2, passive.
    temperatures = np.array([
        [20.0, 20.0, 20.0],
        [20.5, 22.0, 18.0],
        [21.5, 23.0, 20.0],
        [19.0, 24.0, 21.0],
        [22.0, 25.0, 22.0],
    ])
    score_lower = np.tile(np.array([20.0, 21.0, 19.0]), (n, 1))
    score_upper = np.tile(np.array([25.0, 24.0, 30.0]), (n, 1))
    pref = np.full((n, 2), 21.5)
    warm = np.full((n, 2), 24.5)
    ctx = {
        "pref": pref, "warm": warm,
        "lower": np.full((n, 2), 20.0), "upper": np.full((n, 2), 25.0),
        "price_eff": np.zeros(n), "comfort_weight": np.ones(n),
        "score_map": _score_map(), "score_lower": score_lower,
        "score_upper": score_upper,
    }
    res = {"T": temperatures, "P": np.zeros(n), "Q": np.zeros((n, 2))}
    weights = dict(mc.DEFAULT_WEIGHTS, w_under=1.0, w_over=1.0,
                   w_track=0.0, w_warm=0.0)
    terms = mc.plan_terms(res, ctx, weights)
    signals = {
        "roomB_y": temperatures[:, 1],
        "roomA_y": temperatures[:, 0],
        "roomH_y": temperatures[:, 2],
    }
    official = compute_comfort(
        env._official_case, signals, time_s=time_s, signal_unit="degC",
        gate_integration="endpoint",
    )
    assert terms["kh_onder"] == pytest.approx(official["kh_under"])
    assert terms["kh_boven"] == pytest.approx(official["kh_over"])
    # Tracking remains a controlled-zone term, not a per-official-signal term.
    expected_track = np.sum(np.maximum(pref - temperatures[1:, :2], 0.0)) * mc.DT / 3600.0
    expected_warm = np.sum(np.maximum(temperatures[1:, :2] - warm, 0.0)) * mc.DT / 3600.0
    assert terms["kh_voorkeur"] == pytest.approx(expected_track)
    assert terms["kh_warm"] == pytest.approx(expected_warm)


def test_safe_band_official_uses_own_history_without_inventing_passive_preference():
    n = 2
    ctx = {
        "pref": np.full((n, 2), 21.0),
        "lower": np.full((n, 2), 20.0),
        "control_lower": np.full((n, 2), 19.0),
        "tail_pref": np.full((1, 2), 22.0),
        "tail_lower": np.full((1, 2), 21.0),
        "score_map": _score_map(),
        "score_lower": np.full((n, 3), 20.0),
        "tail_score_lower": np.full((1, 3), 21.0),
    }
    errors = np.tile(np.array([0.16, 0.16, 4.0]), (8, 1))
    rmse = rb._apply_measured_safe_band(ctx, errors, min_samples=1, max_samples=8)
    assert rmse == pytest.approx([0.4, 0.4, 2.0])
    # Controlled official columns are narrowed; passive Hal keeps its raw band.
    assert np.all(ctx["score_lower"][:, :2] > 20.0)
    assert np.all(ctx["score_lower"][:, 2] == 20.0)
    assert np.all(ctx["tail_score_lower"][:, 2] == 21.0)
    assert np.all(ctx["lower"] > 20.0)
    assert np.all(ctx["control_lower"] > 19.0)


def test_rollout_official_score_context_preserves_signal_and_tail_shapes():
    score_map = _score_map()
    forecast = {
        "score_map": score_map,
        "score_lower": np.full((2, 3), 20.0), "score_upper": np.full((2, 3), 25.0),
        "tail_score_lower": np.full((1, 3), 21.0),
        "tail_score_upper": np.full((1, 3), 26.0),
        "sp_base": np.full((2, 2), 21.0), "sup_base": np.full(2, 40.0),
        "price_eff": np.zeros(2), "pref": np.full((2, 2), 21.0),
        "lower": np.full((2, 2), 20.0), "upper": np.full((2, 2), 24.0),
        "control_lower": np.full((2, 2), 20.0),
        "control_upper": np.full((2, 2), 24.0),
        "tail_pref": np.full((1, 2), 21.0), "tail_lower": np.full((1, 2), 20.0),
        "tail_upper": np.full((1, 2), 24.0), "tail_n": 1,
    }
    checked = mc._rollout_check_forecast(forecast, 2, 1, 0, 0)
    ctx = mc._rollout_build_ctx(checked, 2, 1)
    assert ctx["score_map"] is score_map
    assert ctx["score_lower"].shape == (2, 3)
    assert ctx["tail_score_lower"].shape == (1, 3)
    sim_inputs = mc._rollout_sim_inputs(checked, 2)
    assert not {"score_map", "score_lower", "score_upper",
                "tail_score_lower", "tail_score_upper"}.intersection(sim_inputs)
    with pytest.raises(ValueError, match="score_map"):
        mc._rollout_build_ctx({k: v for k, v in checked.items() if k != "score_map"}, 2, 1)


def test_official_forecast_uses_fixed_year_origin_and_endpoint_wrap(tmp_path):
    spec = {
        "zones": ["z1"], "temp": ["temp_x"],
        "inputs": {"setpoints": ["sp_x"]}, "t_set": ["set_x"],
    }
    mapping = {"AirZoneTemperature[1]": ["temp_x"]}
    csv = (
        "time,LowerSetp[1],UpperSetp[1]\n"
        "0,10,15\n900,30,35\n1800,50,55\n"
        f"{DEFAULT_YEAR_S - 900},20,25\n{DEFAULT_YEAR_S},40,45\n"
    )
    env = _env(tmp_path, spec=spec, mapping=mapping, csv_text=csv)
    fields = rb._official_band_fields(
        env, np.arange(4), np.arange(1, 5), DEFAULT_YEAR_S - 1800.0,
        year_start=0.0, model_zone_ids=["z1"],
    )
    # Endpoint times are year-900, exact year boundary, year+900 and year+1800.
    # The last two use one fixed-origin wrap to resource rows 900 and 1800.
    assert fields["score_lower"][:, 0].tolist() == pytest.approx([20.0, 40.0, 30.0, 50.0])


def test_make_mpc_forecast_official_fields_reach_rollout_context(tmp_path):
    csv = (
        "time,LowerSetp[B],UpperSetp[B],LowerSetp[A],UpperSetp[A],"
        "LowerSetp[Hal],UpperSetp[Hal]\n"
        + "".join(f"{t},20,25,21,24,19,30\n" for t in range(0, 10001, 1000))
    )
    env = _env(tmp_path, csv_text=csv)
    rb.build_house(2, False, None, [25.0, 25.0], 1995,
                   extra_zones=_HOUSE["zones"][2:], zone_ids=["z1", "z2"])
    env.price_average = lambda _t, _dt: 0.3
    weather = [
        {"t_out": 5.0, "solar": 0.0, "internal": [0.0], "Qv": 60.0,
         "t_set_cool": 24.0, "t_set_cool_raw": 24.0}
        for _ in range(20)
    ]
    schedule = np.full((20, 2), 21.0)
    forecast_fn = rb.make_mpc_forecast(
        env, weather, schedule, 1000.0, (20.0, 50.0), schedule, 4, 2, 1,
        official_comfort=True, official_year_start=0.0,
    )
    forecast = forecast_fn(0, {}, None)
    assert forecast["score_lower"].shape == (4, 3)
    assert forecast["tail_score_lower"].shape == (2, 3)
    assert forecast["score_map"]["model_zone_indices"] == (1, 0, 2)
    assert forecast["comfort_guard_all_rows"] is True
    assert forecast["tail_comfort_guard_all_rows"] is True
    # Policy forecasts retain the default official command/guard mode in the
    # production-only patch; only run_mpc opts into the split mode.
    assert "official_command" not in forecast
    assert "official_guard" not in forecast
    checked = mc._rollout_check_forecast(forecast, 4, 2, 0, 0)
    ctx = mc._rollout_build_ctx(checked, 4, 2)
    assert ctx["score_lower"].shape == (4, 3)
    assert ctx["tail_score_lower"].shape == (2, 3)
    assert ctx["comfort_guard_all_rows"] is True
    assert ctx["tail_comfort_guard_all_rows"] is True
    assert ctx["official_command"] is True
    assert ctx["official_guard"] is True
    sim_inputs = mc._rollout_sim_inputs(checked, 4)
    assert "comfort_guard_all_rows" not in sim_inputs
    assert "tail_comfort_guard_all_rows" not in sim_inputs


def test_action_delivery_excludes_interleaved_passive_zone():
    spec = {
        "zones": ["z1", "passive", "z2"],
        "temp": ["roomA_y", "roomH_y", "roomB_y"],
        "inputs": {"setpoints": ["sp_a", "sp_b"], "supply": None},
        "t_set": ["set_a", "set_b"],
        "uncontrolled_zones": [{"id": "passive", "controlled": False}],
    }
    env = object.__new__(BoptestEnv)
    env.spec = spec
    env._zone_bindings = zone_bindings(spec)
    env._official_accumulator = None
    env.step_s = env.integration_step_s = 3600.0
    env.t = env.start_time = 0.0
    env.end = 3600.0
    env.n_steps = 0
    env.last_samples = []
    env.vr = {name: name for name in
              ["sp_a_activate", "sp_a_u", "sp_b_activate", "sp_b_u"]}

    class FakeFmu:
        def __init__(self):
            self.calls = []

        def setReal(self, names, values):
            self.calls.append((list(names), list(values)))

        def doStep(self, currentCommunicationPoint, communicationStepSize):
            return None

    env.fmu = FakeFmu()
    env._obs = lambda: {"time": env.t, "temp": np.zeros(3), "t_set": np.zeros(2)}
    env._interval_observation = lambda _before, _after, _dt: {
        "p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0, "q_energy": 0.0, "price": 0.3,
    }
    env._sample_obs = lambda obs: obs
    env._step_cost = lambda *args, **kwargs: 0.0
    env.price_average = lambda _t, _dt: 0.3
    env.kpis = lambda: {}
    env.step({"setpoints": [22.0, 23.0], "supply": None})
    commands = {name[0]: values[0] for name, values in env.fmu.calls if name[0].endswith("_u")}
    assert commands == {"sp_a_u": pytest.approx(295.15), "sp_b_u": pytest.approx(296.15)}


def test_tail_guard_rejects_passive_official_violation(monkeypatch):
    tail_n = 2
    score_map = _score_map()
    ctx = {
        "terminal_comfort_guard": True,
        "score_map": score_map,
        "score_lower": np.full((tail_n, 3), 20.0),
        "score_upper": np.full((tail_n, 3), 25.0),
        "lower": np.full((tail_n, 2), 20.0),
        "upper": np.full((tail_n, 2), 25.0),
    }

    def fake_simulate(*args, **kwargs):
        T = np.full((tail_n + 1, mc.NX), 22.0)
        T[1:, 2] = 10.0  # passive room below its official 20 C lower band
        return {"T": T, "P": np.zeros(tail_n), "Q": np.zeros((tail_n, mc.NC))}

    monkeypatch.setattr(mc, "simulate", fake_simulate)
    result = mc.tail_cost_to_go(
        mc.build_system(mc.default_params()), mc.default_params(), dict(mc.DEFAULT_PLANT),
        np.zeros(mc.NX), np.zeros(mc.NZ), None, {},
        np.full((tail_n, mc.NC), 21.0), np.full(tail_n, 40.0), ctx,
    )
    assert np.isinf(result)


def _interleaved_spec():
    return {
        "zones": ["z1", "passive", "z2"],
        "temp": ["roomA_y", "roomH_y", "roomB_y"],
        "inputs": {"setpoints": ["sp_a", "sp_b"]},
        "t_set": ["set_a", "set_b"],
        "t_out": "out_y", "t_sup": "sup_y",
        "qrad": ["q_a", "q_h", "q_b"],
        "internal": [], "solar": [],
        "uncontrolled_zones": [{"id": "passive", "controlled": False}],
    }


def test_interleaved_passive_observation_and_official_indices_are_canonical(tmp_path):
    spec = _interleaved_spec()
    values = {
        "roomA_y": 293.15, "roomH_y": 283.15, "roomB_y": 294.15,
        "q_a": 100.0, "q_h": 10.0, "q_b": 200.0,
        "set_a": 294.15, "set_b": 295.15, "out_y": 280.15, "sup_y": 311.15,
    }

    def get(name):
        if isinstance(name, list):
            return np.array([get(item) for item in name], float)
        return values.get(name, 0.0)

    env = object.__new__(BoptestEnv)
    env.spec = spec
    env._zone_bindings = zone_bindings(spec)
    env._get = get
    env.t = 0.0
    obs = env._obs()
    assert env._zone_bindings["temp_model_indices"] == (0, 2, 1)
    assert env._zone_bindings["zone_ids"] == ("z1", "z2", "passive")
    assert obs["temp"].tolist() == pytest.approx([20.0, 21.0, 10.0])
    assert obs["q_heat"].tolist() == pytest.approx([100.0, 200.0, 10.0])

    official = _env(tmp_path, spec=spec, mapping=_mapping())
    assert official._official_temp_indices == {
        "roomB_y": 1, "roomA_y": 0, "roomH_y": 2,
    }
    official._record_official_sample(
        {"time": 0.0, "temp": obs["temp"], "t_set": obs["t_set"]},
        control_endpoint=True,
    )
    # Legacy doubles may have only the zone-index mapping.  The fallback must
    # not be evaluated eagerly and must still feed the same official sample.
    del official._official_active_setpoint_indices
    official._record_official_sample(
        {"time": 1000.0, "temp": obs["temp"], "t_set": obs["t_set"]},
        control_endpoint=True,
    )
    assert official._official_accumulator._fine_time == 1000.0


def test_official_lumped_mode_rejects_non_single_zone_contract():
    with pytest.raises(ValueError, match="genuine one-zone"):
        rb._validate_official_lumped_spec(_spec())
    one_zone = {
        "zones": ["zon"], "temp": ["reaTZon_y"],
        "inputs": {"setpoints": ["oveTSet"]}, "t_set": ["set_zon"],
    }
    rb._validate_official_lumped_spec(one_zone)


def test_official_year_origin_and_indices_fail_closed(tmp_path):
    env = _env(tmp_path)
    env._official_accumulator._year_start = 0.0
    with pytest.raises(ValueError, match="does not match forecast"):
        rb._official_year_origin(env, DEFAULT_YEAR_S)
    env._official_accumulator._year_start = None
    with pytest.raises(ValueError, match="integral"):
        rb._official_band_fields(
            env, np.array([0.5]), np.array([1]), 0.0, year_start=0.0,
            model_zone_ids=["z1", "z2", "passive"],
        )


def test_safe_band_rejects_wrong_shaped_matrix_even_when_size_divisible():
    ctx = {
        "pref": np.full((1, 2), 21.0),
        "lower": np.full((1, 2), 20.0),
        "control_lower": np.full((1, 2), 19.0),
        "tail_pref": np.full((1, 2), 21.0),
        "tail_lower": np.full((1, 2), 20.0),
    }
    with pytest.raises(ValueError, match="wrong zone dimension"):
        rb._apply_measured_safe_band(ctx, np.zeros((2, 4)), min_samples=1)


def _official_rollout_forecast():
    return {
        "score_map": _score_map(),
        "score_lower": np.full((2, 3), 20.0), "score_upper": np.full((2, 3), 25.0),
        "tail_score_lower": np.full((1, 3), 21.0),
        "tail_score_upper": np.full((1, 3), 26.0),
        "pref": np.full(2, 21.0), "lower": np.full(2, 20.0),
        "upper": np.full(2, 24.0),
        "control_lower": np.full(2, 20.0), "control_upper": np.full(2, 24.0),
        "tail_pref": np.full((1, 2), 21.0), "tail_lower": np.full((1, 2), 20.0),
        "tail_upper": np.full((1, 2), 24.0), "tail_n": 1,
        "price_eff": np.zeros(2),
    }


def test_official_rollout_rejects_broadcast_controlled_bands_and_missing_weights():
    forecast = _official_rollout_forecast()
    with pytest.raises(ValueError, match="explicit \\(time, NC\\)"):
        mc._rollout_build_ctx(forecast, 2, 1)
    forecast = _official_rollout_forecast()
    for key in ("pref", "lower", "upper", "control_lower", "control_upper"):
        forecast[key] = np.repeat(np.asarray(forecast[key])[:, None], 2, axis=1)
    forecast["control_substeps"] = 4
    with pytest.raises(ValueError, match="comfort_weight"):
        mc._rollout_build_ctx(forecast, 2, 1)


def test_official_score_view_rejects_mass_node_and_none_means_legacy():
    temperatures = np.full((2, mc.NX), 22.0)
    bad_map = dict(_score_map(), model_zone_indices=(mc.NZ,))
    ctx = {
        "score_map": bad_map,
        "score_lower": np.full((2, 1), 20.0), "score_upper": np.full((2, 1), 25.0),
    }
    with pytest.raises(ValueError, match="room zones"):
        mc._comfort_score_view(ctx, temperatures)
    legacy = {
        "score_map": None,
        "lower": np.full((2, mc.NC), 20.0), "upper": np.full((2, mc.NC), 25.0),
    }
    scored, lower, upper = mc._comfort_score_view(legacy, temperatures)
    assert scored.shape == (2, mc.NC)
    assert lower.shape == upper.shape == (2, mc.NC)


def test_plan_terms_official_rejects_broadcast_preference():
    ctx = {
        "score_map": _score_map(),
        "score_lower": np.full((1, 3), 20.0), "score_upper": np.full((1, 3), 25.0),
        "pref": np.full(1, 21.0),
        "price_eff": np.zeros(1), "comfort_weight": np.ones(1),
    }
    res = {
        "T": np.full((2, mc.NX), 22.0), "P": np.zeros(1),
        "Q": np.zeros((1, mc.NC)),
    }
    with pytest.raises(ValueError, match="pref"):
        mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS))


def _tail_guard_result(monkeypatch, *, endpoint_bad=False, weights=None,
                       bad_column=0, official=False, all_rows=False, split=False):
    tail_n = 2
    temperatures = np.full((tail_n + 1, mc.NX), 22.0)
    temperatures[1, bad_column] = 10.0  # intermediate row, normally zero weight
    if endpoint_bad:
        temperatures[2, 0] = 10.0

    def fake_simulate(*args, **kwargs):
        return {"T": temperatures, "P": np.zeros(tail_n),
                "Q": np.zeros((tail_n, mc.NC))}

    monkeypatch.setattr(mc, "simulate", fake_simulate)
    monkeypatch.setattr(mc, "plan_terms", lambda *args, **kwargs: {
        "energie": 0.0, "comfort": 0.0,
    })
    ctx = {
        "terminal_comfort_guard": True,
        "lower": np.full((tail_n, mc.NC), 20.0),
        "upper": np.full((tail_n, mc.NC), 25.0),
        "comfort_weight": (np.array([0.0, 1.0]) if weights is None else weights),
    }
    if official:
        ctx.update({
            "score_map": _score_map(),
            "score_lower": np.full((tail_n, 3), 20.0),
            "score_upper": np.full((tail_n, 3), 25.0),
        })
        if split:
            ctx.update({"official_command": False, "official_guard": False})
    if all_rows:
        ctx["tail_comfort_guard_all_rows"] = True
    return mc.tail_cost_to_go(
        mc.build_system(mc.default_params()), mc.default_params(), dict(mc.DEFAULT_PLANT),
        np.zeros(mc.NX), np.zeros(mc.NZ), None, {},
        np.full((tail_n, mc.NC), 21.0), np.full(tail_n, 40.0), ctx,
    )


def test_tail_guard_masks_block_endpoints_and_rejects_short_weights(monkeypatch):
    assert _tail_guard_result(monkeypatch) == 0.0
    assert np.isinf(_tail_guard_result(monkeypatch, endpoint_bad=True))
    with pytest.raises(ValueError, match="shorter than the tail"):
        _tail_guard_result(monkeypatch, weights=np.array([1.0]))


def test_official_tail_guard_checks_intermediate_and_passive_rows(monkeypatch):
    # With endpoint weighting alone, an intermediate excursion is invisible.
    # The physical all-row guard must reject it, including a passive official
    # signal, without changing the soft KPI weights.
    assert _tail_guard_result(
        monkeypatch, official=True, bad_column=2, all_rows=False
    ) == 0.0
    assert np.isinf(_tail_guard_result(
        monkeypatch, official=True, bad_column=2, all_rows=True
    ))
    assert np.isinf(_tail_guard_result(
        monkeypatch, official=True, bad_column=0, all_rows=True
    ))


def test_passive_omitted_declaration_requires_explicit_mapping():
    spec = {
        "zones": ["z1", "z2"],
        "temp": ["roomA_y", "roomH_y", "roomB_y"],
        "inputs": {"setpoints": ["sp_a", "sp_b"]},
        "uncontrolled_zones": [{"id": "passive", "controlled": False}],
    }
    with pytest.raises(ValueError, match="explicit"):
        zone_bindings(spec)
    spec["temp_zone_by_signal"] = {
        "roomA_y": "z1", "roomH_y": "passive", "roomB_y": "z2",
    }
    bindings = zone_bindings(spec)
    assert bindings["temp_model_indices"] == (0, 2, 1)
    assert bindings["zone_ids"] == ("z1", "z2", "passive")


def test_interleaved_water_groups_require_and_use_zone_ids():
    spec = _interleaved_spec()
    spec["water_groups"] = [
        {"temp": ["tw_z1"], "mass": ["mw_z1"], "zone": True},
        {"temp": ["tw_passive"], "mass": ["mw_passive"], "zone": True},
        {"temp": ["tw_z2"], "mass": ["mw_z2"], "zone": True},
    ]
    values = {
        "tw_z1": 293.15, "tw_passive": 283.15, "tw_z2": 294.15,
        "mw_z1": 1.0, "mw_passive": 1.0, "mw_z2": 1.0,
    }
    env = object.__new__(BoptestEnv)
    env.spec = spec
    env._zone_bindings = zone_bindings(spec)
    env._get = lambda name: (values[name] if isinstance(name, str)
                             else np.array([values[item] for item in name], float))
    with pytest.raises(ValueError, match="zone_id"):
        env._water_observation()
    for group, zone_id in zip(spec["water_groups"], ("z1", "passive", "z2")):
        group["zone_id"] = zone_id
    zone, total, mass = env._water_observation()
    assert zone.tolist() == pytest.approx([20.0, 21.0, 10.0])
    assert total[0] == pytest.approx(17.0)
    assert mass.tolist() == [3.0]


def test_step_cost_uses_canonical_controlled_indices():
    env = object.__new__(BoptestEnv)
    env.spec = _interleaved_spec()
    env._zone_bindings = zone_bindings(env.spec)
    env.step_s = 3600.0
    env.t = 0.0
    env.n_steps = 0
    env.comfort_schedule = None
    env._kpi = {"kh_under": 0.0, "kh_over": 0.0,
                "kh_under_active": 0.0, "kh_over_active": 0.0}
    env._step_cost(
        {"temp": np.array([10.0, 25.0, 5.0]), "t_set": np.array([20.0, 22.0])},
        dt_s=3600.0, interval_start=0.0, count_energy=False,
    )
    assert env._kpi["kh_under_active"] == pytest.approx(9.0)


def test_lumped_action_guard_and_one_zone_raw_schedule():
    rb.build_house(2, False, None, 25.0, 1995)
    schedule = np.full((4, 2), 21.0)
    action_fn = rb.make_first_mpc_action(
        apply_all=True, schedule=schedule,
        sp_model=schedule.mean(axis=1, keepdims=True), control_substeps=1,
    )
    opt = {"sp": np.full((1, 1), 22.0), "sup": np.full(1, 40.0),
           "decisions": {"zoff": np.zeros(1)}}
    forecast = {"sp_base": np.full((1, 1), 21.0)}
    with pytest.raises(ValueError, match="genuine one-zone"):
        action_fn(opt, forecast, {"n_block": 1, "k": 0})

    rb.build_house(1, False, None, 25.0, 1995)
    action_fn = rb.make_first_mpc_action(
        apply_all=True, schedule=schedule,
        sp_model=schedule.mean(axis=1, keepdims=True), control_substeps=1,
    )
    action = action_fn(opt, forecast, {"n_block": 1, "k": 0})
    assert action["sp"].shape == (1, 2)
    assert np.mean(action["sp"]) == pytest.approx(22.0)


def test_direct_optimise_rejects_official_control_band_broadcast_and_nan():
    n = 2
    ctx = {
        "score_map": _score_map(),
        "lower": np.full((n, mc.NC), 20.0), "upper": np.full((n, mc.NC), 25.0),
        "control_lower": np.full(n, 20.0), "control_upper": np.full((n, mc.NC), 25.0),
    }
    args = (mc.build_system(mc.default_params()), mc.default_params(), dict(mc.DEFAULT_PLANT),
            np.zeros(mc.NX), np.zeros(mc.NZ), {}, np.full((n, mc.NC), 21.0),
            np.full(n, 40.0))
    with pytest.raises(ValueError, match="control_lower"):
        mc.optimise(*args, ctx)
    ctx["control_lower"] = np.full((n, mc.NC), 20.0)
    ctx["control_lower"][0, 0] = np.nan
    with pytest.raises(ValueError, match="control_lower"):
        mc.optimise(*args, ctx)


def test_rollout_rejects_nonfinite_official_control_band():
    forecast = _official_rollout_forecast()
    for key in ("pref", "lower", "upper", "control_lower", "control_upper"):
        forecast[key] = np.repeat(np.asarray(forecast[key])[:, None], 2, axis=1)
    forecast["control_lower"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        mc._rollout_build_ctx(forecast, 2, 1)


def test_official_band_fields_threads_custom_year_length(tmp_path, monkeypatch):
    env = _env(tmp_path)
    env._official_accumulator.year_s = 1234.0
    seen = []
    original = rb._sample_official_signal_bands

    def wrapped(case, times, origin, year_s=rb.DEFAULT_YEAR_S):
        seen.append(year_s)
        return original(case, times, origin, year_s=year_s)

    monkeypatch.setattr(rb, "_sample_official_signal_bands", wrapped)
    rb._official_band_fields(
        env, np.array([0]), np.array([1]), 0.0, year_start=0.0,
        model_zone_ids=["z1", "z2", "passive"],
    )
    assert seen == [1234.0, 1234.0]


def test_one_zone_lumped_house_preserves_fmu_id():
    rb.build_house(1, False, None, 25.0, 1995, zone_ids=["zon"])
    assert mc.ZONES == ["zon"]


def test_invalid_lumped_cli_fails_before_weather(monkeypatch):
    import bench.boptest_env as be
    spec = {
        "zones": ["a", "b"], "temp": ["a_y", "b_y"], "qrad": [],
        "inputs": {"setpoints": ["sp_a", "sp_b"]},
    }
    monkeypatch.setitem(be.TESTCASES, "synthetic_invalid_lumped", spec)
    monkeypatch.setattr(sys, "argv", [
        "run_boptest", "--testcase", "synthetic_invalid_lumped", "--lumped-fit",
    ])
    called = []
    monkeypatch.setattr(rb, "record_weather", lambda *args, **kwargs: called.append(True))
    with pytest.raises(ValueError, match="genuine one-zone"):
        rb.main()
    assert not called


def test_split_rollout_keeps_legacy_command_shapes_and_official_score():
    forecast = {
        "score_map": _score_map(),
        "score_lower": np.full((2, 3), 20.0), "score_upper": np.full((2, 3), 25.0),
        "tail_score_lower": np.full((1, 3), 21.0),
        "tail_score_upper": np.full((1, 3), 26.0),
        "official_command": False, "official_guard": False,
        "sp_base": np.full((2, 2), 21.0), "sup_base": np.full(2, 40.0),
        "price_eff": np.zeros(2), "pref": np.full(2, 21.0),
        "lower": np.full(2, 20.0), "upper": np.full(2, 24.0),
        "control_lower": np.full(2, 19.0), "control_upper": np.full(2, 25.0),
        "tail_pref": np.full(1, 21.0), "tail_lower": np.full(1, 20.0),
        "tail_upper": np.full(1, 24.0), "tail_n": 1,
    }
    checked = mc._rollout_check_forecast(forecast, 2, 1, 0, 0)
    ctx = mc._rollout_build_ctx(checked, 2, 1)
    assert ctx["official_command"] is False
    assert ctx["official_guard"] is False
    assert ctx["lower"].shape == (2, 2)
    assert ctx["control_lower"].shape == (2, 2)
    assert ctx["tail_lower"].shape == (1, 2)
    assert ctx["score_lower"].shape == (2, 3)
    assert ctx["tail_score_lower"].shape == (1, 3)
    assert not {"official_command", "official_guard"}.intersection(
        mc._rollout_sim_inputs(checked, 2))
    missing_tail = dict(forecast)
    missing_tail.pop("tail_lower")
    missing_tail.pop("tail_upper")
    with pytest.raises(ValueError, match="tail_lower"):
        mc._rollout_build_ctx(missing_tail, 2, 1)
    missing_command = dict(forecast)
    missing_command.pop("control_lower")
    with pytest.raises(ValueError, match="control_lower"):
        mc._rollout_build_ctx(missing_command, 2, 1)
    for key in ("official_command", "official_guard"):
        invalid = dict(forecast)
        invalid[key] = None
        with pytest.raises(ValueError, match="boolean"):
            mc._rollout_build_ctx(invalid, 2, 1)
        with pytest.raises(ValueError, match="boolean"):
            mc._rollout_check_forecast(invalid, 2, 1, 0, 0)


def test_split_score_and_guard_views_are_independent():
    ctx = {
        "score_map": _score_map(), "official_guard": False,
        "lower": np.full((2, 2), 20.0), "upper": np.full((2, 2), 24.0),
        "score_lower": np.full((2, 3), 20.0),
        "score_upper": np.full((2, 3), 25.0),
    }
    temperatures = np.array([[20.0, 20.0, 10.0], [21.0, 22.0, 30.0]])
    score_t, score_lo, score_hi = mc._comfort_score_view(ctx, temperatures)
    guard_t, guard_lo, guard_hi = mc._comfort_score_view(
        ctx, temperatures, for_guard=True)
    assert score_t.shape == (2, 3)
    assert score_lo.shape == (2, 3)
    assert guard_t.shape == (2, 2)
    assert np.all(guard_lo == 20.0)
    assert np.all(guard_hi == 24.0)


def test_split_tail_guard_ignores_passive_official_band(monkeypatch):
    # The passive official column is outside its band, but legacy hard guards
    # only constrain the controlled zones.  A controlled violation still fails.
    assert _tail_guard_result(
        monkeypatch, official=True, split=True, bad_column=2, all_rows=True
    ) == 0.0
    assert np.isinf(_tail_guard_result(
        monkeypatch, official=True, split=True, bad_column=0, all_rows=True
    ))
