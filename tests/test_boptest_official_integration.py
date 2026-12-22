import json
import os
from pathlib import Path

import numpy as np
import pytest

from bench.boptest_env import BoptestEnv, TESTCASES
from bench.run_boptest import _gate_kpi_view


CACHE = Path(os.environ.get(
    "MOPRECONT_BOPTEST_CACHE", str(Path.home() / ".cache" / "moprecont-boptest")
))


def _write_resources(root: Path, *, mapping=None, csv_text=None):
    resources = root / "resources"
    resources.mkdir(parents=True)
    mapping = mapping or {"OperativeZoneTemperature[1]": ["temperature"]}
    (resources / "kpis.json").write_text(json.dumps(mapping), encoding="utf-8")
    (resources / "categories.json").write_text(json.dumps({"setpoints": {
        "LowerSetp": {"Unit": "K"}, "UpperSetp": {"Unit": "K"}
    }}), encoding="utf-8")
    (resources / "setpoints.csv").write_text(csv_text or (
        "time,LowerSetp[1],UpperSetp[1]\n"
        "0,293.15,297.15\n"
        "3600,293.15,297.15\n"
        "7200,293.15,297.15\n"
    ), encoding="utf-8")
    return root


def _bare_env(testcase, root, spec=None):
    env = object.__new__(BoptestEnv)
    env.testcase = testcase
    env.spec = dict(TESTCASES[testcase] if spec is None else spec)
    env._init_official_kpi(str(root))
    env._kpi = {"kh_under": 7.0, "kh_over": 8.0}
    env.t = 0.0
    return env


@pytest.mark.parametrize("name", [
    "bestest_air",
    "bestest_hydronic",
    "bestest_hydronic_heat_pump",
    "multizone_residential_hydronic",
    "twozone_apartment_hydronic",
])
def test_official_binding_covers_every_cached_case(name):
    root = CACHE / name
    if not (root / "resources" / "kpis.json").is_file():
        pytest.skip(f"cached resources for {name} are unavailable")
    env = _bare_env(name, root)
    assert set(env._official_temp_indices) == set(env._official_case.signals)
    assert env._official_case.source_count >= 1
    if name == "bestest_hydronic_heat_pump":
        assert env._official_case.signals == ("reaTZon_y",)
    if name == "multizone_residential_hydronic":
        assert env._official_case.source_count == 6
        assert "Hal" not in env._official_active_zone_indices
        assert env._official_temp_indices["reaTHal_y"] == 5
    if name == "twozone_apartment_hydronic":
        assert set(env._official_active_zone_indices) == {"Day", "Night"}


def test_legacy_reward_fields_do_not_change_meaning(tmp_path):
    root = _write_resources(tmp_path)
    # Use a one-zone synthetic spec rather than the cached case's signal name.
    env = _bare_env("bestest_hydronic", root, spec={
        "temp": ["temperature"], "zones": ["z"], "inputs": {"setpoints": ["sp"]}
    })
    env._kpi = {"kh_under": 7.0, "kh_over": 8.0}
    env._record_official_sample(
        {"time": 0.0, "temp": np.array([20.0]), "t_set": np.array([20.0])},
        control_endpoint=True,
    )
    env._record_official_sample(
        {"time": 3600.0, "temp": np.array([25.0]), "t_set": np.array([20.0])},
        control_endpoint=True,
    )
    result = env.kpis()
    assert result["kh_under"] == 7.0
    assert result["kh_over"] == 8.0
    assert result["kh_under_boptest"] == pytest.approx(0.0)
    assert result["kh_over_boptest"] == pytest.approx(1.0)
    assert result["kh_over_boptest_trapezoid"] == pytest.approx(0.5)
    assert result["tdis_tot"] == pytest.approx(0.5)
    assert result["kh_over_active_boptest"] == pytest.approx(2.0)
    assert result["comfort_metric_version"] == "boptest-official-endpoint-v1"
    assert result["comfort_metric"]["source_count"] == 1


def test_step_feeds_initial_fine_and_control_endpoint_samples(tmp_path):
    root = _write_resources(tmp_path)
    env = _bare_env("bestest_hydronic", root, spec={
        "temp": ["temperature"], "zones": ["z"], "inputs": {"setpoints": ["sp"]}
    })
    env._kpi = {"energy_kwh": 0.0, "cost_eur": 0.0, "kh_under": 0.0,
                "kh_over": 0.0, "kwh": 0.0, "kh_under_active": 0.0,
                "kh_over_active": 0.0}
    env.step_s = 120.0
    env.integration_step_s = 60.0
    env.start_time = 0.0
    env.t = 0.0
    env.end = 120.0
    env.n_steps = 0
    env.last_samples = []
    env.comfort_schedule = None
    env.price_average = lambda _t, _dt: 0.3

    class FakeFmu:
        def doStep(self, currentCommunicationPoint, communicationStepSize):
            return None

    env.fmu = FakeFmu()
    env._obs = lambda: {
        "time": env.t,
        "temp": np.array([20.0 + env.t / 60.0]),
        "t_set": np.array([20.0]),
        "p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0, "q_energy": 0.0,
        "qrad": np.array([0.0]),
    }
    env._interval_observation = lambda before, after, dt: {
        "start_time": before["time"], "end_time": after["time"], "dt_s": dt,
        "p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0, "q_energy": 0.0,
        "price": 0.3,
    }
    env._step_cost = lambda *args, **kwargs: 0.0
    env._record_official_sample(env._obs(), control_endpoint=True)
    _obs, _reward, terminated, _truncated, info = env.step(None)
    assert terminated
    assert env._official_accumulator.kpis()["sample_count"] == 3
    assert info["kpi"]["comfort_metric_version"] == "boptest-official-endpoint-v1"
    assert info["kpi"]["kh_over_boptest"] == pytest.approx(0.0)


def test_gate_view_selects_official_values_and_rejects_missing_metadata():
    kpi = {
        "kh_under": 7.0, "kh_over": 8.0,
        "kh_under_boptest": 1.0, "kh_over_boptest": 2.0,
        "comfort_metric_version": "boptest-official-endpoint-v1",
    }
    view = _gate_kpi_view(kpi)
    assert view["kh_under"] == 1.0
    assert view["kh_over"] == 2.0
    assert view["kh_under_legacy"] == 7.0
    assert view["kh_over_legacy"] == 8.0
    with pytest.raises(ValueError, match="missing"):
        _gate_kpi_view({"kh_under": 1.0, "kh_over": 2.0})
