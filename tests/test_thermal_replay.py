import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay, replay_to_contract
from bench.thermal_replay import ThermalReplay


def test_independent_states_and_realized_cost_integration():
    eng, outs, Y = replay.replay(0.125, 3600, thermal=True)
    assert len(outs) == 3
    assert all(out["thermal_mode"] == "independent" for out in outs)
    assert not np.allclose(eng.thermal_replay.x["base"], eng.thermal_replay.x["mpc"])
    assert eng.thermal_replay.cumulative["base"]["hp_kwh"] != \
        eng.thermal_replay.cumulative["mpc"]["hp_kwh"]
    previous = {"base": 0.0, "mpc": 0.0}
    previous_energy = {"base": 0.0, "mpc": 0.0}
    for i, out in enumerate(outs):
        for kind in ("base", "mpc"):
            realized = out["realized"][kind]
            expected = previous[kind] + realized["P"] * float(Y["price"][i]) * 3600 / 3.6e6
            expected_energy = previous_energy[kind] + realized["P"] * 3600 / 3.6e6
            assert realized["cost_cum"] == pytest.approx(expected, abs=2e-6)
            assert realized["energy_kwh_cum"] == pytest.approx(expected_energy, abs=2e-6)
            previous[kind] = realized["cost_cum"]
            previous_energy[kind] = realized["energy_kwh_cum"]
            assert realized["under_kh_cum"] >= 0
            assert realized["over_kh_cum"] >= 0
            assert all(math.isfinite(value) for value in realized["T"].values())


def test_thermal_cli_live_report_and_contract(tmp_path):
    live = tmp_path / "live.jsonl"
    report_path = tmp_path / "report.json"
    contract = tmp_path / "contract.jsonl"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT]))
    result = subprocess.run(
        [sys.executable, "-m", "bench.replay", "--days", "0.125", "--step-s", "3600",
         "--thermal", "--live", str(live), "--out", str(report_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in live.read_text().splitlines()]
    recs = [row for row in rows if not row.get("done")]
    assert [rec["t"] for rec in recs] == [replay.START + (k + 1) * 3600 for k in range(3)]
    assert all(rec["thermal_mode"] == "independent" for rec in recs)
    assert all(rec["base_measured"] != rec["measured"] or
               rec["realized"]["base"]["P"] != rec["realized"]["mpc"]["P"] for rec in recs[1:])
    report = json.loads(report_path.read_text())
    assert report["thermal"]["mode"] == "independent"
    assert report["plan_horizon_kpi"]["semantics"].startswith("optimizer-horizon KPI only")
    assert report["baseline"]["cost_eur"] == recs[-1]["realized"]["base"]["cost_cum"]
    assert report["mpc"]["cost_eur"] == recs[-1]["realized"]["mpc"]["cost_cum"]

    info = replay_to_contract.convert(str(live), str(contract), case="thermal")
    lines = [json.loads(line) for line in contract.read_text().splitlines()]
    assert info["cost_basis"] == "realized_electric"
    assert info["thermal_trajectories"] == "independent"
    assert lines[0]["meta"]["cost_basis"] == "realized_electric"
    assert lines[0]["meta"]["thermal_trajectories"] == "independent"
    assert [line["t"] for line in lines[1:]] == [3600, 7200, 10800]
    assert lines[-1]["base"]["cost_cum"] == report["baseline"]["cost_eur"]
    assert lines[-1]["mpc"]["cost_cum"] == report["mpc"]["cost_eur"]
    assert lines[-1]["base"]["q"] >= 0 and lines[-1]["base"]["sup"] > 0
    assert lines[-1]["base"]["under_kh_cum"] >= 0


def test_thermal_rejects_path_dependent_parallel_and_invalid_steps(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT]))
    for extra, message in ((["--workers", "2"], "path-dependent"),
                           (["--step-s", "1000"], "multiple of 900")):
        result = subprocess.run(
            [sys.executable, "-m", "bench.replay", "--days", "0.0416666666667", "--step-s", "3600",
             "--thermal", "--out", str(tmp_path / "report.json"), *extra],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=10,
        )
        assert result.returncode != 0
        assert message in result.stderr


def test_thermal_step_validation():
    eng = replay.ReplayEngine()
    with pytest.raises(ValueError, match="multiple of 900"):
        ThermalReplay(eng, 1000)
