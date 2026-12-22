import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from bench.run_registry import (  # noqa: E402
    RegistryError, RunRegistry, hash_live_case_sequence, inspect_contract, make_case_key,
)


def _write_run(root, run_id, source="replay", case_key="a" * 64, case_name="case",
               base_costs=(0.5, 1.5, 3.0), mpc_costs=(0.25, 1.0, 2.0), report=None,
               manifest=True, thermal=None):
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True)
    if thermal is None:
        thermal = "shared_measured" if source == "replay" else "independent"
    meta = {
        "contract_version": "1.1", "case": run_id, "source": source, "step_s": 3600,
        "zones": ["living"],
        "cost_basis": "plan_horizon_kpi" if source == "replay" else "realized_electric",
        "thermal_trajectories": thermal,
    }
    rows = [{"meta": meta}]
    for i, (base_cost, mpc_cost) in enumerate(zip(base_costs, mpc_costs)):
        rows.append({
            "t": i * 3600,
            "base": {"T": {"living": 20.0 + i * 0.1}, "P": 100.0, "cost_cum": base_cost},
            "mpc": {"T": {"living": 20.0 + i * 0.1}, "P": 80.0, "cost_cum": mpc_cost,
                    "goals": {"setpoints": {"living": 21.0}, "battery_mode": "bill"}},
        })
    (run_dir / "contract.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if report is None:
        if source == "replay":
            report = {"ok": True, "cost_base": base_costs[-1], "cost_plan": mpc_costs[-1], "under_kh": 1.5}
        else:
            report = {
                "baseline": {"energy_kwh": 12.0, "kwh": 10.0, "cost_eur": 10.0,
                             "kh_under": 4.0, "kh_over": 2.0},
                "mpc": {"energy_kwh": 10.0, "kwh": 8.0, "cost_eur": 8.0,
                        "kh_under": 3.0, "kh_over": 1.0},
            }
    (run_dir / "report.json").write_text(json.dumps(report))
    (run_dir / "live.jsonl").write_text("{}\n")
    (run_dir / "replay.log").write_text("synthetic\n")
    if manifest:
        (run_dir / "run.json").write_text(json.dumps({
            "manifest_version": 1, "run_id": run_id, "kind": source, "status": "complete",
            "case_name": case_name, "case_key": case_key, "engine_version": "1.15.0",
            "created_at": "2026-12-19T00:00:00+00:00",
            "completed_at": "2026-12-19T00:01:00+00:00",
        }))
    return run_dir


def test_contract_summary_uses_final_cost_and_bounded_pages(tmp_path):
    run_dir = _write_run(tmp_path, "0123456789abcdef")
    summary, page = inspect_contract(run_dir / "contract.jsonl", offset=1, limit=1)
    assert summary["contract_steps"] == 3
    assert summary["cost_cum_final"] == {"base": 3.0, "mpc": 2.0}
    assert summary["cost_cum_final"]["base"] != sum((0.5, 1.5, 3.0))
    assert summary["goals_sha256"]
    assert page["total"] == 3 and page["offset"] == 1 and page["limit"] == 1
    assert [row["t"] for row in page["steps"]] == [3600]
    assert inspect_contract(run_dir / "contract.jsonl")[1] is None


def test_live_case_sequence_hash_captures_schema_v1_identity(tmp_path):
    path = tmp_path / "live.jsonl"
    case = {"schema_version": 1, "case_id": "research-a", "scenario": None}
    rows = [
        {"t": 0, "case": case, "goals": {}},
        {"t": 3600, "case": case, "goals": {}},
        {"done": True, "report": {"ok": True}},
        {"t": 7200, "error": "synthetic"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    first = hash_live_case_sequence(path)
    assert first and len(first) == 64
    rows[1]["case"] = {**case, "case_id": "research-b"}
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    second = hash_live_case_sequence(path)
    assert second != first
    common = ("replay", "synthetic_year", {"days": 1.0}, None, "1.15.0")
    assert make_case_key(*common, case_sha256=first) != make_case_key(*common, case_sha256=second)


def test_live_case_sequence_hash_covers_full_case_digest(tmp_path):
    path = tmp_path / "live.jsonl"
    case = {"schema_version": 1, "case_id": "research-a", "scenario": None}
    rows = [{"t": 0, "case": case}, {"t": 3600, "case": case}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    metadata_only = hash_live_case_sequence(path)
    for row in rows:
        row["case_sha256"] = "a" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with_digest = hash_live_case_sequence(path)
    assert with_digest != metadata_only
    rows[1]["case_sha256"] = "b" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert hash_live_case_sequence(path) != with_digest
    rows[1]["case_sha256"] = "invalid"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(RegistryError, match="case digest"):
        hash_live_case_sequence(path)


def test_contract_rejects_unknown_version_and_nonmonotonic_time(tmp_path):
    run_dir = _write_run(tmp_path, "0123456789abcdef")
    path = run_dir / "contract.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["meta"]["contract_version"] = "1.0"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(RegistryError, match="version"):
        inspect_contract(path)
    rows[0]["meta"]["contract_version"] = "1.1"
    rows[2]["t"] = rows[1]["t"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(RegistryError, match="strictly increasing"):
        inspect_contract(path)


def test_registry_list_get_and_replay_compare(tmp_path):
    _write_run(tmp_path, "0123456789abcdef")
    registry = RunRegistry(tmp_path)
    listed = registry.list()
    assert listed["total"] == 1 and listed["runs"][0]["status"] == "complete"
    assert listed["runs"][0]["case_key"] == "a" * 64
    assert listed["runs"][0]["files"]["contract"] == "runs/0123456789abcdef/contract.jsonl"
    got = registry.get("0123456789abcdef", include_report=False, offset=1, limit=2)
    assert "report" not in got and len(got["series"]["steps"]) == 2
    assert got["series"]["total"] == 3
    compared = registry.compare(["0123456789abcdef"])
    run = compared["runs"][0]
    assert compared["aggregate"] is None
    assert compared["aggregation"]["status"] == "single_run"
    assert run["contract_cost"]["base"] == 3.0 and run["contract_cost"]["mpc"] == 2.0
    assert run["contract_cost"]["delta"] == -1.0
    assert run["contract_cost"]["delta_pct"] == pytest.approx(-100.0 / 3.0)
    assert "not realized" in run["contract_cost"]["semantics"]
    assert run["comfort"]["comparable"] is False
    assert run["comfort"]["mpc_under_kh"] == 1.5


def test_independent_thermal_replay_uses_realized_cost_and_comfort(tmp_path):
    run_dir = _write_run(tmp_path, "0123456789abcdef", thermal="independent")
    contract_path = run_dir / "contract.jsonl"
    rows = [json.loads(line) for line in contract_path.read_text().splitlines()]
    rows[0]["meta"]["cost_basis"] = "realized_electric"
    contract_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run_dir / "report.json").write_text(json.dumps({
        "ok": True,
        "baseline": {"cost_eur": 3.0, "kwh": 12.0, "hp_kwh": 5.0, "kh_under": 4.0, "kh_over": 2.0},
        "mpc": {"cost_eur": 2.0, "kwh": 10.0, "hp_kwh": 4.0, "kh_under": 3.0, "kh_over": 1.0},
    }))
    run = RunRegistry(tmp_path).compare(["0123456789abcdef"])["runs"][0]
    assert run["report_cost"]["basis"] == "realized_electric"
    assert run["report_cost"]["delta"] == -1.0
    assert run["electric_energy"]["delta"] == -2.0
    assert run["energy"]["basis"] == "realized_hp_electric"
    assert run["energy"]["delta"] == -1.0
    assert run["comfort"]["comparable"] is True
    assert run["comfort"]["under"]["delta"] == -1.0
    assert run["comfort"]["over"]["delta"] == -1.0


def test_boptest_cost_and_comfort_keep_their_own_semantics(tmp_path):
    _write_run(tmp_path, "0123456789abcdef", source="boptest", case_key="b" * 64)
    run = RunRegistry(tmp_path).compare(["0123456789abcdef"])["runs"][0]
    assert run["contract_cost"]["basis"] == "realized_electric"
    assert run["contract_cost"]["base"] == 3.0
    assert run["report_cost"]["basis"] == "boptest_env_total"
    assert run["report_cost"]["base"] == 10.0 and run["report_cost"]["mpc"] == 8.0
    assert run["energy"]["delta"] == -2.0
    assert run["electric_energy"]["delta"] == -2.0
    assert run["comfort"]["comparable"] is True
    assert run["comfort"]["under"]["delta"] == -1.0
    assert run["comfort"]["over"]["delta"] == -1.0


def test_identical_case_runs_aggregate_final_values_only(tmp_path):
    _write_run(tmp_path, "0123456789abcdef", case_key="c" * 64)
    _write_run(tmp_path, "fedcba9876543210", case_key="c" * 64,
               base_costs=(1.0, 3.0, 5.0), mpc_costs=(1.0, 2.0, 4.0))
    result = RunRegistry(tmp_path).compare(["0123456789abcdef", "fedcba9876543210"])
    assert result["aggregation"]["status"] == "aggregated"
    aggregate = result["aggregate"]
    assert aggregate["run_count"] == 2
    assert aggregate["contract_cost"]["base"] == 8.0
    assert aggregate["contract_cost"]["mpc"] == 6.0
    assert aggregate["contract_cost"]["delta"] == -2.0
    assert aggregate["contract_cost"]["delta_pct"] == -25.0
    assert aggregate["comfort"]["comparable"] is False


def test_misaligned_cost_endpoints_are_not_compared_or_aggregated(tmp_path):
    first = _write_run(tmp_path, "0123456789abcdef", case_key="f" * 64)
    path = first / "contract.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    del rows[-1]["mpc"]["cost_cum"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _write_run(tmp_path, "fedcba9876543210", case_key="f" * 64)
    registry = RunRegistry(tmp_path)
    run = registry.compare(["0123456789abcdef"])["runs"][0]
    assert run["contract_cost"] is None and run["warnings"]
    with pytest.raises(RegistryError, match="aligned"):
        registry.compare(["0123456789abcdef", "fedcba9876543210"])


def test_different_valid_cases_are_side_by_side_without_aggregation(tmp_path):
    _write_run(tmp_path, "0123456789abcdef", case_key="d" * 64, case_name="variant-a")
    _write_run(tmp_path, "fedcba9876543210", case_key="e" * 64, case_name="variant-b")
    result = RunRegistry(tmp_path).compare(["0123456789abcdef", "fedcba9876543210"])
    assert result["aggregate"] is None
    assert result["aggregation"]["status"] == "side_by_side"
    assert "never summed" in result["aggregation"]["reason"]
    assert [run["case_name"] for run in result["runs"]] == ["variant-a", "variant-b"]
    assert [run["case_key"] for run in result["runs"]] == ["d" * 64, "e" * 64]


def test_incompatible_or_legacy_multi_run_aggregation_is_refused(tmp_path):
    other = tmp_path / "other"
    _write_run(other, "0123456789abcdef", source="boptest", case_key="d" * 64)
    _write_run(other, "fedcba9876543210", case_key="d" * 64)
    with pytest.raises(RegistryError, match="incompatible"):
        RunRegistry(other).compare(["0123456789abcdef", "fedcba9876543210"])
    steps = tmp_path / "steps"
    _write_run(steps, "0123456789abcdef", case_key="d" * 64)
    second = _write_run(steps, "fedcba9876543210", case_key="e" * 64)
    rows = [json.loads(line) for line in (second / "contract.jsonl").read_text().splitlines()]
    rows[0]["meta"]["step_s"] = 7200
    (second / "contract.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(RegistryError, match="incompatible"):
        RunRegistry(steps).compare(["0123456789abcdef", "fedcba9876543210"])
    legacy = tmp_path / "legacy"
    _write_run(legacy, "0123456789abcdef", manifest=False)
    _write_run(legacy, "fedcba9876543210", manifest=False)
    legacy_registry = RunRegistry(legacy)
    assert legacy_registry.compare(["0123456789abcdef"])["runs"][0]["case_key"] is None
    with pytest.raises(RegistryError, match="case_key"):
        legacy_registry.compare(["0123456789abcdef", "fedcba9876543210"])


def test_ids_missing_runs_symlinks_and_corrupt_files_are_contained(tmp_path):
    registry = RunRegistry(tmp_path)
    for run_id in ("../0123456789abc", "0123456789ABCDEF", "short", "g123456789abcdef"):
        with pytest.raises(RegistryError):
            registry.get(run_id)
    with pytest.raises(RegistryError, match="not found"):
        registry.get("0123456789abcdef")
    run_dir = _write_run(tmp_path, "0123456789abcdef")
    (run_dir / "report.json").unlink()
    if os.name != "nt":
        (run_dir / "report.json").symlink_to(tmp_path / "outside.json")
        (tmp_path / "outside.json").write_text("{}")
        with pytest.raises(RegistryError, match="symlink"):
            registry.get("0123456789abcdef")
    (run_dir / "contract.jsonl").write_text("not json\n")
    assert registry.list()["runs"][0]["status"] == "invalid"
    with pytest.raises(RegistryError):
        registry.get("0123456789abcdef")


@pytest.mark.skipif(os.name == "nt", reason="symlink privileges on Windows")
def test_symlinked_run_directory_is_not_followed(tmp_path):
    external = tmp_path / "external"
    target = _write_run(external, "0123456789abcdef")
    registry = RunRegistry(tmp_path)
    (tmp_path / "runs" / "0123456789abcdef").symlink_to(target, target_is_directory=True)
    assert registry.list()["total"] == 0
    with pytest.raises(RegistryError, match="not found"):
        registry.get("0123456789abcdef")


def test_registry_names_the_scenario_of_each_run(tmp_path):
    # a sweep runs one building under several scenarios: without the scenario its runs look identical
    run_dir = _write_run(tmp_path, "0123456789abcdef", source="boptest")
    registry = RunRegistry(tmp_path)
    assert registry.list()["runs"][0]["scenario"] is None
    manifest = json.loads((run_dir / "run.json").read_text())
    for config, expected in (({"scenario": "custom_cold_week"}, "custom_cold_week"), ({"scenario": 3}, None)):
        (run_dir / "run.json").write_text(json.dumps({**manifest, "config": config}))
        assert registry.list()["runs"][0]["scenario"] == expected
        assert registry.compare(["0123456789abcdef"])["runs"][0]["scenario"] == expected


def test_running_run_is_listed_without_reading_partial_artifacts(tmp_path):
    run_dir = tmp_path / "runs" / "0123456789abcdef"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({
        "manifest_version": 1, "run_id": "0123456789abcdef", "status": "running",
        "case_name": "synthetic_year", "created_at": "2026-12-19T00:00:00+00:00",
    }))
    (run_dir / "contract.jsonl").write_text("partial")
    registry = RunRegistry(tmp_path)
    assert registry.list()["runs"][0]["status"] == "running"
    with pytest.raises(RegistryError, match="no contract series"):
        registry.get("0123456789abcdef", limit=1)
    with pytest.raises(RegistryError, match="not complete"):
        registry.compare(["0123456789abcdef"])
