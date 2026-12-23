"""Replay on several worker processes (bench/replay.py --workers N): the same feed, plan and report as
on one process, in chronological order, and the scenario of the run in every worker.

One or two days at hourly steps with 2 workers keep this under a minute.

Run:  python3 tests/test_replay_parallel.py
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures.process import BrokenProcessPool

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay  # noqa: E402
from moprecont import simcase  # noqa: E402


def _run(extra, tag, case=None, days="1", workers="2"):
    tmp = tempfile.mkdtemp(prefix=f"replay_par_{tag}_")
    live = os.path.join(tmp, "live.jsonl")
    out = os.path.join(tmp, "report.json")
    cmd = [sys.executable, "-m", "bench.replay", "--days", days, "--step-s", "3600",
           "--workers", workers, "--live", live, "--out", out] + extra
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT]))
    if case is not None:
        goals = os.path.join(tmp, "goals.json")
        with open(goals, "w") as f:
            json.dump(case, f)
        env["MOPRECONT_REPLAY_GOALS"] = goals
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    assert os.path.exists(out), "no report written"
    with open(out) as f:
        rep = json.load(f)
    with open(live) as f:
        lines = [ln for ln in f if ln.strip()]
    return rep, lines, r.stdout


def test_one_and_two_workers_give_the_same_replay():
    case = simcase.default_case()
    for device in ("dhw", "ventilation", "blinds", "cooling", "battery", "ev"):
        case["devices"][device]["enabled"] = True
    runs = []
    for workers in ("1", "2"):
        report, lines, _ = _run([], "same", case, days="2.25", workers=workers)
        assert report["workers"] == int(workers) and report["ok"] is True
        rows = [json.loads(line) for line in lines]
        assert [row["k"] for row in rows] == list(range(55)) and rows[-1].pop("done") is True
        for row in rows:                      # everything but how long it took, and on how many
            row.pop("elapsed_s", None), row.pop("report", None)
        runs.append((rows, {k: v for k, v in report.items() if k not in ("seconds", "workers")}))
    assert runs[0] == runs[1]
    assert any(row["cost_plan"] != row["cost_base"] for row in rows[:-1])      # the plans were really searched
    assert all(len(row["res"]) for row in rows[1:-1])                          # also across midnight


def test_the_outlook_is_the_same_on_every_run_and_number_of_workers():
    runs = []
    for workers in ("1", "2"):
        _, lines, _ = _run(["--outlook", "--step-s", "21600"], "outlook", days="1.5", workers=workers)
        rows = [json.loads(line) for line in lines]
        for row in rows:
            row.pop("elapsed_s", None), row.pop("report", None)
        runs.append(rows)
    assert len(runs[0]) == 7 and runs[0] == runs[1]


def test_a_dead_worker_ends_in_a_failed_report(monkeypatch, tmp_path):
    def die(args, Y, workers, publish):
        publish([{"k": 0, "error": "no plan", "row": {"k": 0, "error": "no plan"}}])
        raise BrokenProcessPool("killed")

    monkeypatch.setattr(replay, "replay_days", die)
    monkeypatch.setattr(sys, "argv", ["replay", "--days", "1", "--workers", "2", "--live", str(tmp_path / "live.jsonl"),
                                      "--out", str(tmp_path / "report.json")])
    with pytest.raises(SystemExit) as stop:
        replay.main()
    report = json.loads((tmp_path / "report.json").read_text())
    assert stop.value.code == 1 and report["ok"] is False and report["cycles"] == 1
    assert "killed" in report["violations"]["errors"][-1][1]
    assert json.loads((tmp_path / "live.jsonl").read_text().splitlines()[-1])["done"] is True


def test_parallel_workers_finish_with_report():
    rep, lines, _ = _run([], "plain")
    assert rep.get("cycles") == 24, rep.get("cycles")
    assert rep.get("workers") == 2
    assert rep.get("ok") is True
    records = [json.loads(line) for line in lines]
    assert [r["k"] for r in records if not r.get("done")] == list(range(24))
    assert records[-1]["done"] is True


def test_parallel_scenario_label_propagates():
    rep, _, _ = _run(["--scenario", "official_winter_peak"], "scen")
    sc = rep.get("scenario") or {}
    assert sc.get("name") == "official_winter_peak", sc
    assert "peak" in (sc.get("tags") or []), sc


def test_parallel_case_scenario_drives_workers_and_prices():
    rep, lines, _ = _run([], "case-scen", {"scenario": "official_constant"})
    assert (rep.get("scenario") or {}).get("name") == "official_constant", rep
    records = [json.loads(line) for line in lines if line.strip()]
    prices = [record["price"] for record in records if not record.get("done")]
    assert prices and all(abs(price - 0.3) < 1e-9 for price in prices), prices


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
