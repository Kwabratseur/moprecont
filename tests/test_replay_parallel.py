"""Parallel replay (bench/replay.py --workers N): worker subprocesses must finish cleanly and the
merged report must carry the scenario label. Regression for two bugs found via the unified
playback server (2026-12-18):

1. run_parallel referenced sc_name, a local of main() -> NameError after all workers finished,
   so every --workers > 1 run ended without report/done-line.
2. the worker subprocess command did not pass --scenario, so parallel scenario runs silently used
   the default price profile.

One day at hourly steps with 2 workers keeps this under a minute.

Run:  python3 tests/test_replay_parallel.py
"""
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay  # noqa: E402


def _run(extra, tag, case=None):
    tmp = tempfile.mkdtemp(prefix=f"replay_par_{tag}_")
    live = os.path.join(tmp, "live.jsonl")
    out = os.path.join(tmp, "report.json")
    cmd = [sys.executable, "-m", "bench.replay", "--days", "1", "--step-s", "3600",
           "--workers", "2", "--live", live, "--out", out] + extra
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


def test_chronological_prefix_buffers_future_cycles():
    records = {2: "c", 0: "a", 1: "b", 4: "e"}
    assert replay.chronological_prefix(records) == 3
    records[3] = "d"
    assert replay.chronological_prefix(records) == 5
    assert replay.chronological_prefix({1: "b"}) == 0


def test_parallel_publishes_only_chronological_prefix(monkeypatch, tmp_path):
    live = tmp_path / "live.jsonl"
    snapshots = []

    class FakeProcess:
        def __init__(self, cmd, cwd, env, stdout, stderr):
            self.live = cmd[cmd.index("--live") + 1]
            self.out = cmd[cmd.index("--out") + 1]
            self.worker = 0 if ".part0." in self.live else 1
            self.calls = 0

        def write(self, cycles, plan_k):
            with open(self.live, "a") as f:
                for k in cycles:
                    f.write(json.dumps({"k": k}) + "\n")
            with open(self.live + ".plan", "w") as f:
                f.write(json.dumps({"k": plan_k}) + "\n")
            with open(self.out, "w") as f:
                json.dump({"ok": True, "violations": {}, "cost_plan": 0, "cost_base": 0, "under_kh": 0}, f)

        def poll(self):
            self.calls += 1
            if self.worker == 0:
                if self.calls == 1:
                    self.write([0, 1], 1)
                    return None
                return 0
            if self.calls == 1:
                self.write([3], 3)
                return None
            if self.calls == 2:
                self.write([2], 2)
                return None
            return 0

        def wait(self):
            return 0

    def snapshot(_seconds):
        records = [json.loads(line) for line in live.read_text().splitlines() if line]
        cycles = [r["k"] for r in records if not r.get("done")]
        plan_path = tmp_path / "live.jsonl.plan"
        plan_k = json.loads(plan_path.read_text())["k"] if plan_path.exists() else None
        snapshots.append((cycles, plan_k))

    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(replay.time, "sleep", snapshot)
    monkeypatch.setattr(replay.os, "cpu_count", lambda: 4)
    args = SimpleNamespace(workers=2, days=1, step_s=3600, seed=1, live=str(live),
                           out=str(tmp_path / "report.json"), outlook=False, scenario=None)
    assert replay.run_parallel(args, 4) == 0
    assert snapshots == [([0, 1], 1), ([0, 1], 1), ([0, 1, 2, 3], 3)]
    records = [json.loads(line) for line in live.read_text().splitlines()]
    assert [r["k"] for r in records if not r.get("done")] == [0, 1, 2, 3]
    assert records[-1]["done"] is True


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
    assert all((part.get("scenario") or {}).get("name") == "official_constant" for part in rep["parts"])
    records = [json.loads(line) for line in lines if line.strip()]
    prices = [record["price"] for record in records if not record.get("done")]
    assert prices and all(abs(price - 0.3) < 1e-9 for price in prices), prices


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
