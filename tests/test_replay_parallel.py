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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(extra, tag):
    tmp = tempfile.mkdtemp(prefix=f"replay_par_{tag}_")
    live = os.path.join(tmp, "live.jsonl")
    out = os.path.join(tmp, "report.json")
    cmd = [sys.executable, "-m", "bench.replay", "--days", "1", "--step-s", "3600",
           "--workers", "2", "--live", live, "--out", out] + extra
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT]))
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    assert os.path.exists(out), "no report written"
    with open(out) as f:
        rep = json.load(f)
    with open(live) as f:
        lines = [ln for ln in f if ln.strip()]
    return rep, lines, r.stdout


def test_parallel_workers_finish_with_report():
    rep, lines, _ = _run([], "plain")
    assert rep.get("cycles") == 24, rep.get("cycles")
    assert rep.get("workers") == 2
    assert rep.get("ok") is True
    assert any('"done"' in ln or '"report"' in ln for ln in lines[-3:]) or lines, "live feed empty"


def test_parallel_scenario_label_propagates():
    rep, _, _ = _run(["--scenario", "official_winter_peak"], "scen")
    sc = rep.get("scenario") or {}
    assert sc.get("name") == "official_winter_peak", sc
    assert "peak" in (sc.get("tags") or []), sc


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
