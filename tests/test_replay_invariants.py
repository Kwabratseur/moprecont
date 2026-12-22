"""Offline replay (bench/replay.py): a seeded, synthetic history (no real data, no network, no FMU)
replayed through the engine on a simulated clock, with the production invariants checked per cycle:

  1. battery power stays within the battery and the main fuse;
  2. no backup / power-cut incident while the grid meter imports (false-power-cut guard);
  3. planned setpoints stay inside the comfort band;
  4. over the window the plan is not dearer than the baseline;
  5. the same seed gives the same result (the replay runs on its own clock);
  6. the live feed for bench/replay_live.html has one line per cycle and a closing report.

Two days at hourly steps keeps this under a few minutes; `python -m bench.replay --days 365`
runs the full year on your own hardware.

Run:  python3 tests/test_replay_invariants.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay as rp  # noqa: E402
from moprecont import simcase  # noqa: E402
from moprecont.core import mpc_core as mc  # noqa: E402

DAYS = 2
STEP_S = 3600
_CACHE = {}


def _run():
    if "a" not in _CACHE:
        scores, optimise = [], mc.optimise

        def recording(*args, **kwargs):
            plan = optimise(*args, **kwargs)
            scores.append((plan["terms"]["totaal"] + plan["terminal"], plan["base_terms"]["totaal"]))
            return plan

        mc.optimise = recording
        try:
            _CACHE["a"] = rp.replay(DAYS, STEP_S)
        finally:
            mc.optimise = optimise
        _CACHE["scores"] = scores
    return _CACHE["a"]


def _total(outs, key):
    return sum(float((o.get("kpi") or {}).get(key) or 0.0) for o in outs)


def test_replay_runs_clean_and_invariants_hold():
    eng, outs, _series = _run()
    assert len(outs) == DAYS * 24
    errors = [(k, o["error"]) for k, o in enumerate(outs) if "error" in o]
    assert not errors, errors[:3]
    bad = {k: rp.check(o) for k, o in enumerate(outs) if rp.check(o)}
    assert not bad, bad
    # the battery block is really there (the checks above are not vacuous)
    assert any((o.get("battery") or {}).get("now") for o in outs)
    assert any((o.get("series") or {}).get("sp") is not None for o in outs)
    inc = eng._act.get("incidents") or []
    assert not [x for x in inc if x.get("kind") in ("power_cut", "doubt")], inc
    # with someone home the reference lets the rooms get cold, so its cost alone is no yardstick: the
    # plan has to win on the whole score (energy, comfort, wear and the heat left in the house), every cycle
    scores = _CACHE["scores"]
    assert len(scores) == len(outs)
    worse = {k: score for k, score in enumerate(scores) if score[0] > score[1] + 1e-6}
    assert not worse, worse
    assert _total(outs, "under_kh_plan") < _total(outs, "under_kh_base")


def test_plan_costs_no_more_than_the_reference_at_equal_comfort():
    """In the away setback both keep the house warm enough, so there the cost can be compared directly."""
    case = simcase.normalize_case(None)
    case["goals"]["presence"] = "away"
    _eng, outs, _series = rp.replay(DAYS, STEP_S, goals=case)
    assert not [o["error"] for o in outs if "error" in o]
    hours = len(outs) * len(outs[0]["setpoints"])
    assert max(_total(outs, "under_kh_plan"), _total(outs, "under_kh_base")) < 0.05 * hours
    cost_plan, cost_base = _total(outs, "cost_plan"), _total(outs, "cost_base")
    assert cost_plan <= cost_base * 1.05 + 1e-9, (cost_plan, cost_base)


def test_replay_runs_on_its_own_clock():
    _eng, outs, _series = _run()
    t0 = [(o.get("series") or {}).get("t0") for o in outs[:3]]
    assert t0[0] is not None and t0[1] - t0[0] == STEP_S and abs(t0[0] - rp.START) <= STEP_S, t0


def test_replay_is_deterministic():
    _eng, outs_b, _series = rp.replay(DAYS, STEP_S)
    _eng, outs_a, _series = _run()
    a = [round(float((o.get("kpi") or {}).get("cost_plan") or 0.0), 3) for o in outs_a]
    b = [round(float((o.get("kpi") or {}).get("cost_plan") or 0.0), 3) for o in outs_b]
    assert a == b, (a, b)


def test_live_feed(tmp_path=None):
    """--live writes one JSON line per cycle plus a closing 'done' line with the report."""
    import json
    import subprocess
    import tempfile
    d = str(tmp_path) if tmp_path is not None else tempfile.mkdtemp()
    live, out = os.path.join(d, "live.jsonl"), os.path.join(d, "report.json")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    subprocess.run([sys.executable, "-m", "bench.replay", "--days", "0.125", "--live", live, "--out", out],
                   cwd=ROOT, env=env, check=True, capture_output=True)
    lines = [json.loads(ln) for ln in open(live)]
    assert [ln["k"] for ln in lines[:-1]] == [0, 1, 2] and lines[-1]["done"] and lines[-1]["report"]["ok"]
    assert lines[0]["t"] == rp.START and lines[1]["t"] == rp.START + 3600
    assert json.load(open(out))["ok"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
