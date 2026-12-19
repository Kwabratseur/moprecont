import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay
from moprecont import simcase


def _case():
    return simcase.normalize_case({
        "case_id": "integration",
        "devices": {"battery": {
            "profile": "deye_sun", "enabled": False, "mode": "arbitrage",
            "safety_pct": 25, "reserve_ev_kwh": 1.5, "reserve_flex_kwh": 0.5,
            "backup_hours": 2, "grid_cap_w": 7000,
            "max_charge_w": 3000, "max_discharge_w": 4000,
        }},
    })


def test_replay_applies_case_to_engine_and_readback():
    case = _case()
    eng, outs, _ = replay.replay(0.0416666666667, 3600, goals=case)
    assert "error" not in outs[0]
    battery = outs[0]["battery"]
    assert battery["mode"] == "arbitrage"
    assert battery["control"] is False
    assert battery["safety_pct"] == 25.0
    assert battery["reserve_ev_kwh"] == 1.5
    assert battery["reserve_flex_kwh"] == 0.5
    assert battery["backup_hours"] == 2.0
    assert battery["grid_cap_w"] == 7000.0
    assert eng.cfg["battery_max_w"] == 3000.0
    assert eng.cfg["battery_max_discharge_w"] == 4000.0
    telemetry = simcase.telemetry(case, battery, replay.START)
    assert telemetry["case_id"] == "integration"
    assert telemetry["device"]["driver"] == "slots"
    assert telemetry["device"]["reason"] == "control_off"


def test_replay_applies_ev_case_to_engine_and_readback():
    case = simcase.normalize_case({"devices": {"ev": {
        "mode": "now", "target_pct": 80, "min_pct": 30, "price_cap": 0.25,
    }}})
    eng, outs, _ = replay.replay(1 / 24, 3600, goals=case)
    assert "error" not in outs[0]
    ev = outs[0]["extras"]["ev"]
    assert ev["mode"] == "now"
    assert ev["control"] is True
    assert ev["connected"] is True
    assert ev["target_pct"] == 80.0
    assert ev["cmd"]["entity"] == "number.ev_charger_current"
    assert ev["amps_cmd"] >= 0
    assert ev["amps_set"] == 0.0
    assert ev["power_w"] == 0.0
    assert eng.cfg["extras"]["ev"]["price_cap"] == 0.25
    telemetry = simcase.ev_telemetry(case, ev)
    assert telemetry["settings"]["target_pct"] == 80.0
    assert telemetry["charge"]["reason"] == "charge now (mode now)"


def test_replay_ev_control_off_and_disconnected_stop_the_command():
    disabled = simcase.normalize_case({"devices": {"ev": {"enabled": False, "mode": "now"}}})
    _eng, outs, _ = replay.replay(1 / 24, 3600, goals=disabled)
    ev = outs[0]["extras"]["ev"]
    assert ev["control"] is False
    assert ev["cmd"] is None
    disconnected = simcase.normalize_case({"devices": {"ev": {"connected": False, "mode": "now"}}})
    _eng, outs, _ = replay.replay(1 / 24, 3600, goals=disconnected)
    ev = outs[0]["extras"]["ev"]
    assert ev["connected"] is False
    assert ev["amps_cmd"] == 0.0
    assert ev["charge"]["reason"] == "not connected"


def test_replay_applies_case_scenario_to_synthetic_prices():
    case = _case()
    case["scenario"] = "official_constant"
    _eng, _outs, series = replay.replay(0.0416666666667, 3600, goals=case)
    assert all(abs(float(value) - 0.3) < 1e-9 for value in series["price"])


def test_live_feed_contains_canonical_case_and_telemetry(tmp_path):
    case = _case()
    case["devices"]["battery"]["enabled"] = True
    goals = tmp_path / "goals.json"
    goals.write_text(json.dumps(case))
    live = tmp_path / "live.jsonl"
    out = tmp_path / "report.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), ROOT])
    env["MOPRECONT_REPLAY_GOALS"] = str(goals)
    result = subprocess.run(
        [sys.executable, "-m", "bench.replay", "--days", "0.0416666666667",
         "--step-s", "3600", "--outlook", "--live", str(live), "--out", str(out)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = [json.loads(line) for line in live.read_text().splitlines()]
    rec = records[0]
    assert "outlook" not in rec
    plan = json.loads((tmp_path / "live.jsonl.plan").read_text())
    assert plan["k"] == 0 and plan["outlook"]["t0"] == replay.START
    assert plan["outlook"]["n"] == 168
    assert len(plan["outlook"]["load"]["p50"]) == 168
    assert len(plan["outlook"]["daily"]) == 7
    assert rec["case"] == {"schema_version": 1, "case_id": "integration", "scenario": None}
    assert rec["goals"]["battery_profile"] == "deye_sun"
    assert rec["goals"]["battery_reserve_ev"] == 1.5
    assert rec["battery_telemetry"]["engine"]["mode"] == "arbitrage"
    assert rec["battery_telemetry"]["engine"]["control"] is True
    assert rec["battery_telemetry"]["device"]["profile"] == "deye_sun"
    command = rec["battery_telemetry"]["device"]["command"]
    assert 1 <= command["active_slot"] <= len(command["slots"])
    assert len(command["slots"]) == 6
    assert {slot["charging"] for slot in command["slots"]} <= {"Grid", "Disabled"}
    assert command["work_mode"] in {"Sell First", "Zero Export To CT"}
    ev_telemetry = rec["ev_telemetry"]
    assert ev_telemetry["case_id"] == "integration"
    assert ev_telemetry["settings"]["mode"] == "cheapest"
    assert ev_telemetry["engine"]["control"] is True
    assert ev_telemetry["engine"]["connected"] is True
    assert "plan" not in ev_telemetry["engine"]
    assert "steps" not in ev_telemetry["engine"]


def test_invalid_runtime_case_is_not_silently_accepted(tmp_path, monkeypatch):
    path = tmp_path / "goals.json"
    path.write_text(json.dumps({"devices": {"battery": {"safety_pct": 101}}}))
    monkeypatch.setenv("MOPRECONT_REPLAY_GOALS", str(path))
    with pytest.raises(ValueError, match="safety_pct"):
        replay.load_case()


def test_ui_exposes_case_controls_and_device_readback():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for element in ("g-scenario", "g-battery_profile", "g-battery_enabled", "g-battery_reserve_ev",
                    "g-battery_reserve_flex", "g-battery_backup_hours", "g-battery_slot_count",
                    "battery-readback", "g-ev_enabled", "g-ev_mode", "g-ev_connected",
                    "g-ev_opportunistic", "g-ev_cheap_price", "g-ev_price_cap", "g-ev_day_0",
                    "g-ev_day_6", "ev-readback"):
        assert f'id="{element}"' in html
    assert 'fetch("/api/case' in html
    assert 'const scenario = $("g-scenario").value || null;' in html
    assert "r.scenarios" in html
    assert "renderBatteryTelemetry(last.battery_telemetry)" in html
    assert "renderEvTelemetry(last.ev_telemetry)" in html
    assert "charging=${s.charging}" in html
    assert "requested vs synthetic measured; no real charger I/O or guaranteed follow-up" in html
    assert "devices: { ...currentCase.devices, battery, ev }" in html


def test_ui_exposes_run_controls():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for element in ("in-days", "in-step-s", "in-seed", "in-workers", "in-outlook", "in-thermal", "btn-restart"):
        assert f'id="{element}"' in html
    assert "new URLSearchParams" in html
    assert 'step_s: $("in-step-s").value' in html
    assert 'outlook: $("in-outlook").checked ? "true" : "false"' in html
    assert 'thermal: $("in-thermal").checked ? "true" : "false"' in html
    assert 'if ($("in-thermal").checked) $("in-workers").value = 1;' in html
    assert "if (!response.ok || !result.ok)" in html
    assert "if (s.days != null && !runControlsDirty) syncRunControls(s);" in html
    assert '$("in-seed").value = s.seed_text ?? s.seed;' in html


def test_ui_exposes_outlook_panel():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for element in ("outlook-status", "c-outlook", "outlook-daily"):
        assert f'id="{element}"' in html
    assert "7-day outlook — hourly ensemble plan, not realized savings" in html
    assert "renderOutlook();" in html
    assert 'o.load?.p50?.length ?? 0' in html


def test_ui_labels_thermal_realized_semantics_and_base_trajectory():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for token in ('id="cost-title"', 'id="rooms-title"', 'id="hp-legend"',
                  'last.thermal_mode === "independent"', "last.realized?.mpc?.under_kh_cum",
                  "r.base_measured?.[rm]", "Cumulative realized grid cost"):
        assert token in html


def test_ui_exposes_boptest_mcp_controls_without_browser_token():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for element in ("b-form", "b-testcase", "b-scenario", "b-start-day", "b-ident-days",
                    "b-eval-days", "b-step", "b-fit-candidate", "b-gate", "b-no-fit",
                    "b-lumped-fit", "b-run", "b-runs", "b-status", "b-kpis",
                    "b-log-base", "b-log-mpc", "b-report"):
        assert f'id="{element}"' in html
    assert 'boptestRequest("/api/boptest/options")' in html
    assert 'boptestRequest("/api/boptest/run"' in html
    assert "loadBoptestOptions(); refreshBoptestRuns();" in html
    assert "renderBoptestRun(data.run)" in html
    assert "Authorization" not in html


def test_ui_exposes_time_window_controls():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for token in ('id="c-timeline"', 'id="btn-window-reset"', 'id="time-window-label"', 'id="follow-window"',
                  'pointerdown', 'pointermove', 'setPointerCapture', 'resizeWindow', 'followLiveWindow',
                  'rowsInWindow(allRows, timeWindow)', 'renderTimeline(allRows)', 'Shift+Arrow'):
        assert token in html


def test_time_window_math_and_javascript_syntax(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is only needed for the inline UI checks")
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    path = tmp_path / "replay-live.js"
    path.write_text(script)
    result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    utils = script[script.index("function makeWindow"):script.index("function timelineScale")]
    checks = r"""
const assert = require("assert");
assert.deepStrictEqual(makeWindow(8, 2, 0, 10), {lo: 2, hi: 8});
assert.deepStrictEqual(makeWindow(4, 4, 0, 10), {lo: 4, hi: 5});
assert.deepStrictEqual(makeWindow(10, 10, 0, 10), {lo: 9, hi: 10});
assert.deepStrictEqual(makeWindow(-4, 20, 0, 10), {lo: 0, hi: 10});
assert.deepStrictEqual(makeWindow(3, 3, 3, 3), {lo: 3, hi: 3});
assert.deepStrictEqual(panWindow({lo: 2, hi: 5}, 20, 0, 10), {lo: 7, hi: 10});
assert.deepStrictEqual(panWindow({lo: 2, hi: 5}, -20, 0, 10), {lo: 0, hi: 3});
assert.deepStrictEqual(panWindow({lo: 3, hi: 3}, 5, 3, 3), {lo: 3, hi: 3});
assert.deepStrictEqual(resizeWindow({lo: 2, hi: 5}, "left", 4.5, 0, 10), {lo: 4, hi: 5});
assert.deepStrictEqual(resizeWindow({lo: 2, hi: 5}, "right", 3, 0, 10), {lo: 2, hi: 3});
assert.deepStrictEqual(rowsInWindow([{k: 0}, {k: 1}, {k: 2}], {lo: 1, hi: 1}), [{k: 1}]);
"""
    result = subprocess.run([node, "-e", utils + checks], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
