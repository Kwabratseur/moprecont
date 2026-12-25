import json
import os
import re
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


def _capability_case():
    return simcase.normalize_case({"devices": {
        "dhw": {"enabled": True, "plan_enabled": True, "ready_by": "18:30", "until": "21:30"},
        "ventilation": {"enabled": True, "co2_guard_ppm": 650, "rh_guard_delta": 2},
        "cooling": {"enabled": True, "cv_mode": "Koelen"},
        "blinds": {"enabled": True, "zone": "living_room"},
    }})


def test_replay_applies_generic_device_capabilities_and_bounded_readback():
    case = _capability_case()
    eng, outs, _Y = replay.replay(1 / 24, 3600, goals=case)
    out = outs[0]
    assert "error" not in out
    extras = out["extras"]
    assert extras["fan"]["level"] == 100.0
    assert "badkamer vochtig" in extras["fan"]["reason"]
    assert extras["cooling"]["active"] is True
    assert extras["cooling"]["cv_mode"] == "Koelen"
    assert extras["cooling"]["dp"] is not None
    assert extras["boiler"]["deadline"]["why"]
    assert extras["boiler"]["showers"]["manual"] == {"n": 2.0, "min": 8.0}
    assert extras["blinds"]["current"] == 100.0
    assert eng.cfg["extras"]["fan"]["entity"] == "fan.synthetic_ventilation"
    assert eng.cfg["extras"]["cooling"]["climate"] == "climate.synthetic_hp"
    telemetry = simcase.capability_telemetry(case, extras)
    assert set(telemetry) == {"dhw", "ventilation", "cooling", "blinds"}
    assert len(telemetry["ventilation"]["engine"]["plan_head"]) == 24
    assert "tank_pred" not in telemetry["dhw"]["engine"]
    assert "sp_series" not in telemetry["dhw"]["engine"]


def test_replay_capabilities_are_opt_in_and_cooling_runs_in_synthetic_summer():
    _eng, outs, _Y = replay.replay(1 / 24, 3600)
    assert not {"fan", "boiler", "cooling", "blinds"} & set(outs[0].get("extras") or {})
    case = _capability_case()
    eng = replay.ReplayEngine()
    eng.t0 = replay.START
    Y = replay.synthetic_year(181, 3600)
    i = 180 * 24 + 12
    now = replay.START + i * 3600
    with replay.sim_clock() as clk:
        clk["t"] = now
        replay.states_at(eng, now, Y, i, 3600, simcase.legacy_goals(case), case)
        out = eng.run_cycle()
    assert "error" not in out
    cooling = out["extras"]["cooling"]
    assert Y["indoor_temp"][i] > 25
    assert cooling["running"] is True
    assert cooling["hvac"] == "cool"
    assert cooling["blocked"] is False
    case["devices"]["blinds"]["zone"] = "unknown"
    with pytest.raises(ValueError, match="unknown blinds.zone"):
        replay.replay(1 / 24, 3600, goals=case)


def test_presence_goal_reaches_the_controller():
    # the synthetic override switch was always "off", which means away: home and away were the same run
    wanted = {}
    for presence in ("home", "away"):
        case = _case()
        case["goals"]["presence"] = presence
        _eng, outs, _Y = replay.replay(1 / 24, 3600, goals=case)
        assert outs[0]["presence"]["present"] is (presence == "home")
        wanted[presence] = outs[0]["setpoints"]
    chosen = simcase.legacy_goals(_case())["setpoints"]
    assert all(wanted["home"][room] == pytest.approx(chosen[room], abs=0.05) for room in wanted["home"])
    assert all(wanted["away"][room] < wanted["home"][room] - 1 for room in wanted["home"])


def test_network_summary_is_bounded_and_carries_no_entity_ids():
    _eng, outs, _Y = replay.replay(1 / 24, 3600)
    network = replay.network_summary({**outs[0]["network"], "history": [0] * 10_000})
    assert set(network) == {"nodes", "edges", "T_out", "T_attic", "H_tr"}
    assert {"Living room", "kitchen"} <= {node["name"] for node in network["nodes"]}
    assert all(set(edge) == {"a", "b", "G", "kind", "flow"} for edge in network["edges"])
    text = json.dumps(network)
    assert len(text) < 20_000
    assert not re.search(r"\b(sensor|climate|switch|number|person|binary_sensor)\.", text)
    assert replay.network_summary(None) is None


def test_next_prediction_uses_the_replay_step():
    # the plan is in 15-minute steps: an hourly replay compares with the fourth, not the first
    plan = [[20.0, 20.1, 20.2, 20.3, 20.4], [18.0, 18.1, 18.2, 18.3, 18.4], [9, 9, 9, 9, 9]]
    assert replay.next_prediction(plan, 2, 3600).tolist() == [20.4, 18.4]
    assert replay.next_prediction(plan, 2, 900).tolist() == [20.1, 18.1]
    assert replay.next_prediction(plan, 2, 7200).tolist() == [20.4, 18.4]
    assert replay.next_prediction([[20.0]], 1, 3600) is None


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


def test_live_feed_contains_case_digest_and_bounded_capability_telemetry(tmp_path):
    case = _capability_case()
    goals = tmp_path / "goals.json"
    goals.write_text(json.dumps(case))
    live = tmp_path / "live.jsonl"
    out = tmp_path / "report.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), ROOT])
    env["MOPRECONT_REPLAY_GOALS"] = str(goals)
    result = subprocess.run(
        [sys.executable, "-m", "bench.replay", "--days", "0.0416666666667",
         "--step-s", "3600", "--live", str(live), "--out", str(out)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rec = json.loads(live.read_text().splitlines()[0])
    assert rec["case_sha256"] == simcase.case_digest(case)
    assert set(rec["device_telemetry"]) == {"dhw", "ventilation", "cooling", "blinds"}
    assert len(rec["device_telemetry"]["ventilation"]["engine"]["plan_head"]) == 24
    assert "tank_pred" not in rec["device_telemetry"]["dhw"]["engine"]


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
    assert "devices: { ...currentCase.devices, battery, ev, ...deviceControlsPayload() }" in html


def test_ui_exposes_generic_capability_controls_and_readback():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for element in ("g-dhw_enabled", "g-dhw_plan_enabled", "g-dhw_ready_by", "g-dhw_showers",
                    "g-ventilation_enabled", "g-ventilation_air_mode", "g-ventilation_co2_guard_ppm",
                    "g-ventilation_rh_guard_delta", "g-cooling_enabled", "g-cooling_cv_mode",
                    "g-cooling_dew_margin_k", "g-blinds_enabled", "g-blinds_zone",
                    "g-blinds_night_closed", "device-readback"):
        assert f'id="{element}"' in html
    assert "const DEVICE_FIELDS = {" in html
    assert "loadDeviceControls();" in html
    assert "renderDeviceTelemetry(last.device_telemetry, !!last.realized?.mpc?.devices)" in html
    assert "measured is what the devices of the simulated building did with it" in html
    assert "nothing answers in this run" in html and "no real device is read or written" in html


def test_ui_exposes_every_control_of_heatmind_and_its_own_pages():
    """The cards are built from the server's table, so a new control needs no change to the page."""
    with open(os.path.join(ROOT, "bench", "replay_live.html"), encoding="utf-8") as f:
        html = f.read()
    for marker in ('id="controls-card"', 'data-tabs="goals"><div class="device-h"><h2>Learning', "Time programme per room", "/app/moments",
                   "heating_curve", "learn_days", "schedules", 'id="tab-heatmind"', 'id="learn-readback"'):
        assert marker in html, marker
    from bench import serve
    told = serve.case_response(simcase.default_case())["controls"]
    names = {e for group in told for e in group["controls"]} if isinstance(told, list) else set(told)
    assert names == set(simcase.case_controls())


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
    for element in ("outlook-status", "c-outlook", "outlook-daily", "c-outlook-battery",
                    "outlook-battery", "outlook-battery-reasons", "outlook-pareto",
                    "outlook-tradeoff", "outlook-risks"):
        assert f'id="{element}"' in html
    assert "7-day outlook — hourly ensemble plan, not realized savings" in html
    assert "renderOutlook();" in html
    assert 'o.load?.p50?.length ?? 0' in html
    assert "planned battery economics; not realized savings or measured SoC" in html
    assert "plan terms, not realized savings or comfort" in html
    assert "not measured comfort, realized savings or an autonomy guarantee" in html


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
                    "b-lumped-fit", "b-run", "b-sweep-scenarios", "b-sweep", "b-runs",
                    "b-status", "b-kpis", "b-log-base", "b-log-mpc", "b-report"):
        assert f'id="{element}"' in html
    assert 'boptestRequest("/api/boptest/options")' in html
    assert 'boptestRequest("/api/boptest/run"' not in html
    assert 'startBoptestJob("/api/boptest/run"' in html
    assert 'startBoptestJob("/api/boptest/sweep"' in html
    assert "loadBoptestOptions(); refreshBoptestRuns();" in html
    assert "renderBoptestRun(data.run)" in html
    assert "Authorization" not in html


def test_ui_exposes_multi_run_comparison_and_png_export():
    with open(os.path.join(ROOT, "bench", "replay_live.html")) as f:
        html = f.read()
    for element in ("b-compare-runs", "b-compare", "b-compare-status", "b-compare-kpis",
                    "b-compare-details", "b-export-json", "b-export-png"):
        assert f'id="{element}"' in html
    assert '"/api/boptest/compare?ids="' in html
    assert "BOPTEST_COMPARE_LIMIT = 10" in html
    assert 'toDataURL("image/png")' in html
    assert "different case_key values are side-by-side and never summed" in html
    assert "plan_horizon_kpi = not realized savings" in html
    assert "shared_measured = no counterfactual comfort delta" in html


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
