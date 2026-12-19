import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "bench" / "replay_live.html").read_text()
SCRIPT = HTML.split("<script>", 1)[1].split("</script>", 1)[0]


def _node(args, timeout=20):
    return subprocess.run(["node", *args], capture_output=True, text=True, timeout=timeout)


def test_playback_controls_are_separate_from_live_simulation():
    for element in ("btn-playback", "playback-speed", "playback-scrubber", "btn-playback-live", "playback-status"):
        assert f'id="{element}"' in HTML
    assert 'id="btn-pause"' in HTML
    assert "setInterval(playbackTick, 100)" in SCRIPT
    assert SCRIPT.count("drawCursor(x,") >= 9
    for token in ('"cost_base", V("--base")', '"cost_plan", V("--plan")',
                  '"grid_base_w", V("--base")', '"grid_w", V("--grid")'):
        assert token in SCRIPT
    plan = SCRIPT.split("// ---- plan horizon", 1)[1].split("// ---- active modes", 1)[0]
    assert "drawCursor" not in plan
    toggle = SCRIPT.split("function togglePlayback()", 1)[1].split("function playbackTick()", 1)[0]
    assert "fetch" not in toggle


def test_playback_math_and_javascript_syntax(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is only needed for the inline UI checks")
    path = tmp_path / "replay-live.js"
    path.write_text(SCRIPT)
    result = _node(["--check", str(path)])
    assert result.returncode == 0, result.stderr
    utils = SCRIPT[SCRIPT.index("function makeWindow"):SCRIPT.index("function timelineRows")]
    checks = r"""
const assert = require("assert");
const rows = [{k:0,t:0,n:3},{k:1,t:3600,n:3},{k:2,t:7200,n:3}];
assert.strictEqual(clampPlaybackIndex(-2, 3), 0);
assert.strictEqual(clampPlaybackIndex(9, 3), 2);
assert.strictEqual(clampPlaybackIndex(0, 0), null);
assert.strictEqual(rowIndexAtTime(rows, -1), 0);
assert.strictEqual(rowIndexAtTime(rows, 1800), 0);
assert.strictEqual(rowIndexAtTime(rows, 3600), 1);
assert.strictEqual(rowIndexAtTime(rows, 99999), 2);
assert.strictEqual(playbackTargetIndex(rows, 0, 0.5, 1), 0);
assert.strictEqual(playbackTargetIndex(rows, 0, 1, 1), 1);
assert.strictEqual(playbackTargetIndex(rows, 0, 1, 24), 2);
assert.deepStrictEqual(followCursorWindow({lo:2,hi:5}, 4, 0, 10), {lo:2,hi:5});
assert.deepStrictEqual(followCursorWindow({lo:2,hi:5}, 0, 0, 10), {lo:0,hi:3});
assert.deepStrictEqual(followCursorWindow({lo:2,hi:5}, 8, 0, 10), {lo:5,hi:8});
const yearRows = Array.from({length:201}, (_, k) => ({k, t:k * 3600}));
assert.deepStrictEqual(followLiveWindow(yearRows, 24), {lo:176, hi:200});
assert.deepStrictEqual(followLiveWindow(yearRows, 168), {lo:32, hi:200});
assert.deepStrictEqual(followLiveWindow(yearRows.slice(0, 10), 24), {lo:0, hi:9});
assert.strictEqual(followLiveWindow([], 24), null);
"""
    result = _node(["-e", utils + checks])
    assert result.returncode == 0, result.stderr


DOM_SMOKE = r"""
const assert = require("assert");
const calls = [];
class Element {
  constructor(id) {
    this.id = id; this.style = {}; this.textContent = ""; this.innerHTML = "";
    this.value = ""; this.checked = false; this.disabled = false; this.max = "";
    this.clientWidth = 800; this.clientHeight = 100; this.width = 800; this.height = 100;
    this.firstElementChild = {style:{}}; this.attributes = {};
    this.children = []; this.options = []; this.selectedOptions = [];
    this.download = ""; this.href = ""; this.clicked = false;
    this.classList = {toggle(){}};
  }
  addEventListener() {}
  setPointerCapture() {}
  releasePointerCapture() {}
  hasPointerCapture() { return false; }
  focus() {}
  reportValidity() { return true; }
  getBoundingClientRect() { return {left:0}; }
  getContext() {
    const noop = () => {};
    return {setTransform:noop,clearRect:noop,beginPath:noop,moveTo:noop,lineTo:noop,stroke:noop,
      fillText:noop,fillRect:noop,setLineDash:noop,closePath:noop,fill:noop,save:noop,
      translate:noop,rotate:noop,restore:noop};
  }
  querySelectorAll() { return []; }
  append(child) { this.children.push(child); this.options.push(child); }
  cloneNode() {
    const copy = new Element(this.id);
    copy.value = this.value; copy.textContent = this.textContent; copy.disabled = this.disabled;
    return copy;
  }
  click() { this.clicked = true; }
  toDataURL(type) { this.dataType = type; return "data:image/png;base64,c21va2U="; }
  setAttribute(k, v) { this.attributes[k] = v; }
  getAttribute(k) { return this.attributes[k]; }
}
const elements = new Map(), created = [];
global.document = {
  documentElement: {},
  getElementById(id) { if (!elements.has(id)) elements.set(id, new Element(id)); return elements.get(id); },
  createElement(tag) { const element = new Element("created"); element.tagName = tag; created.push(element); return element; },
};
global.window = global;
global.devicePixelRatio = 1;
global.addEventListener = () => {};
global.getComputedStyle = () => ({getPropertyValue:() => "#8fa1b3"});
global.setTimeout = () => 0;
global.setInterval = fn => { global.playbackTimer = fn; return 1; };
global.fetch = (url, options) => { calls.push({url, method:(options && options.method) || "GET", body:(options && options.body) || null}); return new Promise(() => {}); };
"""


def test_playback_dom_canvas_smoke(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is only needed for the inline UI checks")
    checks = r"""
function row(k) {
  return {k, n:3, t:1767225600 + k * 3600, measured:{"Living room":20 + k * .1},
    setpoints:{"Living room":21}, goals:{setpoints:{"Living room":21},presence:"home"},
    grid_w:100 + k, grid_base_w:120 + k, base:400, hp_meas_w:500, hp_el_w:300, hp_base_w:350,
    hp_th_w:1000, ev_w:0, bat_p:0, solar:0, fuse_w:17250, soc_pct:50, cost_plan:1 + k,
    cost_base:2 + k, price:.3, t_out:5, cop_now:3, tw_now:35, rmse_all:.1, rmse:[.1], res:[0],
    kpi:{}, viol:{}, elapsed_s:k + 1, lower:[19], upper:[23], battery_telemetry:null};
}
data = [row(0), row(1), row(2)]; lastLen = 3; doneRow = null; rooms = [];
plan = {k:2, t:1767225600 + 2 * 3600, outlook:{t:1767225600 + 2 * 3600, t0:1767225600 + 2 * 3600,
  step_s:3600, n:2, members:4, seconds:1.2, week_loaded:true, alerts:[], plan_h:36,
  load:{p10:[80, 90], p50:[100, 110], p90:[120, 130]},
  daily:[{date:"2026-01-01", partial:false, p10:2, p50:2.4, p90:3, cost:1.23}],
  battery:{soc_kwh:[4, 4.5], floor_kwh:[1, 1.2], plan_w:[500, -250], reasons:["charge: test", "discharge: test"],
    cap_kwh:10, end_soc_kwh:4.5, week_saving_eur:1.23, cost_without_eur:5, cost_with_eur:3.77,
    mode:"bill", backup_hours:2, reserve_ev_kwh:1, reserve_flex_kwh:.5, grid_cap_w:4000,
    tradeoff:{current:{trading:.5, safety_pct:10}, points:[{trading:.5, safety_pct:10, saving_eur:1.23, kept_kwh:1, backup_h:2, cycles:.4}]}},
  pareto:{rows:[{profile:"Balans", active:true, kwh:16.49, energie:2.48, kh_onder:0, kh_voorkeur:1.11, kh_boven:0, starts:1, co2_max:null}]},
  cold_snap:{strength:.5, min_p10:-3.2, at_h:24, drop_k:4.2},
  comfort_alerts:[{name:"Living room", date:"2026-01-01", min_p10:17.9, sp:19}],
  autonomy:{coast_h:8.2, hours:3.5, hours_noheat:2, t_min:17, battery_kwh:4},
  island:[{date:"2026-01-01", coast_h_p50:8.2, coast_h_p10:7.5, hours_p50:3.5, hours_p10:2}]}};
roomCardsBuilt = false; timeWindow = null; playbackIndex = null; playbackPlaying = false;
render();
assert.strictEqual(timelineRows().length, 3);
assert($("outlook-status").textContent.includes("2 h"));
assert($("outlook-status").textContent.includes("4 members"));
assert($("outlook-daily").textContent.includes("2.4"));
assert($("outlook-daily").textContent.includes("€1.23"));
assert($("outlook-battery").textContent.includes("planned saving 1.23"));
assert($("outlook-battery-reasons").textContent.includes("charge: test"));
assert($("outlook-pareto").textContent.includes("Balans *"));
assert($("outlook-pareto").textContent.includes("not realized savings or comfort"));
assert($("outlook-tradeoff").textContent.includes("kept 1.0 kWh"));
assert($("outlook-risks").textContent.includes("cold snap"));
assert($("outlook-risks").textContent.includes("Living room"));
assert($("outlook-risks").textContent.includes("autonomy now"));
assert($("outlook-risks").textContent.includes("grid failure at day start"));
plan.outlook.load = null;
renderOutlook();
assert($("outlook-battery-reasons").textContent.includes("discharge: test"));
assert($("outlook-pareto").textContent.includes("Balans *"));
data[0].ev_telemetry = {case_id:"dom", schema_version:1,
  settings:{enabled:true, mode:"now", connected:true, target_pct:80, min_pct:30, ready:"07:30", days:[true,true,true,true,true,true,true]},
  engine:{control:true, connected:true, soc:34.8, amps_cmd:16, amps_set:10.43, power_w:7200, fuse_limited:false, cmd:{entity:"number.ev_charger_current", amps:16}},
  charge:{reason:"charge now (mode now)", need_kwh:0}};
playbackIndex = 0; render();
assert($("ev-readback").textContent.includes("requested 16 A"));
assert($("ev-readback").textContent.includes("measured 10.43 A / 7200 W"));
assert($("ev-readback").textContent.includes("no real charger I/O"));
playbackIndex = 1; render();
assert.strictEqual($("k-cycle").textContent, "2 / 3");
assert($("time-window-label").textContent.includes("cursor"));
timeWindow = {lo:0,hi:0}; playbackIndex = 2; render();
assert(timeWindow.hi >= 2 && timeWindow.lo <= 2);
timeWindow = null; playbackIndex = 0; playbackSpeed = 24; togglePlayback();
assert.strictEqual(playbackPlaying, true);
playbackLastTick = Date.now() - 1000; playbackTick();
assert.strictEqual(playbackIndex, 2);
assert.strictEqual(playbackPlaying, false);
$("btn-playback-live").onclick();
assert.strictEqual(playbackIndex, null);
$("playback-scrubber").value = "1"; $("playback-scrubber").oninput();
assert.strictEqual(playbackIndex, 1);
assert.strictEqual(playbackPlaying, false);
data = Array.from({length:30}, (_, k) => ({...row(k), n:30})); lastLen = 30;
playbackIndex = null; timeWindow = null;
$("follow-window").value = "24"; $("follow-window").onchange();
assert.strictEqual(followHours, 24);
assert.deepStrictEqual(timeWindow, {lo:5, hi:29});
data.push({...row(30), n:30}); lastLen = 31; render();
assert.deepStrictEqual(timeWindow, {lo:6, hi:30});
$("btn-window-reset").onclick();
assert.strictEqual(followHours, 0);
assert.strictEqual(timeWindow, null);
const researchComparison = {
  runs:[
    {run_id:"a".repeat(16), case_name:"variant A", source:"replay", report_ok:true,
      contract_meta:{cost_basis:"plan_horizon_kpi", thermal_trajectories:"shared_measured"},
      contract_cost:{base:3, mpc:2, delta:-1, unit:"EUR", basis:"plan_horizon_kpi"},
      electric_energy:{base:10, mpc:8, delta:-2, unit:"kWh", basis:"realized_electric"},
      comfort:{comparable:false, reason:"base and MPC share measured temperatures; no counterfactual comfort delta"},
      warnings:["endpoint warning"]},
    {run_id:"b".repeat(16), case_name:"variant B", source:"replay", report_ok:true,
      contract_meta:{cost_basis:"plan_horizon_kpi", thermal_trajectories:"shared_measured"},
      contract_cost:{base:4, mpc:3, delta:-1, unit:"EUR", basis:"plan_horizon_kpi"},
      electric_energy:{base:11, mpc:9, delta:-2, unit:"kWh", basis:"realized_electric"},
      comfort:{comparable:false, reason:"base and MPC share measured temperatures; no counterfactual comfort delta"},
      warnings:[]}
  ],
  aggregate:null,
  aggregation:{status:"side_by_side", reason:"different case_key values; runs are compared individually and never summed"}
};
renderBoptestComparison(researchComparison);
assert($("b-compare-status").textContent.includes("side_by_side"));
assert($("b-compare-details").textContent.includes("plan_horizon_kpi"));
assert($("b-compare-details").textContent.includes("endpoint warning"));
assert($("b-compare-details").textContent.includes("no counterfactual comfort delta"));
assert.strictEqual($("b-compare-kpis").children.length, 2);
assert.strictEqual($("b-export-json").disabled, false);
assert.strictEqual($("b-export-png").disabled, false);
exportBoptestComparisonJson();
exportBoptestComparisonPng();
const jsonLink = created.find(element => element.download.endsWith(".json"));
const pngLink = created.find(element => element.download.endsWith(".png"));
const exportCanvas = created.find(element => element.tagName === "canvas" && element.width === 1920);
assert(jsonLink.clicked && jsonLink.href.startsWith("data:application/json"));
assert(decodeURIComponent(jsonLink.href).includes("side_by_side"));
assert(pngLink.clicked && pngLink.href.startsWith("data:image/png"));
assert.strictEqual(exportCanvas.dataType, "image/png");
const aggregatedComparison = {...researchComparison, aggregation:{status:"aggregated"}, aggregate:{
  run_count:2, cost_basis:"plan_horizon_kpi", thermal_trajectories:"shared_measured",
  contract_cost:{base:6, mpc:4, delta:-2, unit:"EUR", basis:"plan_horizon_kpi"},
  electric_energy:{base:21, mpc:17, delta:-4, unit:"kWh", basis:"realized_electric"},
  comfort:{comparable:false, reason:"aggregate shares measured temperatures; no counterfactual comfort delta"}}};
renderBoptestComparison(aggregatedComparison);
assert($("b-compare-details").textContent.includes("aggregate · 2 identical-case runs"));
assert($("b-compare-details").textContent.includes("energy: 21.00 → 17.00 kWh"));
assert($("b-compare-details").textContent.includes("aggregate shares measured temperatures"));
drawBoptestComparisonCard(aggregatedComparison);
renderBoptestComparison({runs:[{run_id:"c".repeat(16), case_name:"FMU variant", source:"boptest", report_ok:true,
  contract_meta:{cost_basis:"realized_electric", thermal_trajectories:"independent"},
  report_cost:{base:10, mpc:8, delta:-2, unit:"EUR", basis:"boptest_env_total"},
  energy:{base:12, mpc:10, delta:-2, unit:"kWh", basis:"boptest_env_total"},
  comfort:{comparable:true, under:{base:4, mpc:3, delta:-1, unit:"Kh"}, over:{base:2, mpc:1, delta:-1, unit:"Kh"}},
  warnings:[]}], aggregate:null, aggregation:{status:"single_run"}});
assert($("b-compare-details").textContent.includes("realized_electric · independent"));
assert($("b-compare-details").textContent.includes("under 4.00 → 3.00 Kh"));
drawBoptestComparisonCard(boptestComparison);
$("b-compare-runs").selectedOptions = Array.from({length:11}, (_, i) => ({value:String(i)}));
compareBoptestRuns();
assert($("b-compare-status").textContent.includes("select 1–10"));
assert(calls.every(call => call.method !== "POST"));
$("b-testcase").value = "twozone_apartment_hydronic";
$("b-start-day").value = "2"; $("b-ident-days").value = "0.5"; $("b-eval-days").value = "0.25";
$("b-step").value = "3600"; $("b-gate").checked = false; $("b-no-fit").checked = true;
$("b-sweep-scenarios").selectedOptions = Array.from({length:5}, (_, i) => ({value:`scenario-${i}`}));
const callCount = calls.length;
$("b-sweep").onclick();
assert($("b-status").textContent.includes("select 1–4"));
assert.strictEqual(calls.length, callCount);
$("b-sweep-scenarios").selectedOptions = [{value:"custom_cold_week"}, {value:"official_constant"}];
$("b-sweep").onclick();
const sweepCall = calls.at(-1);
assert.strictEqual(sweepCall.url, "/api/boptest/sweep");
assert.strictEqual(sweepCall.method, "POST");
const sweepBody = JSON.parse(sweepCall.body);
assert.strictEqual(sweepBody.testcase, "twozone_apartment_hydronic");
assert.deepStrictEqual(sweepBody.variants.map(variant => variant.scenario), ["custom_cold_week", "official_constant"]);
assert(sweepBody.variants.every(variant => variant.start_day === 2 && variant.ident_days === 0.5 &&
  variant.eval_days === 0.25 && variant.step === 3600 && variant.gate === false && variant.no_fit === true &&
  !("testcase" in variant)));
(async () => {
  boptestJob = "0123456789abcdef";
  global.fetch = async (url, options) => {
    calls.push({url, method:(options && options.method) || "GET", body:(options && options.body) || null});
    if (url.startsWith("/api/boptest/job")) return {ok:true, json:async () => ({ok:true, job:{
      job_id:"0123456789abcdef", status:"complete", run_ids:["a".repeat(16), "b".repeat(16)],
      comparison:researchComparison, config:{testcase:"twozone_apartment_hydronic", variants:[{}, {}]},
    }})};
    if (url.startsWith("/api/boptest/runs")) return {ok:true, json:async () => ({ok:true, runs:[], total:0})};
    throw new Error(`unexpected fetch ${url}`);
  };
  await pollBoptestJob();
  assert.strictEqual(boptestJob, null);
  assert($("b-status").textContent.includes("sweep 0123456789abcdef · complete · 2 runs"));
  assert($("b-compare-status").textContent.includes("side_by_side"));
  assert.strictEqual($("b-export-json").disabled, false);
  assert.strictEqual($("b-export-png").disabled, false);
  console.log("playback DOM smoke ok");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = _node(["-e", DOM_SMOKE + SCRIPT + checks])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "playback DOM smoke ok" in result.stdout
