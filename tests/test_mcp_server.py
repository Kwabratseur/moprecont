import http.client
import json
import os
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from bench.boptest_env import BOPTEST_TAG
from bench.mcp_client import MCPClient, MCPError, main as client_main
from bench.mcp_common import PROTOCOL_VERSION, ensure_token, load_token
from bench.mcp_server import (
    Handler, MCPServer, ReplayRunner, ToolError, validate_boptest_args, validate_boptest_sweep_args,
)
from moprecont import simcase


@pytest.fixture
def mcp(tmp_path):
    token = ensure_token(tmp_path)
    runner = ReplayRunner(tmp_path)
    server = MCPServer(("127.0.0.1", 0), Handler, runner, token)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield SimpleNamespace(server=server, runner=runner, token=token,
                          port=server.server_address[1], data=tmp_path)
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def request(mcp, payload=None, method="POST", auth=True, headers=None, path="/mcp", raw=None):
    request_headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": PROTOCOL_VERSION,
    }
    if auth:
        request_headers["Authorization"] = f"Bearer {mcp.token}"
    request_headers.update(headers or {})
    body = raw if raw is not None else json.dumps(payload or {
        "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {},
    })
    connection = http.client.HTTPConnection("127.0.0.1", mcp.port, timeout=10)
    connection.request(method, path, body=body, headers=request_headers)
    response = connection.getresponse()
    response_body = response.read().decode()
    result = response.status, {k.lower(): v for k, v in response.getheaders()}, response_body
    connection.close()
    return result


def rpc(method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if request_id is not None:
        message["id"] = request_id
    return message


def tool_call(name, arguments=None):
    return rpc("tools/call", {"name": name, "arguments": arguments or {}})


def fake_boptest_process(monkeypatch, returncode=0, gate_passed=True):
    calls = []

    class Process:
        pid = 1234

        def __init__(self, command):
            self.command = command
            self.returncode = returncode

        def wait(self, timeout):
            def argument(name):
                return self.command[self.command.index(name) + 1]

            start_day = float(argument("--start-day"))
            ident_days = float(argument("--ident-days"))
            eval_days = float(argument("--eval-days"))
            step = float(argument("--step"))
            start = (start_day + ident_days) * 86400
            count = int(eval_days * 86400 / step)
            baseline, mpc = [], []
            for index in range(count):
                common = {
                    "t": start + (index + 1) * step,
                    "T": [20.0 + index * 0.01, 21.0 + index * 0.01],
                    "q": 1000.0,
                    "t_set": [21.0, 21.0],
                    "price": 0.3,
                }
                baseline.append({**common, "P": 100.0})
                mpc.append({**common, "P": 80.0, "sp": [21.0, 21.0], "sup": 35.0})
            passed = gate_passed
            report = {
                "testcase": argument("--testcase"),
                "scenario": {"name": argument("--scenario"), "tags": []},
                "start_day": start_day, "ident_days": ident_days,
                "eval_days": eval_days, "step_s": step,
                "baseline": {"energy_kwh": 12.0, "kwh": 10.0, "cost_eur": 10.0,
                             "kh_under": 4.0, "kh_over": 2.0},
                "mpc": {"energy_kwh": 10.0, "kwh": 8.0, "cost_eur": 8.0,
                        "kh_under": 3.0, "kh_over": 1.0},
                "delta_energy_pct": -10.0,
                "delta_cost_pct": -20.0 if passed else 20.0,
                "ok": passed,
                "logs": {"baseline": baseline, "mpc": mpc},
            }
            if "--gate" in self.command:
                report["gate"] = {"limit_delta_cost_pct": 0.0, "passed": passed}
            output = Path(argument("--out"))
            output.write_text(json.dumps(report))
            return self.returncode

    def popen(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return Process(command)

    monkeypatch.setattr("bench.mcp_server.subprocess.Popen", popen)
    return calls


def test_token_is_private_and_reused(tmp_path):
    token = ensure_token(tmp_path)
    assert len(token) >= 32
    assert ensure_token(tmp_path) == token
    assert load_token(tmp_path) == token
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "mcp_token").stat().st_mode) == 0o600
    with pytest.raises(RuntimeError, match="missing"):
        load_token(tmp_path / "absent")


def test_authentication_origin_host_and_methods(mcp):
    status, headers, _ = request(mcp, auth=False)
    assert status == 401
    assert headers["www-authenticate"].startswith("Bearer")
    status, _, _ = request(mcp, headers={"Authorization": "Bearer wrong"})
    assert status == 401
    status, _, _ = request(mcp, headers={"Host": "example.com"})
    assert status == 403
    status, _, _ = request(mcp, headers={"Origin": "http://example.com"})
    assert status == 403
    status, headers, _ = request(mcp, method="GET")
    assert status == 405
    assert headers["allow"] == "POST"
    status, headers, _ = request(mcp, method="DELETE")
    assert status == 405
    assert headers["allow"] == "POST"


def test_http_and_protocol_validation(mcp):
    status, _, _ = request(mcp, headers={"Accept": "application/json"})
    assert status == 400
    status, _, _ = request(mcp, headers={"Content-Type": "text/plain"})
    assert status == 400
    status, _, _ = request(mcp, headers={"MCP-Protocol-Version": "2025-03-26"})
    assert status == 400
    status, _, _ = request(mcp, raw="not json")
    assert status == 400
    status, _, _ = request(mcp, path="/other")
    assert status == 404


def test_initialize_notification_list_and_ping(mcp):
    status, _, body = request(mcp, rpc("initialize", {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "1"},
    }))
    assert status == 200
    result = json.loads(body)["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSION
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "moprecont"
    status, _, body = request(mcp, rpc("notifications/initialized", request_id=None))
    assert status == 202
    assert body == ""
    status, _, body = request(mcp)
    tools = json.loads(body)["result"]["tools"]
    assert [tool["name"] for tool in tools] == [
        "scenarios_list", "replay_run", "boptest_run", "boptest_sweep", "boptest_progress", "boptest_stop",
        "runs_list", "run_get", "runs_compare", "house_get", "what_if_run", "what_if_get",
    ]
    by_name = {tool["name"]: tool for tool in tools}
    assert by_name["replay_run"]["inputSchema"]["additionalProperties"] is False
    assert set(by_name["replay_run"]["inputSchema"]["properties"]) == {
        "days", "step_s", "workers", "seed", "scenario", "thermal",
    }
    assert set(by_name["run_get"]["inputSchema"]["properties"]) == {
        "run_id", "include_report", "series_offset", "series_limit",
    }
    assert by_name["boptest_run"]["inputSchema"]["required"] == ["testcase"]
    assert by_name["boptest_run"]["annotations"]["openWorldHint"] is True
    sweep = by_name["boptest_sweep"]["inputSchema"]
    assert sweep["required"] == ["testcase", "variants"]
    assert sweep["properties"]["variants"]["maxItems"] == 4
    assert "testcase" not in sweep["properties"]["variants"]["items"]["properties"]
    status, _, body = request(mcp, rpc("ping"))
    assert status == 200
    assert json.loads(body)["result"] == {}


def test_reusable_client_uses_authenticated_mcp_boundary(mcp):
    client = MCPClient(f"http://127.0.0.1:{mcp.port}/mcp", mcp.data, timeout=10)
    listed = client.result("tools/list", {})
    assert "boptest_run" in {tool["name"] for tool in listed["tools"]}
    scenarios = client.tool("scenarios_list", {})
    assert "custom_cold_week" in scenarios["scenarios"]
    with pytest.raises(MCPError, match="days"):
        client.tool("replay_run", {"days": 0})


def test_tool_validation_and_scenarios(mcp):
    status, _, body = request(mcp, tool_call("not_a_tool"))
    assert status == 200
    assert json.loads(body)["error"]["code"] == -32602
    for arguments in ({"path": "/tmp/x"}, {"scenario": "not_a_scenario"},
                      {"workers": 8}, {"days": 0, "step_s": 3600}):
        _, _, body = request(mcp, tool_call("replay_run", arguments))
        result = json.loads(body)["result"]
        assert result["isError"] is True
    _, _, body = request(mcp, tool_call("scenarios_list", {"unexpected": True}))
    assert json.loads(body)["result"]["isError"] is True
    for name, arguments in (
        ("runs_list", {"limit": 0}),
        ("run_get", {"run_id": "../0123456789abc"}),
        ("run_get", {"run_id": "0123456789abcdef", "series_limit": 501}),
        ("runs_compare", {"run_ids": []}),
        ("runs_compare", {"run_ids": ["0123456789abcdef", "0123456789abcdef"]}),
        ("boptest_run", {}),
        ("boptest_run", {"testcase": "not_a_case"}),
        ("boptest_run", {"testcase": "bestest_air", "step": 1000}),
        ("boptest_run", {"testcase": "bestest_air", "eval_days": 8}),
        ("boptest_run", {"testcase": "bestest_air", "start_day": 364}),
        ("boptest_run", {"testcase": "bestest_air", "gate": "yes"}),
        ("boptest_run", {"testcase": "bestest_air", "fit_candidate": "invalid"}),
        ("boptest_run", {"testcase": "bestest_air", "path": "/tmp/x"}),
        ("boptest_sweep", {}),
        ("boptest_sweep", {"testcase": "bestest_air", "variants": []}),
        ("boptest_sweep", {"testcase": "bestest_air", "variants": [1]}),
        ("boptest_sweep", {"testcase": "bestest_air", "variants": [{} for _ in range(5)]}),
        ("boptest_sweep", {"testcase": "bestest_air", "variants": [{"testcase": "bestest_air"}]}),
        ("boptest_sweep", {"testcase": "bestest_air", "variants": [{"path": "/tmp/x"}]}),
    ):
        _, _, body = request(mcp, tool_call(name, arguments))
        assert json.loads(body)["result"]["isError"] is True
    _, _, body = request(mcp, tool_call("scenarios_list"))
    result = json.loads(body)["result"]
    assert result["isError"] is False
    assert "custom_cold_week" in result["structuredContent"]["scenarios"]


def test_real_replay_returns_contract_and_leaks_no_token(mcp):
    status, _, body = request(mcp, tool_call("replay_run", {
        "days": 0.0416666666667, "step_s": 3600, "workers": 1, "seed": 7,
    }))
    assert status == 200
    result = json.loads(body)["result"]
    assert result["isError"] is False, result
    content = result["structuredContent"]
    assert content["report"]["ok"] is True
    assert content["contract_steps"] == 1
    assert content["contract_meta"]["contract_version"] == "1.1"
    assert content["contract_meta"]["source"] == "replay"
    run_dir = mcp.data / "runs" / content["run_id"]
    for relative in content["files"].values():
        assert not Path(relative).is_absolute()
        assert ".." not in Path(relative).parts
        assert (mcp.data / relative).is_file()
    contract = [json.loads(line) for line in (run_dir / "contract.jsonl").read_text().splitlines()]
    assert contract[0]["meta"]["case"] == content["run_id"]
    assert len(contract) == 2
    assert len(content["case_key"]) == 64 and len(content["case_sha256"]) == 64
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "complete" and manifest["case_key"] == content["case_key"]
    assert manifest["case_sha256"] == content["case_sha256"]
    assert manifest["config"]["outlook"] is False
    assert manifest["config"]["thermal"] is False
    assert mcp.token not in body

    _, _, listed_body = request(mcp, tool_call("runs_list"))
    listed = json.loads(listed_body)["result"]["structuredContent"]
    assert listed["total"] == 1 and listed["runs"][0]["run_id"] == content["run_id"]
    assert listed["runs"][0]["status"] == "complete"
    _, _, get_body = request(mcp, tool_call("run_get", {
        "run_id": content["run_id"], "include_report": False, "series_limit": 1,
    }))
    got = json.loads(get_body)["result"]["structuredContent"]
    assert "report" not in got and got["series"]["total"] == 1
    assert len(got["series"]["steps"]) == 1
    _, _, compare_body = request(mcp, tool_call("runs_compare", {"run_ids": [content["run_id"]]}))
    compared = json.loads(compare_body)["result"]["structuredContent"]
    assert compared["runs"][0]["contract_cost"]["basis"] == "plan_horizon_kpi"
    assert compared["runs"][0]["comfort"]["comparable"] is False
    for response_body in (listed_body, get_body, compare_body):
        assert mcp.token not in response_body
    assert mcp.token not in (mcp.data / "mcp_audit.jsonl").read_text()
    assert mcp.token not in (run_dir / "replay.log").read_text()


def test_identical_real_replays_share_case_key_and_aggregate(mcp):
    first = mcp.runner.replay(0.0416666666667, 3600, 1, 7, None)
    second = mcp.runner.replay(0.0416666666667, 3600, 1, 7, None)
    assert first["run_id"] != second["run_id"]
    assert first["case_key"] == second["case_key"]
    assert first["case_sha256"] == second["case_sha256"]
    compared = mcp.runner.registry.compare([first["run_id"], second["run_id"]])
    assert compared["aggregate"]["run_count"] == 2
    assert compared["aggregate"]["case_key"] == first["case_key"]
    assert compared["aggregate"]["contract_cost"]["base"] == pytest.approx(
        2 * compared["runs"][0]["contract_cost"]["base"]
    )


def test_replay_case_key_covers_full_device_settings(mcp):
    first = mcp.runner.replay(0.0416666666667, 3600, 1, 7, None)
    case = simcase.default_case()
    case["devices"]["dhw"]["ready_by"] = "19:00"
    (mcp.data / "goals.json").write_text(json.dumps(case))
    second = mcp.runner.replay(0.0416666666667, 3600, 1, 7, None)
    assert first["case_sha256"] != second["case_sha256"]
    assert first["case_key"] != second["case_key"]


def test_thermal_replay_mcp_marks_realized_independent_semantics(mcp):
    result = mcp.runner.replay(0.0416666666667, 3600, 1, 7, None, thermal=True)
    assert result["contract_meta"]["cost_basis"] == "realized_electric"
    assert result["contract_meta"]["thermal_trajectories"] == "independent"
    assert result["report"]["thermal"]["mode"] == "independent"
    manifest = json.loads((mcp.data / "runs" / result["run_id"] / "run.json").read_text())
    assert manifest["config"]["thermal"] is True
    compared = mcp.runner.registry.compare([result["run_id"]])["runs"][0]
    assert compared["report_cost"]["basis"] == "realized_electric"
    assert compared["comfort"]["comparable"] is True
    with pytest.raises(ToolError, match="workers=1"):
        mcp.runner.replay(0.0416666666667, 3600, 2, 7, None, thermal=True)


def test_replay_case_scenario_is_recorded_in_mcp_manifest(mcp):
    (mcp.data / "goals.json").write_text(json.dumps({"scenario": "official_constant"}))
    result = mcp.runner.replay(0.0416666666667, 3600, 1, 7, None)
    assert result["case_name"] == "official_constant"
    assert result["report"]["scenario"]["name"] == "official_constant"
    manifest = json.loads((mcp.data / "runs" / result["run_id"] / "run.json").read_text())
    assert manifest["case_name"] == "official_constant"
    assert manifest["config"]["scenario"] == "official_constant"
    assert manifest["case_key"] == result["case_key"]


def test_different_real_replay_cases_are_side_by_side_over_mcp(mcp):
    first = mcp.runner.replay(0.0416666666667, 3600, 1, 7, None)
    second = mcp.runner.replay(0.0416666666667, 3600, 1, 8, None)
    assert first["case_key"] != second["case_key"]
    _, _, body = request(mcp, tool_call("runs_compare", {
        "run_ids": [first["run_id"], second["run_id"]],
    }))
    result = json.loads(body)["result"]
    assert result["isError"] is False, result
    compared = result["structuredContent"]
    assert compared["aggregate"] is None
    assert compared["aggregation"]["status"] == "side_by_side"
    assert len(compared["runs"]) == 2


def test_boptest_mcp_run_builds_contract_and_aggregates(mcp, monkeypatch):
    calls = fake_boptest_process(monkeypatch)
    arguments = {
        "testcase": "twozone_apartment_hydronic", "ident_days": 0.5,
        "eval_days": 0.25, "gate": True, "fit_candidate": "prior",
    }
    _, _, first_body = request(mcp, tool_call("boptest_run", arguments))
    first_result = json.loads(first_body)["result"]
    assert first_result["isError"] is False, first_result
    first = first_result["structuredContent"]
    assert first["report"]["ok"] is True
    assert first["report"]["gate"]["passed"] is True
    assert first["contract_steps"] == 24                            # a quarter-day in quarters, as HeatMind plans
    assert first["contract_meta"]["source"] == "boptest"
    assert first["contract_meta"]["cost_basis"] == "realized_electric"
    assert first["contract_meta"]["thermal_trajectories"] == "independent"
    command = calls[0]["command"]
    assert command[:3] == [sys.executable, "-m", "bench.run_boptest"]
    assert "--gate" in command and "--no-fit" not in command
    assert command[command.index("--fit-candidate") + 1] == "prior"
    assert calls[0]["cwd"] == mcp.data / "runs" / first["run_id"]
    manifest = json.loads((mcp.data / "runs" / first["run_id"] / "run.json").read_text())
    assert manifest["status"] == "complete" and manifest["kind"] == "boptest"
    assert manifest["report_ok"] is True and manifest["case_key"] == first["case_key"]
    assert manifest["config"]["scenario_spec"]["start_day"] == 350.0
    assert manifest["config"]["boptest_tag"] == BOPTEST_TAG

    _, _, second_body = request(mcp, tool_call("boptest_run", arguments))
    second = json.loads(second_body)["result"]["structuredContent"]
    assert second["case_key"] == first["case_key"]
    _, _, compared_body = request(mcp, tool_call("runs_compare", {
        "run_ids": [first["run_id"], second["run_id"]],
    }))
    compared = json.loads(compared_body)["result"]["structuredContent"]
    assert compared["aggregate"]["run_count"] == 2
    assert compared["aggregate"]["comfort"]["comparable"] is True
    assert compared["runs"][0]["report_cost"]["basis"] == "boptest_env_total"
    assert compared["runs"][0]["contract_cost"]["basis"] == "realized_electric"
    for body in (first_body, second_body, compared_body):
        assert mcp.token not in body
    assert mcp.token not in (mcp.data / "mcp_audit.jsonl").read_text()


def test_boptest_gate_failure_is_a_complete_run(mcp, monkeypatch):
    fake_boptest_process(monkeypatch, returncode=1, gate_passed=False)
    _, _, body = request(mcp, tool_call("boptest_run", {
        "testcase": "twozone_apartment_hydronic", "ident_days": 0.5, "eval_days": 0.25,
    }))
    result = json.loads(body)["result"]
    assert result["isError"] is False, result
    content = result["structuredContent"]
    assert content["report"]["ok"] is False
    assert content["report"]["gate"]["passed"] is False
    manifest = json.loads((mcp.data / "runs" / content["run_id"] / "run.json").read_text())
    assert manifest["status"] == "complete" and manifest["report_ok"] is False


def test_boptest_missing_report_is_a_failed_run(mcp, monkeypatch):
    class Process:
        pid = 1234
        returncode = 1

        def __init__(self, command, **kwargs):
            pass

        def wait(self, timeout):
            return self.returncode

    monkeypatch.setattr("bench.mcp_server.subprocess.Popen", Process)
    _, _, body = request(mcp, tool_call("boptest_run", {"testcase": "bestest_air"}))
    result = json.loads(body)["result"]
    assert result["isError"] is True
    assert "no valid report" in result["content"][0]["text"]
    listed = mcp.runner.registry.list()
    assert listed["runs"][0]["status"] == "failed"
    assert listed["runs"][0]["error_type"] == "ToolError"


def test_boptest_gate_defaults_are_normalized():
    config = validate_boptest_args({"testcase": "bestest_air", "start_day": 350})
    assert config["start_day"] == 340.0
    assert config["ident_days"] == 2.5
    assert config["eval_days"] == 3.0
    assert config["gate"] is True


def test_an_official_test_has_the_window_of_boptest(mcp, monkeypatch):
    config = validate_boptest_args({"testcase": "bestest_hydronic", "scenario": "boptest_peak_heat_day_dynamic"})
    assert (config["start_day"], config["ident_days"], config["eval_days"], config["gate"]) == (None, 7.0, 14.0, False)
    assert validate_boptest_args({key: config[key] for key in (
        "testcase", "scenario", "start_day", "ident_days", "eval_days", "gate")}) == config
    for other in ({"start_day": 10}, {"eval_days": 3}, {"ident_days": 1}, {"gate": True}):
        with pytest.raises(ToolError, match="fixed in an official"):
            validate_boptest_args({"testcase": "bestest_hydronic", "scenario": "boptest_peak_heat_day_dynamic", **other})
    commands = []
    monkeypatch.setattr("bench.mcp_server.boptest_command", lambda args: commands.append(args) or [
        sys.executable, "-c", "import sys; print('no building here'); sys.exit(3)"])
    with pytest.raises(ToolError, match="no building here"):
        mcp.runner.boptest(config)
    command = commands[0]
    assert command[command.index("--period") + 1] == "peak_heat_day"
    assert command[command.index("--prices") + 1] == "dynamic"
    assert not {"--scenario", "--start-day", "--eval-days", "--gate"} & set(command)


def test_a_busy_boptest_run_shows_progress_and_can_be_stopped(mcp, monkeypatch):
    monkeypatch.setattr("bench.mcp_server.boptest_command", lambda args: [
        sys.executable, "-c", "import time; print('  MPC day 3 of 14\\nUpdating Shadowing', flush=True); time.sleep(60)"])
    assert mcp.runner.call("boptest_progress", {}) == {"running": False}
    assert mcp.runner.call("boptest_stop", {}) == {"stopped": False}
    configs = validate_boptest_sweep_args({"testcase": "bestest_air", "variants": [{}, {}]})
    errors = []

    def sweep():
        with pytest.raises(ToolError) as error:
            mcp.runner.boptest_sweep(configs)
        errors.append(str(error.value))

    thread = threading.Thread(target=sweep)
    thread.start()
    deadline = time.monotonic() + 20
    while mcp.runner.progress().get("progress") != "MPC day 3 of 14":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert mcp.runner.call("boptest_stop", {})["stopped"] is True
    thread.join(timeout=10)
    assert "was stopped" in errors[0]
    runs = mcp.runner.registry.list()["runs"]
    assert [run["status"] for run in runs] == ["stopped"]                   # and not failed; the second one never started
    assert mcp.runner.progress() == {"running": False}
    assert mcp.runner.run_slot.acquire(blocking=False)
    mcp.runner.run_slot.release()


def test_boptest_sweep_preserves_order_slot_and_comparison(mcp, monkeypatch):
    calls = fake_boptest_process(monkeypatch)
    original = mcp.runner._boptest

    def check_locked(config, timeout, locked):
        assert locked is True
        assert not mcp.runner.run_slot.acquire(blocking=False)
        return original(config, timeout, locked)

    monkeypatch.setattr(mcp.runner, "_boptest", check_locked)
    variant = {
        "ident_days": 0.5, "eval_days": 0.25, "gate": False,
        "no_fit": True, "scenario": "custom_cold_week",
    }
    other = {**variant, "scenario": "official_constant"}
    _, _, body = request(mcp, tool_call("boptest_sweep", {
        "testcase": "twozone_apartment_hydronic", "variants": [variant, other],
    }))
    result = json.loads(body)["result"]
    assert result["isError"] is False, result
    content = result["structuredContent"]
    assert len(content["run_ids"]) == 2 and len(set(content["run_ids"])) == 2
    assert [v["scenario"] for v in content["variants"]] == ["custom_cold_week", "official_constant"]
    assert [c["command"][c["command"].index("--scenario") + 1] for c in calls] == [
        "custom_cold_week", "official_constant",
    ]
    assert content["comparison"]["aggregation"]["status"] == "side_by_side"
    assert content["comparison"]["aggregate"] is None
    assert [r["run_id"] for r in content["comparison"]["runs"]] == content["run_ids"]
    assert mcp.token not in body

    _, _, duplicate_body = request(mcp, tool_call("boptest_sweep", {
        "testcase": "twozone_apartment_hydronic", "variants": [variant, variant],
    }))
    duplicate = json.loads(duplicate_body)["result"]["structuredContent"]
    assert duplicate["comparison"]["aggregation"]["status"] == "aggregated"
    assert duplicate["comparison"]["aggregate"]["run_count"] == 2


def test_boptest_sweep_deadline_releases_slot(tmp_path, monkeypatch):
    runner = ReplayRunner(tmp_path)
    configs = validate_boptest_sweep_args({"testcase": "bestest_air", "variants": [{}]})
    ticks = iter([0, 1201])
    monkeypatch.setattr("bench.mcp_server.time.monotonic", lambda: next(ticks))
    with pytest.raises(ToolError, match="exceeded 1200 seconds"):
        runner.boptest_sweep(configs)
    assert runner.run_slot.acquire(blocking=False)
    runner.run_slot.release()


@pytest.mark.skipif(os.environ.get("MOPRECONT_BOPTEST") != "1", reason="real FMU smoke is opt-in")
@pytest.mark.parametrize("gate", [False, True])
def test_real_boptest_run(tmp_path, gate):
    runner = ReplayRunner(tmp_path)
    config = validate_boptest_args({
        "testcase": "twozone_apartment_hydronic", "ident_days": 0.5,
        "eval_days": 0.25, "gate": gate, "no_fit": True,
    })
    result = runner.boptest(config)
    report = result["report"]
    if gate:
        assert isinstance(report["gate"]["passed"], bool)
        assert report["ok"] is report["gate"]["passed"]
    else:
        assert report["ok"] is True
    assert result["contract_steps"] == 24                          # a quarter-day in quarters
    assert result["contract_meta"]["thermal_trajectories"] == "independent"
    manifest = json.loads((tmp_path / "runs" / result["run_id"] / "run.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["report_ok"] is report["ok"]
    compared = runner.registry.compare([result["run_id"]])["runs"][0]
    assert compared["comfort"]["comparable"] is True


@pytest.mark.skipif(os.environ.get("MOPRECONT_BOPTEST") != "1", reason="real FMU smoke is opt-in")
def test_real_boptest_sweep(tmp_path):
    runner = ReplayRunner(tmp_path)
    variant = {"ident_days": 0.5, "eval_days": 0.25, "gate": False, "no_fit": True}
    configs = validate_boptest_sweep_args({
        "testcase": "twozone_apartment_hydronic",
        "variants": [variant, {**variant, "scenario": "official_constant"}],
    })
    result = runner.boptest_sweep(configs)
    assert len(result["run_ids"]) == 2
    assert result["comparison"]["aggregation"]["status"] == "side_by_side"
    assert result["comparison"]["aggregate"] is None
    for run_id in result["run_ids"]:
        manifest = json.loads((tmp_path / "runs" / run_id / "run.json").read_text())
        assert manifest["status"] == "complete" and manifest["report_ok"] is True


def test_rate_limit(mcp):
    mcp.runner.calls = deque([time.monotonic()] * 30)
    _, _, body = request(mcp, tool_call("scenarios_list"))
    result = json.loads(body)["result"]
    assert result["isError"] is True
    assert "rate limit" in result["content"][0]["text"]


def test_only_one_offline_run_at_a_time(mcp):
    assert mcp.runner.run_slot.acquire(blocking=False)
    try:
        _, _, replay_body = request(mcp, tool_call("replay_run", {"days": 0.05}))
        _, _, boptest_body = request(mcp, tool_call("boptest_run", {"testcase": "bestest_air"}))
        _, _, sweep_body = request(mcp, tool_call("boptest_sweep", {
            "testcase": "bestest_air", "variants": [{}],
        }))
    finally:
        mcp.runner.run_slot.release()
    for body in (replay_body, boptest_body, sweep_body):
        result = json.loads(body)["result"]
        assert result["isError"] is True
        assert "another offline run" in result["content"][0]["text"]


def test_client_timeout_covers_bounded_boptest_runs(tmp_path, monkeypatch):
    ensure_token(tmp_path)
    captured = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"jsonrpc":"2.0","id":1,"result":{}}'

    def urlopen(request, timeout):
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("bench.mcp_client.urllib.request.urlopen", urlopen)
    assert client_main(["--data", str(tmp_path), "ping"]) == 0
    assert captured["timeout"] == 1250


def test_client_reports_missing_token_without_traceback(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
    result = subprocess.run(
        [sys.executable, "-m", "bench.mcp_client", "--data", str(tmp_path), "tools/list"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 2
    assert "token file is missing" in result.stderr
    assert "Traceback" not in result.stderr


def test_public_bind_is_rejected(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
    result = subprocess.run(
        [sys.executable, "-m", "bench.mcp_server", "--bind", "0.0.0.0", "--data", str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
