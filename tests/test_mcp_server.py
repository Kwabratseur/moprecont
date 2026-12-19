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

from bench.mcp_common import PROTOCOL_VERSION, ensure_token, load_token
from bench.mcp_server import Handler, MCPServer, ReplayRunner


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
        "scenarios_list", "replay_run", "runs_list", "run_get", "runs_compare",
    ]
    assert tools[1]["inputSchema"]["additionalProperties"] is False
    assert set(tools[1]["inputSchema"]["properties"]) == {"days", "step_s", "workers", "seed", "scenario"}
    assert set(tools[3]["inputSchema"]["properties"]) == {
        "run_id", "include_report", "series_offset", "series_limit",
    }
    status, _, body = request(mcp, rpc("ping"))
    assert status == 200
    assert json.loads(body)["result"] == {}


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


def test_rate_limit(mcp):
    mcp.runner.calls = deque([time.monotonic()] * 30)
    _, _, body = request(mcp, tool_call("scenarios_list"))
    result = json.loads(body)["result"]
    assert result["isError"] is True
    assert "rate limit" in result["content"][0]["text"]


def test_only_one_replay_at_a_time(mcp):
    assert mcp.runner.run_slot.acquire(blocking=False)
    try:
        _, _, body = request(mcp, tool_call("replay_run", {"days": 0.05}))
    finally:
        mcp.runner.run_slot.release()
    result = json.loads(body)["result"]
    assert result["isError"] is True
    assert "another replay" in result["content"][0]["text"]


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
