import http.client
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import serve  # noqa: E402
from bench.boptest_ui import BoptestJobs, BoptestUIError, validate_mcp_url  # noqa: E402
from bench.mcp_common import ensure_token  # noqa: E402
from bench.mcp_server import Handler, MCPServer, ReplayRunner  # noqa: E402

RUN_ID = "a" * 16
VALID = {
    "testcase": "twozone_apartment_hydronic", "scenario": "custom_cold_week",
    "start_day": 0, "ident_days": 0.5, "eval_days": 0.25,
    "gate": False, "no_fit": True,
}


class FakeClient:
    calls = []
    block = None

    def __init__(self, url, data_dir, timeout=1250):
        self.url = url
        self.data_dir = data_dir
        self.timeout = timeout

    def result(self, method, params=None, timeout=None):
        assert method == "tools/list"
        return {"tools": [{
            "name": "boptest_run",
            "inputSchema": {"type": "object", "properties": {
                "testcase": {"enum": ["twozone_apartment_hydronic"]},
                "scenario": {"default": "custom_cold_week"},
            }},
        }]}

    def tool(self, name, arguments=None, timeout=None):
        self.calls.append((name, arguments, timeout))
        if name == "scenarios_list":
            return {"scenarios": {"custom_cold_week": {
                "start_day": 350, "ident_days": 3, "eval_days": 7,
            }}}
        if name == "runs_list":
            return {"runs": [], "offset": 0, "limit": arguments["limit"], "total": 0}
        if name == "runs_compare":
            ids = arguments["run_ids"]
            return {
                "runs": [{"run_id": run_id, "case_name": "twozone_apartment_hydronic",
                          "contract_cost": {"base": 10, "mpc": 8, "delta": -2, "unit": "EUR"}}
                         for run_id in ids],
                "aggregate": None,
                "aggregation": {"status": "single_run" if len(ids) == 1 else "side_by_side"},
            }
        if name == "run_get":
            return {
                "run_id": RUN_ID, "status": "complete", "case_name": "twozone_apartment_hydronic",
                "report": {
                    "ok": True,
                    "baseline": {"cost_eur": 10, "energy_kwh": 12, "kwh": 10, "kh_under": 2, "kh_over": 1},
                    "mpc": {"cost_eur": 8, "energy_kwh": 10, "kwh": 8, "kh_under": 1, "kh_over": 0.5},
                    "logs": {"baseline": [{"i": i} for i in range(205)], "mpc": [{"i": 1}]},
                },
            }
        if name == "boptest_run":
            if self.block is not None:
                assert self.block.wait(timeout=3)
            return {"run_id": RUN_ID, "report": {"ok": True}}
        raise AssertionError(name)


@pytest.fixture
def fake_client(monkeypatch):
    FakeClient.calls = []
    FakeClient.block = None
    monkeypatch.setattr("bench.boptest_ui.MCPClient", FakeClient)
    return FakeClient


def wait_for_job(jobs, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = jobs.job(job_id)["job"]
        if job["status"] != "running":
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_mcp_url_is_loopback_only():
    assert validate_mcp_url("http://127.0.0.1:8766/mcp")
    assert validate_mcp_url("http://localhost/mcp")
    for url in ("https://127.0.0.1:8766/mcp", "http://example.com/mcp",
                "http://127.0.0.1:8766/other", "http://127.0.0.1:8766/mcp?x=1",
                "http://user@127.0.0.1:8766/mcp"):
        with pytest.raises(BoptestUIError):
            validate_mcp_url(url)


def test_options_start_job_and_bounded_run_log_tail(fake_client):
    jobs = BoptestJobs("http://127.0.0.1:8766/mcp", "unused")
    options = jobs.options()
    assert options["schema"]["properties"]["testcase"]["enum"] == ["twozone_apartment_hydronic"]
    assert options["scenarios"]["custom_cold_week"]["start_day"] == 350
    assert jobs.runs(20)["total"] == 0

    started = jobs.start(VALID)["job"]
    assert started["status"] == "running"
    finished = wait_for_job(jobs, started["job_id"])
    assert finished["status"] == "complete" and finished["run_id"] == RUN_ID
    name, arguments, timeout = next(call for call in fake_client.calls if call[0] == "boptest_run")
    assert timeout == 1250
    assert arguments["step"] == 3600 and arguments["fit_candidate"] == "auto"
    assert arguments["no_fit"] is True and arguments["lumped_fit"] is False
    assert "scenario_spec" not in arguments and "boptest_tag" not in arguments

    detail = jobs.run(RUN_ID, tail=200)["run"]
    assert len(detail["report"]["logs"]["baseline"]) == 200
    assert detail["report"]["logs"]["baseline"][0] == {"i": 5}
    assert detail["log_tail"]["truncated"]["baseline"] == {"returned": 200, "total": 205}
    with pytest.raises(BoptestUIError):
        jobs.run("invalid")
    with pytest.raises(BoptestUIError):
        jobs.run(RUN_ID, tail=0)


def test_compare_validates_ids_and_uses_existing_mcp_tool(fake_client):
    jobs = BoptestJobs("http://127.0.0.1:8766/mcp", "unused")
    result = jobs.compare([RUN_ID])["comparison"]
    assert result["runs"][0]["run_id"] == RUN_ID
    name, arguments, timeout = next(call for call in fake_client.calls if call[0] == "runs_compare")
    assert arguments == {"run_ids": [RUN_ID]} and timeout == 30
    for ids in ([], [RUN_ID, RUN_ID], ["invalid"], RUN_ID, [f"{i:016x}" for i in range(51)]):
        with pytest.raises(BoptestUIError) as invalid:
            jobs.compare(ids)
        assert invalid.value.status == 400


def test_only_one_ui_job_and_validated_arguments(fake_client):
    jobs = BoptestJobs("http://127.0.0.1:8766/mcp", "unused")
    fake_client.block = threading.Event()
    started = jobs.start(VALID)["job"]
    with pytest.raises(BoptestUIError) as conflict:
        jobs.start(VALID)
    assert conflict.value.status == 409
    fake_client.block.set()
    assert wait_for_job(jobs, started["job_id"])["status"] == "complete"

    for raw in ({"testcase": "unknown"}, {"testcase": "twozone_apartment_hydronic", "scenario": "bad"},
                {"testcase": []}, {"testcase": "twozone_apartment_hydronic", "scenario": []},
                {"testcase": "twozone_apartment_hydronic", "fit_candidate": []},
                {"testcase": "twozone_apartment_hydronic", "unexpected": True}, []):
        with pytest.raises(BoptestUIError) as invalid:
            jobs.start(raw)
        assert invalid.value.status == 400
    assert jobs.active is None


def test_missing_token_is_a_clear_503(tmp_path):
    jobs = BoptestJobs("http://127.0.0.1:8766/mcp", tmp_path)
    with pytest.raises(BoptestUIError) as error:
        jobs.options()
    assert error.value.status == 503
    assert "token file is missing" in str(error.value)


def test_http_ui_job_and_report_over_real_authenticated_mcp(tmp_path, monkeypatch):
    data = tmp_path / "mcp"
    token = ensure_token(data)
    runner = ReplayRunner(data)
    original_call = runner.call

    def fake_call(name, args):
        if name == "boptest_run":
            return {"run_id": RUN_ID, "report": {"ok": True}}
        if name == "runs_compare":
            return {"runs": [{"run_id": run_id, "case_name": "twozone_apartment_hydronic"}
                             for run_id in args["run_ids"]],
                    "aggregate": None, "aggregation": {"status": "single_run"}}
        if name == "run_get":
            return {
                "run_id": RUN_ID, "status": "complete", "case_name": args["run_id"],
                "report": {"ok": True, "baseline": {"cost_eur": 10}, "mpc": {"cost_eur": 8},
                           "logs": {"baseline": [{"t": 1}], "mpc": [{"t": 1}]}},
            }
        return original_call(name, args)

    monkeypatch.setattr(runner, "call", fake_call)
    mcp = MCPServer(("127.0.0.1", 0), Handler, runner, token)
    mcp_thread = threading.Thread(target=mcp.serve_forever, daemon=True)
    mcp_thread.start()
    monkeypatch.setattr(serve, "CLOG", str(tmp_path / "control.log"))
    monkeypatch.setattr(serve, "BOPTEST", BoptestJobs(
        f"http://127.0.0.1:{mcp.server_address[1]}/mcp", data))
    ui = ThreadingHTTPServer(("127.0.0.1", 0), serve.H)
    ui_thread = threading.Thread(target=ui.serve_forever, daemon=True)
    ui_thread.start()
    base = f"http://127.0.0.1:{ui.server_address[1]}"

    def request(path, method="GET", payload=None, origin=None):
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if origin:
            headers["Origin"] = origin
        connection = http.client.HTTPConnection("127.0.0.1", ui.server_address[1], timeout=10)
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        result = response.status, json.loads(response.read())
        connection.close()
        return result

    try:
        code, options = request("/api/boptest/options")
        assert code == 200 and options["ok"] is True
        assert "twozone_apartment_hydronic" in options["schema"]["properties"]["testcase"]["enum"]
        code, started = request("/api/boptest/run", "POST", VALID, base)
        assert code == 202 and started["ok"] is True
        job_id = started["job"]["job_id"]
        finished = wait_for_job(serve.BOPTEST, job_id)
        assert finished["status"] == "complete" and finished["run_id"] == RUN_ID
        code, detail = request("/api/boptest/run?id=" + RUN_ID)
        assert code == 200 and detail["run"]["report"]["mpc"]["cost_eur"] == 8
        code, compared = request("/api/boptest/compare?ids=" + RUN_ID)
        assert code == 200 and compared["comparison"]["runs"][0]["run_id"] == RUN_ID
        code, invalid = request("/api/boptest/compare?ids=invalid")
        assert code == 400 and invalid["ok"] is False
        code, denied = request("/api/boptest/run", "POST", VALID, "http://evil.example")
        assert code == 403 and "error" in denied
        assert token not in json.dumps(options) + json.dumps(started) + json.dumps(detail) + json.dumps(compared)
    finally:
        ui.shutdown()
        ui.server_close()
        mcp.shutdown()
        mcp.server_close()
        ui_thread.join(timeout=5)
        mcp_thread.join(timeout=5)
