"""Smoke-test frozen MCP and optionally the frozen replay UI on loopback."""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from bench.mcp_common import PROTOCOL_VERSION
from tools.smoke_executable import stop_process


def rpc(port, token, method, params, timeout=10):
    message = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/mcp", data=json.dumps(message).encode(),
        headers={
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def run_tool(runtime, port, token, name, arguments):
    called = rpc(port, token, "tools/call", {"name": name, "arguments": arguments}, timeout=1250)
    result = called["result"]
    assert result["isError"] is False, called
    run = result["structuredContent"]
    assert run["report"]["ok"] is True, run
    manifest = json.loads((runtime / "runs" / run["run_id"] / "run.json").read_text())
    assert manifest["status"] == "complete", manifest
    return run


def get_json(url, timeout=2):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, json.loads(response.read())


def check_replay_ui(executable, runtime, env, mcp_port, run_id, token):
    if not executable.is_file():
        raise SystemExit(f"Executable not found: {executable}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log_path = runtime / "ui-server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen([
            str(executable), "--no-start", "--bind", "127.0.0.1", "--port", str(port),
            "--data", str(runtime / "ui"), "--mcp-url", f"http://127.0.0.1:{mcp_port}/mcp",
            "--mcp-data", str(runtime),
        ], cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 60
            while True:
                if process.poll() is not None:
                    raise AssertionError(f"UI server exited early:\n{log_path.read_text()}")
                try:
                    status, options = get_json(base + "/api/boptest/options")
                    break
                except (OSError, ValueError, urllib.error.URLError):
                    if time.monotonic() >= deadline:
                        raise AssertionError(f"UI server did not start:\n{log_path.read_text()}")
                    time.sleep(0.1)
            assert status == 200 and options["ok"] is True and options["sweep"] is True, options
            status, compared = get_json(base + "/api/boptest/compare?ids=" + run_id)
            assert status == 200 and compared["ok"] is True, compared
            comparison = compared["comparison"]
            assert [run["run_id"] for run in comparison["runs"]] == [run_id], comparison
            meta = comparison["runs"][0]["contract_meta"]
            assert meta["cost_basis"] == "plan_horizon_kpi", meta
            assert meta["thermal_trajectories"] == "shared_measured", meta
            assert token not in json.dumps(options) + json.dumps(compared)
        except Exception:
            print(log_path.read_text(), file=sys.stderr)
            raise
        finally:
            stop_process(process)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    executable = args.executable.resolve()
    if not executable.is_file():
        raise SystemExit(f"Executable not found: {executable}")
    with tempfile.TemporaryDirectory(prefix="moprecont-mcp-executable-") as temporary:
        runtime = Path(temporary)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log_path = runtime / "server.log"
        with log_path.open("w") as log:
            process = subprocess.Popen([
                str(executable), "--bind", "127.0.0.1", "--port", str(port),
                "--data", str(runtime),
            ], cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 60
                while True:
                    if process.poll() is not None:
                        raise AssertionError(f"MCP server exited early:\n{log_path.read_text()}")
                    try:
                        token = (runtime / "mcp_token").read_text().strip()
                        if len(token) < 32:
                            raise ValueError("token is not ready")
                        initialized = rpc(port, token, "initialize", {
                            "protocolVersion": PROTOCOL_VERSION,
                            "capabilities": {},
                            "clientInfo": {"name": "frozen-smoke", "version": "1"},
                        })
                        break
                    except (OSError, ValueError, urllib.error.URLError):
                        if time.monotonic() >= deadline:
                            raise AssertionError(f"MCP server did not start:\n{log_path.read_text()}")
                        time.sleep(0.1)
                assert initialized.get("result", {}).get("serverInfo", {}).get("name") == "moprecont", initialized
                listed = rpc(port, token, "tools/list", {})
                names = {tool["name"] for tool in listed["result"]["tools"]}
                assert {"replay_run", "boptest_run", "boptest_sweep", "runs_compare"} <= names, names
                replay_run = run_tool(runtime, port, token, "replay_run", {
                    "days": 0.05, "step_s": 3600, "workers": 1, "seed": 20261213,
                })
                if args.replay:
                    check_replay_ui(args.replay.resolve(), runtime, env, port,
                                    replay_run["run_id"], token)
                if os.environ.get("MOPRECONT_BOPTEST") == "1":
                    run_tool(runtime, port, token, "boptest_run", {
                        "testcase": "twozone_apartment_hydronic", "scenario": "custom_cold_week",
                        "start_day": 0, "ident_days": 0.5, "eval_days": 0.25,
                        "step": 3600, "gate": False, "no_fit": True,
                    })
            except Exception:
                print(log_path.read_text(), file=sys.stderr)
                raise
            finally:
                stop_process(process)
    print(f"MCP executable smoke passed: {executable}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
