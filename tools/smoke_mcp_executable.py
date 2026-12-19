"""Smoke-test a frozen MCP server and its internal replay worker on loopback."""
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


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m tools.smoke_mcp_executable /path/to/moprecont-mcp")
    executable = Path(sys.argv[1]).resolve()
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
                run_tool(runtime, port, token, "replay_run", {
                    "days": 0.05, "step_s": 3600, "workers": 1, "seed": 20261213,
                })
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
