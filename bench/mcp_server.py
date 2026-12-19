"""Authenticated, loopback-only MCP server for offline moprecont replay runs."""
import argparse
import hmac
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from moprecont import __version__
from bench.mcp_common import DEFAULT_DATA, PROTOCOL_VERSION, ensure_token, token_file
from bench.replay_to_contract import convert as convert_contract
from bench.scenarios import list_scenarios, load_scenarios

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_BODY = 1_000_000
MAX_RUN_SECONDS = 300


class ToolError(Exception):
    pass


def tool_definitions():
    scenarios = list_scenarios()
    return [
        {
            "name": "scenarios_list",
            "title": "List replay scenarios",
            "description": "List the synthetic price scenarios available to replay_run.",
            "inputSchema": {"type": "object", "additionalProperties": False},
            "annotations": {"readOnlyHint": True, "destructiveHint": False,
                            "idempotentHint": True, "openWorldHint": False},
        },
        {
            "name": "replay_run",
            "title": "Run an offline replay",
            "description": "Run a bounded synthetic replay and return its report and contract v1.1 metadata. No Home Assistant I/O.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "days": {"type": "number", "minimum": 0.01, "maximum": 2, "default": 0.25},
                    "step_s": {"type": "number", "minimum": 900, "maximum": 86400, "default": 3600},
                    "workers": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
                    "seed": {"type": "integer", "minimum": 0, "default": 20261213},
                    "scenario": {"type": "string", "enum": scenarios},
                },
            },
            "annotations": {"readOnlyHint": False, "destructiveHint": False,
                            "idempotentHint": False, "openWorldHint": False},
        },
    ]


def _number(args, key, default, minimum, maximum):
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"{key} must be a number")
    value = float(value)
    if not minimum <= value <= maximum:
        raise ToolError(f"{key} must be between {minimum} and {maximum}")
    return value


def _integer(args, key, default, minimum, maximum=None):
    value = args.get(key, default)
    if type(value) is not int:
        raise ToolError(f"{key} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise ToolError(f"{key} is outside the allowed range")
    return value


def validate_replay_args(args):
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    allowed = {"days", "step_s", "workers", "seed", "scenario"}
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise ToolError(f"unknown arguments: {', '.join(unknown)}")
    days = _number(args, "days", 0.25, 0.01, 2.0)
    step_s = _number(args, "step_s", 3600, 900, 86400)
    workers = _integer(args, "workers", 1, 1, 4)
    seed = _integer(args, "seed", 20261213, 0, 2**63 - 1)
    scenario = args.get("scenario")
    if scenario is not None and scenario not in list_scenarios():
        raise ToolError(f"unknown scenario: {scenario}")
    cycles = int(days * 86400 / step_s)
    if not 1 <= cycles <= 192:
        raise ToolError("days and step_s must produce between 1 and 192 cycles")
    return days, step_s, workers, seed, scenario


class ReplayRunner:
    def __init__(self, data_dir):
        self.data = Path(data_dir).expanduser().resolve()
        self.runs = self.data / "runs"
        self.runs.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.data / "mcp_audit.jsonl"
        self.run_slot = threading.BoundedSemaphore(1)
        self.rate_lock = threading.Lock()
        self.audit_lock = threading.Lock()
        self.calls = deque()

    def audit(self, tool, status, **details):
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "tool": tool,
               "status": status, **details}
        with self.audit_lock:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(rec, allow_nan=False) + "\n")

    def check_rate(self):
        now = time.monotonic()
        with self.rate_lock:
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
            if len(self.calls) >= 30:
                raise ToolError("rate limit exceeded; retry in a minute")
            self.calls.append(now)

    def call(self, name, args):
        self.check_rate()
        if name == "scenarios_list":
            if args:
                raise ToolError("scenarios_list takes no arguments")
            return {"scenarios": load_scenarios()}
        if name == "replay_run":
            return self.replay(*validate_replay_args(args))
        raise ToolError(f"unknown tool: {name}")

    def _environment(self):
        env = dict(os.environ)
        entries = [ROOT, os.path.join(ROOT, "src")]
        if env.get("PYTHONPATH"):
            entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(entries)
        env["MOPRECONT_REPLAY_GOALS"] = str(self.data / "goals.json")
        return env

    def _stop_process(self, proc):
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=10, check=False)
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            proc.kill()
        proc.wait(timeout=10)

    def replay(self, days, step_s, workers, seed, scenario):
        if not self.run_slot.acquire(blocking=False):
            raise ToolError("another replay is already running; retry when it finishes")
        run_id = uuid.uuid4().hex[:16]
        try:
            run_dir = self.runs / run_id
            run_dir.mkdir()
            live = run_dir / "live.jsonl"
            report_path = run_dir / "report.json"
            contract = run_dir / "contract.jsonl"
            log_path = run_dir / "replay.log"
            cmd = [sys.executable, "-m", "bench.replay", "--days", str(days),
                   "--step-s", str(step_s), "--workers", str(workers), "--seed", str(seed),
                   "--live", str(live), "--out", str(report_path)]
            if scenario:
                cmd += ["--scenario", scenario]
            with open(log_path, "w") as log:
                proc = subprocess.Popen(
                    cmd, cwd=run_dir, env=self._environment(), stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=os.name != "nt",
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
                )
                try:
                    proc.wait(timeout=MAX_RUN_SECONDS)
                except subprocess.TimeoutExpired as exc:
                    self._stop_process(proc)
                    raise ToolError(f"replay {run_id} exceeded {MAX_RUN_SECONDS} seconds") from exc
            if proc.returncode:
                tail = log_path.read_text(errors="replace")[-2000:]
                raise ToolError(f"replay {run_id} failed: {tail}")
            report = json.loads(report_path.read_text())
            info = convert_contract(str(live), str(contract), case=run_id)
            meta = json.loads(contract.read_text().splitlines()[0])["meta"]
            return {
                "run_id": run_id,
                "report": report,
                "contract_meta": meta,
                "contract_steps": info["n_steps"],
                "files": {key: str(path.relative_to(self.data)) for key, path in {
                    "live": live, "report": report_path, "contract": contract, "log": log_path,
                }.items()},
            }
        finally:
            self.run_slot.release()


class MCPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, runner, token):
        super().__init__(address, handler)
        self.runner = runner
        self.token = token


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, value, status=200, headers=None):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, item in (headers or {}).items():
            self.send_header(key, item)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message, code=-32600, headers=None):
        self._json({"jsonrpc": "2.0", "id": None,
                    "error": {"code": code, "message": message}}, status, headers)

    def _origin_ok(self):
        host = self.headers.get("Host", "")
        try:
            if urlparse("http://" + host).hostname not in {"127.0.0.1", "localhost"}:
                return False
            origin = self.headers.get("Origin")
            if origin:
                parsed = urlparse(origin)
                if parsed.scheme != "http" or parsed.netloc.lower() != host.lower():
                    return False
        except ValueError:
            return False
        return self.headers.get("Sec-Fetch-Site", "same-origin") in {"same-origin", "none"}

    def _authenticated(self):
        authorization = self.headers.get("Authorization", "")
        scheme, _, token = authorization.partition(" ")
        return scheme == "Bearer" and hmac.compare_digest(token, self.server.token)

    def _gate(self):
        if not self._origin_ok():
            self._error(403, "Invalid Origin or Host")
            return False
        if not self._authenticated():
            self._error(401, "Unauthorized", headers={"WWW-Authenticate": 'Bearer realm="moprecont-mcp"'})
            return False
        return True

    def do_GET(self):
        if self._gate():
            self._error(405, "SSE streams are not offered", headers={"Allow": "POST"})

    def do_DELETE(self):
        if self._gate():
            self._error(405, "Stateless server has no sessions to delete", headers={"Allow": "POST"})

    def do_POST(self):
        if not self._gate():
            return
        if urlparse(self.path).path != "/mcp":
            return self._error(404, "Not found")
        accept = self.headers.get("Accept", "")
        if "application/json" not in accept or "text/event-stream" not in accept:
            return self._error(400, "Accept must include application/json and text/event-stream")
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return self._error(400, "Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                raise ValueError("invalid request size")
            message = json.loads(self.rfile.read(length))
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
                raise ValueError("invalid JSON-RPC request")
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._error(400, f"Invalid request: {exc}")
        method = message["method"]
        if method != "initialize" and self.headers.get("MCP-Protocol-Version") != PROTOCOL_VERSION:
            return self._error(400, f"MCP-Protocol-Version must be {PROTOCOL_VERSION}", -32602)
        if "id" not in message:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        request_id = message["id"]
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return self._rpc_error(request_id, -32602, "params must be an object")
        if method == "initialize":
            if not isinstance(params.get("protocolVersion"), str):
                return self._rpc_error(request_id, -32602, "protocolVersion is required")
            return self._rpc_result(request_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "moprecont", "title": "moprecont offline replay", "version": __version__},
                "instructions": "Synthetic offline replay only; no Home Assistant actuators or live household data.",
            })
        if method == "ping":
            return self._rpc_result(request_id, {})
        if method == "tools/list":
            return self._rpc_result(request_id, {"tools": tool_definitions()})
        if method != "tools/call":
            return self._rpc_error(request_id, -32601, f"Method not found: {method}")
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return self._rpc_error(request_id, -32602, "tools/call requires name and object arguments")
        if name not in {tool["name"] for tool in tool_definitions()}:
            return self._rpc_error(request_id, -32602, f"Unknown tool: {name}")
        try:
            result = self.server.runner.call(name, args)
            self.server.runner.audit(name, "ok", run_id=result.get("run_id"))
            text = json.dumps(result, allow_nan=False)
            return self._rpc_result(request_id, {
                "content": [{"type": "text", "text": text}],
                "structuredContent": result,
                "isError": False,
            })
        except ToolError as exc:
            self.server.runner.audit(name, "error", error=str(exc))
            return self._rpc_result(request_id, {
                "content": [{"type": "text", "text": str(exc)}], "isError": True,
            })
        except Exception as exc:
            traceback.print_exc()
            self.server.runner.audit(name, "error", error=type(exc).__name__)
            return self._rpc_result(request_id, {
                "content": [{"type": "text", "text": "Internal tool error; see the MCP server log"}],
                "isError": True,
            })

    def _rpc_result(self, request_id, result):
        self._json({"jsonrpc": "2.0", "id": request_id, "result": result})

    def _rpc_error(self, request_id, code, message):
        self._json({"jsonrpc": "2.0", "id": request_id,
                    "error": {"code": code, "message": message}})


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moprecont-mcp")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--bind", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--data", default=DEFAULT_DATA)
    args = parser.parse_args(argv)
    token = ensure_token(args.data)
    runner = ReplayRunner(args.data)
    server = MCPServer((args.bind, args.port), Handler, runner, token)
    print(f"[mcp] http://127.0.0.1:{server.server_address[1]}/mcp", flush=True)
    print(f"[mcp] token file: {token_file(args.data)}", flush=True)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, interrupt)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
