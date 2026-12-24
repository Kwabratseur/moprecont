import copy
import threading
import uuid
from datetime import datetime, timezone
from urllib.parse import urlparse

from bench.boptest_data import OFFICIAL_RUNS
from bench.mcp_client import MCPClient
from bench.mcp_server import (
    MAX_OFFICIAL_SECONDS, ToolError, validate_boptest_args, validate_boptest_sweep_args, validate_runs_compare_args,
)
from bench.run_registry import RUN_ID_RE

BOPTEST_ARGUMENT_KEYS = (
    "testcase", "scenario", "start_day", "ident_days", "eval_days", "step",
    "gate", "fit_candidate", "no_fit", "lumped_fit",
)


class BoptestUIError(RuntimeError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def validate_mcp_url(value):
    try:
        parsed = urlparse(value)
        port = parsed.port
    except ValueError:
        raise BoptestUIError("invalid MCP URL", 400) from None
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.path != "/mcp" or parsed.params or parsed.query or parsed.fragment
            or parsed.username is not None or parsed.password is not None
            or port is not None and not 1 <= port <= 65535):
        raise BoptestUIError("MCP URL must be http://127.0.0.1:<port>/mcp or localhost", 400)
    return value


class BoptestJobs:
    def __init__(self, url, data_dir):
        self.url = validate_mcp_url(url)
        self.data_dir = data_dir
        self.jobs = {}
        self.active = None
        self.on_done = None                    # called with every job that ended
        self.lock = threading.Lock()

    def _client(self, timeout=10):
        try:
            return MCPClient(self.url, self.data_dir, timeout=timeout)
        except RuntimeError as exc:
            raise BoptestUIError(str(exc), 503) from None

    def _read(self, callback):
        client = self._client()
        try:
            return callback(client)
        except BoptestUIError:
            raise
        except RuntimeError as exc:
            raise BoptestUIError(str(exc), 503) from None

    def options(self):
        def read(client):
            listed = client.result("tools/list", {}, timeout=10)
            tools = listed.get("tools") if isinstance(listed, dict) else None
            tool = next((item for item in tools or [] if isinstance(item, dict)
                         and item.get("name") == "boptest_run"), None)
            if tool is None or not isinstance(tool.get("inputSchema"), dict):
                raise BoptestUIError("MCP server does not expose boptest_run", 503)
            sweep = next((item for item in tools or [] if isinstance(item, dict)
                          and item.get("name") == "boptest_sweep"), None)
            scenarios = client.tool("scenarios_list", {}, timeout=10).get("scenarios")
            if not isinstance(scenarios, dict):
                raise BoptestUIError("MCP server returned invalid scenarios", 503)
            return {"schema": tool["inputSchema"], "scenarios": scenarios,
                    "sweep": isinstance(sweep, dict) and isinstance(sweep.get("inputSchema"), dict)}
        return self._read(read)

    def runs(self, limit=20):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise BoptestUIError("limit must be an integer between 1 and 100")
        return self._read(lambda client: client.tool(
            "runs_list", {"offset": 0, "limit": limit}, timeout=10))

    def compare(self, run_ids):
        try:
            ids = validate_runs_compare_args({"run_ids": run_ids})
        except (ToolError, ValueError, TypeError, KeyError) as exc:
            raise BoptestUIError(str(exc), 400) from None
        return self._read(lambda client: {"comparison": client.tool(
            "runs_compare", {"run_ids": ids}, timeout=30)})

    def run(self, run_id, tail=200):
        if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
            raise BoptestUIError("run_id must be exactly 16 lowercase hexadecimal characters")
        if isinstance(tail, bool) or not isinstance(tail, int) or not 1 <= tail <= 500:
            raise BoptestUIError("tail must be an integer between 1 and 500")
        result = self._read(lambda client: client.tool("run_get", {
            "run_id": run_id, "include_report": True, "series_offset": 0, "series_limit": 0,
        }, timeout=30))
        summary = dict(result)
        report = result.get("report")
        logs = report.get("logs") if isinstance(report, dict) else None
        if isinstance(logs, dict):
            report_copy = dict(report)
            logs_copy = dict(logs)
            truncated = {}
            for side in ("baseline", "mpc"):
                entries = logs.get(side)
                if isinstance(entries, list) and len(entries) > tail:
                    logs_copy[side] = entries[-tail:]
                    truncated[side] = {"returned": tail, "total": len(entries)}
            report_copy["logs"] = logs_copy
            summary["report"] = report_copy
            if truncated:
                summary["log_tail"] = {"limit": tail, "truncated": truncated}
        return {"run": summary}

    def job(self, job_id):
        if not isinstance(job_id, str) or not RUN_ID_RE.fullmatch(job_id):
            raise BoptestUIError("job_id must be exactly 16 lowercase hexadecimal characters")
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise BoptestUIError("BOPTEST job not found; select a recent MCP run instead", 404)
            return {"job": copy.deepcopy(job)}

    def progress(self):
        return self._read(lambda client: client.tool("boptest_progress", {}, timeout=10))

    def stop(self):
        return self._read(lambda client: client.tool("boptest_stop", {}, timeout=30))

    @staticmethod
    def check(raw):
        """The complete arguments of one test, or BoptestUIError."""
        if not isinstance(raw, dict):
            raise BoptestUIError("body must be a JSON object")
        try:
            config = validate_boptest_args(raw)
        except (ToolError, ValueError, TypeError, KeyError) as exc:
            raise BoptestUIError(str(exc), 400) from None
        return {key: config[key] for key in BOPTEST_ARGUMENT_KEYS if config[key] is not None}

    def start(self, raw, name=""):
        return self._start("boptest_run", self.check(raw), name)

    def start_sweep(self, raw):
        if not isinstance(raw, dict):
            raise BoptestUIError("body must be a JSON object")
        try:
            configs = validate_boptest_sweep_args(raw)
        except (ToolError, ValueError, TypeError, KeyError) as exc:
            raise BoptestUIError(str(exc), 400) from None
        arguments = {
            "testcase": configs[0]["testcase"],
            "variants": [{key: config[key] for key in BOPTEST_ARGUMENT_KEYS if key != "testcase" and config[key] is not None}
                         for config in configs],
        }
        return self._start("boptest_sweep", arguments)

    def _start(self, tool, arguments, name=""):
        with self.lock:
            if self.active is not None:
                raise BoptestUIError("another BOPTEST UI job is already running", 409)
            job_id = uuid.uuid4().hex[:16]
            job = {
                "job_id": job_id, "status": "running", "run_id": None, "run_ids": None,
                "comparison": None, "error": None, "created_at": datetime.now(timezone.utc).isoformat(),
                "config": arguments, "name": name,
            }
            self.jobs[job_id] = job
            self.active = job_id
            threading.Thread(target=self._run, args=(job_id, tool, arguments), daemon=True).start()
            return {"job": copy.deepcopy(job)}

    def _run(self, job_id, tool, arguments):
        run_id = None
        run_ids = None
        comparison = None
        error = None
        status = "complete"
        try:
            official = sum(item["scenario"] in OFFICIAL_RUNS for item in arguments.get("variants", [arguments]))
            timeout = 50 + (official * MAX_OFFICIAL_SECONDS or 1200)
            result = self._client(timeout=timeout).tool(tool, arguments, timeout=timeout)
            if tool == "boptest_sweep":
                run_ids = result.get("run_ids")
                if (not isinstance(run_ids, list) or len(run_ids) != len(arguments["variants"])
                        or any(not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id)
                               for run_id in run_ids)
                        or len(set(run_ids)) != len(run_ids)):
                    raise RuntimeError("MCP boptest_sweep returned invalid run_ids")
                comparison = result.get("comparison")
                if not isinstance(comparison, dict):
                    raise RuntimeError("MCP boptest_sweep returned no comparison")
            else:
                run_id = result.get("run_id")
                if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
                    raise RuntimeError("MCP boptest_run returned no valid run_id")
        except Exception as exc:
            status = "failed"
            error = str(exc)[:1000]
        with self.lock:
            job = self.jobs[job_id]
            job.update({
                "status": status, "run_id": run_id, "run_ids": run_ids, "comparison": comparison,
                "error": error, "completed_at": datetime.now(timezone.utc).isoformat(),
            })
            self.active = None
            while len(self.jobs) > 20:
                oldest = next(iter(self.jobs))
                del self.jobs[oldest]
            ended = copy.deepcopy(job)
        if self.on_done:
            self.on_done(ended)
