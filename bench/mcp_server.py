"""Authenticated, loopback-only MCP server for offline moprecont research runs."""
import argparse
import hmac
import json
import os
import re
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
from bench.boptest_data import OFFICIAL_EVAL_DAYS, OFFICIAL_IDENT_DAYS, OFFICIAL_RUNS
from bench.boptest_env import BOPTEST_TAG, LINUX_ONLY, TESTCASES, runs_here
from bench.boptest_to_contract import convert as convert_boptest_contract
from bench import mcp_lab
from bench.mcp_access import Access, at_home, on_this_computer
from bench.mcp_common import DEFAULT_DATA, PROTOCOL_VERSION, PROTOCOL_VERSIONS, ensure_token, token_file
from bench.replay_to_contract import convert as convert_contract
from bench.runtime import boptest_command, replay_command
from bench.run_registry import (
    RUN_ID_RE, RegistryError, RunRegistry, hash_live_case_sequence, inspect_contract, make_case_key,
)
from bench.scenarios import DEFAULT_SCENARIO, get_scenario, list_scenarios, load_scenarios

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_BODY = 1_000_000
MAX_RUN_SECONDS = 300
MAX_BOPTEST_SECONDS = 1200
MAX_SWEEP_SECONDS = 1200
MAX_OFFICIAL_SECONDS = 7200         # three weeks of simulation; 2 to 25 minutes, the largest house over an hour


class ToolError(Exception):
    pass


def _boptest_properties(scenarios, include_testcase=True):
    properties = {
        "scenario": {"type": "string", "enum": [*scenarios, *OFFICIAL_RUNS], "default": DEFAULT_SCENARIO,
                     "description": "boptest_<period>_<prices> is an official BOPTEST test: its window is fixed (one "
                                    "week to learn, two weeks of test), it has no gate and may take two hours"},
        "start_day": {"type": "number", "minimum": 0, "maximum": 365},
        "ident_days": {"type": "number", "minimum": 0.5, "maximum": 3},
        "eval_days": {"type": "number", "minimum": 0.25, "maximum": 7},
        "step": {"type": "number", "enum": [900, 1800, 2700, 3600], "default": 900},
        "gate": {"type": "boolean", "default": True},
        "fit_candidate": {"type": "string", "enum": ["auto", "no_anchor", "cm_target", "prior"], "default": "auto"},
        "no_fit": {"type": "boolean", "default": False},
        "lumped_fit": {"type": "boolean", "default": False, "description": "Obsolete, ignored"},
    }
    if include_testcase:
        return {"testcase": {"type": "string", "enum": sorted(TESTCASES)}, **properties}
    return properties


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
                    "thermal": {"type": "boolean", "default": False},
                },
            },
            "annotations": {"readOnlyHint": False, "destructiveHint": False,
                            "idempotentHint": False, "openWorldHint": False},
        },
        {
            "name": "boptest_run",
            "title": "Run a bounded BOPTEST gate or evaluation",
            "description": "Run identification and independent baseline/MPC BOPTEST trajectories. Requires the bench extra, FMU dependencies and possibly a one-time FMU download. Gate failure is returned as a completed report with report.ok=false. No Home Assistant I/O.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["testcase"],
                "properties": _boptest_properties(scenarios),
            },
            "annotations": {"readOnlyHint": False, "destructiveHint": False,
                            "idempotentHint": False, "openWorldHint": True},
        },
        {
            "name": "boptest_sweep",
            "title": "Run a bounded BOPTEST variant matrix",
            "description": "Run 1..4 variants sequentially with one shared deadline (1200 seconds, or 7200 per official BOPTEST test) and one run slot. Returns ordered variants/run_ids and the registry comparison; identical cases aggregate, distinct cases remain side-by-side. Requires the bench extra and FMU runtime. No Home Assistant I/O.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["testcase", "variants"],
                "properties": {
                    "testcase": {"type": "string", "enum": sorted(TESTCASES)},
                    "variants": {
                        "type": "array", "minItems": 1, "maxItems": 4,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": _boptest_properties(scenarios, include_testcase=False),
                        },
                    },
                },
            },
            "annotations": {"readOnlyHint": False, "destructiveHint": False,
                            "idempotentHint": False, "openWorldHint": True},
        },
        {
            "name": "boptest_progress",
            "title": "Show how far a BOPTEST run is",
            "description": "Return the run_id and the step the busy BOPTEST run is at, or running=false.",
            "inputSchema": {"type": "object", "additionalProperties": False},
            "annotations": {"readOnlyHint": True, "destructiveHint": False,
                            "idempotentHint": True, "openWorldHint": False},
        },
        {
            "name": "boptest_stop",
            "title": "Stop the BOPTEST run that is busy",
            "description": "Stop the BOPTEST run or sweep that is busy; it is kept in the list as failed. Finished runs stay.",
            "inputSchema": {"type": "object", "additionalProperties": False},
            "annotations": {"readOnlyHint": False, "destructiveHint": True,
                            "idempotentHint": True, "openWorldHint": False},
        },
        {
            "name": "runs_list",
            "title": "List offline runs",
            "description": "List bounded run metadata and artifact references, newest first. No file contents or live data.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                },
            },
            "annotations": {"readOnlyHint": True, "destructiveHint": False,
                            "idempotentHint": True, "openWorldHint": False},
        },
        {
            "name": "run_get",
            "title": "Get an offline run",
            "description": "Get run metadata, its synthetic report and an optional bounded page of contract-v1.1 steps.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["run_id"],
                "properties": {
                    "run_id": {"type": "string", "pattern": "^[0-9a-f]{16}$"},
                    "include_report": {"type": "boolean", "default": True},
                    "series_offset": {"type": "integer", "minimum": 0, "default": 0},
                    "series_limit": {"type": "integer", "minimum": 0, "maximum": 500, "default": 0},
                },
            },
            "annotations": {"readOnlyHint": True, "destructiveHint": False,
                            "idempotentHint": True, "openWorldHint": False},
        },
        {
            "name": "runs_compare",
            "title": "Compare offline A/B runs",
            "description": "Compare base vs MPC within runs. Identical case_key and contract semantics may be aggregated; different valid keys are side-by-side only and never summed. Incompatible semantics and legacy multi-runs are refused; replay plan KPIs are never realized savings.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["run_ids"],
                "properties": {
                    "run_ids": {
                        "type": "array", "minItems": 1, "maxItems": 50, "uniqueItems": True,
                        "items": {"type": "string", "pattern": "^[0-9a-f]{16}$"},
                    },
                },
            },
            "annotations": {"readOnlyHint": True, "destructiveHint": False,
                            "idempotentHint": True, "openWorldHint": False},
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


def _boolean(args, key, default):
    value = args.get(key, default)
    if not isinstance(value, bool):
        raise ToolError(f"{key} must be a boolean")
    return value


def validate_replay_args(args):
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    allowed = {"days", "step_s", "workers", "seed", "scenario", "thermal"}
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
    thermal = _boolean(args, "thermal", False)
    if thermal and workers != 1:
        raise ToolError("thermal replay requires workers=1 because plant trajectories are path-dependent")
    if thermal and step_s % 900 != 0:
        raise ToolError("thermal replay requires step_s to be a multiple of 900")
    cycles = int(days * 86400 / step_s)
    if not 1 <= cycles <= 192:
        raise ToolError("days and step_s must produce between 1 and 192 cycles")
    return days, step_s, workers, seed, scenario, thermal


def _unknown_args(args, allowed):
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise ToolError(f"unknown arguments: {', '.join(unknown)}")


def validate_boptest_args(args):
    allowed = {"testcase", "scenario", "start_day", "ident_days", "eval_days", "step",
               "gate", "fit_candidate", "no_fit", "lumped_fit"}
    _unknown_args(args, allowed)
    testcase = args.get("testcase")
    if testcase not in TESTCASES:
        raise ToolError(f"unknown testcase: {testcase}")
    scenario = args.get("scenario", DEFAULT_SCENARIO)
    if not isinstance(scenario, str) or scenario not in [*list_scenarios(), *OFFICIAL_RUNS]:
        raise ToolError(f"unknown scenario: {scenario}")
    official = scenario in OFFICIAL_RUNS
    if official:
        fixed = {"start_day": None, "ident_days": OFFICIAL_IDENT_DAYS, "eval_days": OFFICIAL_EVAL_DAYS, "gate": False}
        for key, value in fixed.items():
            if args.get(key) not in (None, value):
                raise ToolError(f"{key} is fixed in an official BOPTEST test")
        args = {key: value for key, value in args.items() if key not in fixed}
        args["gate"] = False
    spec = {} if official else get_scenario(scenario)
    start_day = _number(args, "start_day", float(spec.get("start_day", 350.0)), 0, 365)
    ident_days = _number(args, "ident_days", float(spec.get("ident_days", 3.0)), 0.5, 3)
    eval_days = _number(args, "eval_days", float(spec.get("eval_days", 7.0)), 0.25, 7)
    step = _number(args, "step", 900, 900, 3600)
    if step not in {900, 1800, 2700, 3600}:
        raise ToolError("step must be one of 900, 1800, 2700 or 3600")
    gate = _boolean(args, "gate", True)
    fit_candidate = args.get("fit_candidate", "auto")
    if fit_candidate not in {"auto", "no_anchor", "cm_target", "prior"}:
        raise ToolError("invalid fit_candidate")
    no_fit = _boolean(args, "no_fit", False)
    lumped_fit = _boolean(args, "lumped_fit", False)
    if gate:
        ident_days = min(ident_days, 2.5)
        eval_days = min(eval_days, 3.0)
    if official:
        start_day, ident_days, eval_days = fixed["start_day"], fixed["ident_days"], fixed["eval_days"]
    elif start_day + ident_days + eval_days > 365:
        raise ToolError("start_day + ident_days + eval_days must not exceed 365")
    if gate and testcase == "bestest_air":
        start_day = 340.0                       # the window of the CI gate, whatever valid day was asked
    return {
        "testcase": testcase, "scenario": scenario, "scenario_spec": spec,
        "start_day": start_day, "ident_days": ident_days, "eval_days": eval_days,
        "step": step, "gate": gate, "fit_candidate": fit_candidate,
        "no_fit": no_fit, "lumped_fit": lumped_fit, "boptest_tag": BOPTEST_TAG,
    }


def validate_boptest_sweep_args(args):
    _unknown_args(args, {"testcase", "variants"})
    testcase = args.get("testcase")
    if testcase not in TESTCASES:
        raise ToolError(f"unknown testcase: {testcase}")
    variants = args.get("variants")
    if not isinstance(variants, list) or not 1 <= len(variants) <= 4:
        raise ToolError("variants must contain between 1 and 4 objects")
    configs = []
    for variant in variants:
        if not isinstance(variant, dict) or "testcase" in variant:
            raise ToolError("each variant must be an object without its own testcase")
        configs.append(validate_boptest_args({"testcase": testcase, **variant}))
    return configs


def validate_runs_list_args(args):
    _unknown_args(args, {"offset", "limit"})
    return (_integer(args, "offset", 0, 0, 1_000_000),
            _integer(args, "limit", 20, 1, 100))


def validate_run_get_args(args):
    _unknown_args(args, {"run_id", "include_report", "series_offset", "series_limit"})
    run_id = args.get("run_id")
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise ToolError("run_id must be exactly 16 lowercase hexadecimal characters")
    include_report = args.get("include_report", True)
    if not isinstance(include_report, bool):
        raise ToolError("include_report must be a boolean")
    return (run_id, include_report,
            _integer(args, "series_offset", 0, 0, 1_000_000),
            _integer(args, "series_limit", 0, 0, 500))


def validate_runs_compare_args(args):
    _unknown_args(args, {"run_ids"})
    run_ids = args.get("run_ids")
    if (not isinstance(run_ids, list) or not 1 <= len(run_ids) <= 50
            or any(not isinstance(r, str) or not RUN_ID_RE.fullmatch(r) for r in run_ids)
            or len(set(run_ids)) != len(run_ids)):
        raise ToolError("run_ids must contain 1..50 unique valid run IDs")
    return run_ids


def write_manifest(run_dir, manifest):
    temporary = run_dir / ".run.json.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        f.write(json.dumps(manifest, allow_nan=False, indent=1) + "\n")
    os.replace(temporary, run_dir / "run.json")


class ReplayRunner:
    def __init__(self, data_dir):
        self.registry = RunRegistry(data_dir)
        self.data = self.registry.data
        self.runs = self.registry.runs
        self.audit_path = self.data / "mcp_audit.jsonl"
        self.run_slot = threading.BoundedSemaphore(1)
        self.rate_lock = threading.Lock()
        self.audit_lock = threading.Lock()
        self.calls, self.guest_calls = deque(), deque()
        self.busy = None                       # (run_id, process, log) of the BOPTEST run that is busy
        self.stopped = threading.Event()

    def audit(self, tool, status, **details):
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "tool": tool,
               "status": status, **details}
        with self.audit_lock:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(rec, allow_nan=False) + "\n")

    def check_rate(self, guest=False):
        now, calls = time.monotonic(), self.guest_calls if guest else self.calls        # an assistant never keeps the app waiting
        with self.rate_lock:
            while calls and now - calls[0] > 60:
                calls.popleft()
            if len(calls) >= 30:
                raise ToolError("rate limit exceeded; retry in a minute")
            calls.append(now)

    def call(self, name, args, guest=False):
        if name != "boptest_progress" or guest:                 # the app asks this every two seconds
            self.check_rate(guest)
        try:
            if name in mcp_lab.NAMES:
                return mcp_lab.call(self.data, name, args)
            if name == "scenarios_list":
                if args:
                    raise ToolError("scenarios_list takes no arguments")
                return {"scenarios": load_scenarios()}
            if name == "replay_run":
                return self.replay(*validate_replay_args(args))
            if name == "boptest_run":
                config = validate_boptest_args(args)
                if not runs_here():
                    raise ToolError(LINUX_ONLY)
                return self.boptest(config)
            if name == "boptest_sweep":
                configs = validate_boptest_sweep_args(args)
                if not runs_here():
                    raise ToolError(LINUX_ONLY)
                return self.boptest_sweep(configs)
            if name in ("boptest_progress", "boptest_stop"):
                if args:
                    raise ToolError(f"{name} takes no arguments")
                return self.progress() if name == "boptest_progress" else self.stop()
            if name == "runs_list":
                return self.registry.list(*validate_runs_list_args(args))
            if name == "run_get":
                run_id, include_report, offset, limit = validate_run_get_args(args)
                return self.registry.get(run_id, include_report=include_report, offset=offset, limit=limit)
            if name == "runs_compare":
                return self.registry.compare(validate_runs_compare_args(args))
            raise ToolError(f"unknown tool: {name}")
        except (RegistryError, mcp_lab.LabError) as exc:
            raise ToolError(str(exc)) from exc

    def without_names(self, result):
        """What an assistant gets to see when it should not know how the rooms are called: Room 1, Room 2, and House."""
        from bench.library import Library, LibraryError
        from bench.share import Pack
        library, names, house_names = Library(self.data), [], []
        ids = [r.get("run_id") for r in [result, *(result.get("runs") or []), *(result.get("variants") or [])] if isinstance(r, dict)]
        for run_id in filter(None, ids):
            try:
                house, case = library._read(run_id, "house.json"), library._read(run_id, "case.json")
                names += [r["name"] for r in house.get("rooms") or []] + list(((case.get("goals") or {}).get("setpoints") or {}))
                house_names.append(house.get("name"))
            except (LibraryError, KeyError, TypeError, AttributeError):
                continue
        for house in (result.get("app"), result.get("real")):              # house_get
            if isinstance(house, dict):
                names += [r["name"] for r in house["rooms"]]
                house_names.append(house.get("name"))
        house_names = sorted({n for n in house_names if n and len(n) > 2}, key=len, reverse=True)

        def values(x):                                                  # a name can be an ordinary word: fields keep theirs
            if isinstance(x, dict):
                return {k: values(v) for k, v in x.items()}
            if isinstance(x, list):
                return [values(v) for v in x]
            for name in house_names if isinstance(x, str) else ():
                x = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", "House", x)
            return x
        return values(Pack(names).clean(result))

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

    def replay(self, days, step_s, workers, seed, scenario, thermal=False):
        if thermal and workers != 1:
            raise ToolError("thermal replay requires workers=1")
        if thermal and step_s % 900 != 0:
            raise ToolError("thermal replay requires step_s to be a multiple of 900")
        if not self.run_slot.acquire(blocking=False):
            raise ToolError("another offline run is already running; retry when it finishes")
        run_id = uuid.uuid4().hex[:16]
        run_dir = self.runs / run_id
        manifest = None
        try:
            run_dir.mkdir()
            live = run_dir / "live.jsonl"
            report_path = run_dir / "report.json"
            contract = run_dir / "contract.jsonl"
            log_path = run_dir / "replay.log"
            case_name = scenario or "synthetic_year"
            artifacts = {
                "manifest": run_dir / "run.json", "live": live, "report": report_path,
                "contract": contract, "log": log_path,
            }
            files = {key: path.relative_to(self.data).as_posix() for key, path in artifacts.items()}
            manifest = {
                "manifest_version": 1,
                "run_id": run_id,
                "kind": "replay",
                "status": "running",
                "case_name": case_name,
                "engine_version": __version__,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "config": {"days": days, "step_s": step_s, "seed": seed, "scenario": scenario,
                           "outlook": False, "thermal": thermal},
                "files": files,
            }
            write_manifest(run_dir, manifest)
            cmd = replay_command(["--days", str(days), "--step-s", str(step_s),
                                  "--workers", str(workers), "--seed", str(seed),
                                  "--live", str(live), "--out", str(report_path)])
            if scenario:
                cmd += ["--scenario", scenario]
            if thermal:
                cmd += ["--thermal"]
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
            effective_scenario = (report.get("scenario") or {}).get("name") or scenario
            case_name = effective_scenario or "synthetic_year"
            manifest["case_name"] = case_name
            manifest["config"]["scenario"] = effective_scenario
            convert_contract(str(live), str(contract), case=run_id)
            contract_summary, _ = inspect_contract(contract)
            case_sha256 = hash_live_case_sequence(live)
            case_key = make_case_key(
                "replay", case_name, manifest["config"], contract_summary["goals_sha256"], __version__,
                case_sha256=case_sha256,
            )
            manifest.update({
                "status": "complete",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "case_key": case_key,
                "case_sha256": case_sha256,
                "report_ok": report.get("ok") if isinstance(report.get("ok"), bool) else None,
            })
            write_manifest(run_dir, manifest)
            return {
                "run_id": run_id,
                "case_name": case_name,
                "case_key": case_key,
                "case_sha256": case_sha256,
                "report": report,
                "contract_meta": contract_summary["contract_meta"],
                "contract_steps": contract_summary["contract_steps"],
                "files": files,
            }
        except Exception as exc:
            if manifest is not None:
                manifest.update({
                    "status": "stopped" if self.stopped.is_set() and "stopped" in str(exc) else "failed",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[-1000:],
                })
                try:
                    write_manifest(run_dir, manifest)
                except OSError:
                    pass
            raise
        finally:
            self.run_slot.release()

    def progress(self):
        busy = self.busy
        if busy is None:
            return {"running": False}
        run_id, _, log = busy
        try:
            lines = [line.strip() for line in log.read_text(errors="replace").splitlines()]
        except OSError:
            lines = []
        # EnergyPlus writes a log of its own in between
        ours = [line for line in lines if line.startswith(("MPC day", "moprecont MPC", "simulating", "downloading"))]
        return {"running": True, "run_id": run_id, "progress": ours[-1] if ours else ""}

    def stop(self):
        self.stopped.set()                     # also for the rest of a sweep; a new run clears it
        busy = self.busy
        if busy is None:
            return {"stopped": False}
        self._stop_process(busy[1])
        return {"stopped": True, "run_id": busy[0]}

    def boptest(self, config):
        limit = MAX_OFFICIAL_SECONDS if config["scenario"] in OFFICIAL_RUNS else MAX_BOPTEST_SECONDS
        return self._boptest(config, limit, locked=False)

    def _boptest(self, config, timeout, locked):
        if not locked and not self.run_slot.acquire(blocking=False):
            raise ToolError("another offline run is already running; retry when it finishes")
        if not locked:
            self.stopped.clear()
        run_id = uuid.uuid4().hex[:16]
        run_dir = self.runs / run_id
        manifest = None
        try:
            if self.stopped.is_set():
                raise ToolError("the sweep was stopped")
            run_dir.mkdir()
            report_path = run_dir / "report.json"
            contract = run_dir / "contract.jsonl"
            log_path = run_dir / "replay.log"
            artifacts = {
                "manifest": run_dir / "run.json", "report": report_path,
                "contract": contract, "log": log_path,
            }
            files = {key: path.relative_to(self.data).as_posix() for key, path in artifacts.items()}
            manifest = {
                "manifest_version": 1,
                "run_id": run_id,
                "kind": "boptest",
                "status": "running",
                "case_name": config["testcase"],
                "engine_version": __version__,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "config": config,
                "files": files,
            }
            write_manifest(run_dir, manifest)
            if config["scenario"] in OFFICIAL_RUNS:
                period, prices = OFFICIAL_RUNS[config["scenario"]]
                window = ["--period", period, "--prices", prices]
            else:
                window = ["--scenario", config["scenario"], "--start-day", str(config["start_day"]),
                          "--ident-days", str(config["ident_days"]), "--eval-days", str(config["eval_days"])]
            cmd = boptest_command([
                   "--testcase", config["testcase"], *window,
                   "--step", str(config["step"]),
                   "--fit-candidate", config["fit_candidate"],
                   "--out", str(report_path)])
            if config["gate"]:
                cmd.append("--gate")
            if config["no_fit"]:
                cmd.append("--no-fit")
            if config["lumped_fit"]:
                cmd.append("--lumped-fit")
            with open(log_path, "w") as log:
                proc = subprocess.Popen(
                    cmd, cwd=run_dir, env=self._environment(), stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=os.name != "nt",
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
                )
                self.busy = (run_id, proc, log_path)
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    self._stop_process(proc)
                    raise ToolError(f"boptest {run_id} exceeded {round(timeout)} seconds") from exc
                finally:
                    self.busy = None
            if self.stopped.is_set():
                raise ToolError(f"boptest {run_id} was stopped")
            if proc.returncode not in {0, 1} or (proc.returncode == 1 and not config["gate"]):
                tail = log_path.read_text(errors="replace")[-2000:]
                raise ToolError(f"boptest {run_id} failed: {tail}")
            try:
                report = json.loads(report_path.read_text())
            except (OSError, ValueError) as exc:
                tail = log_path.read_text(errors="replace")[-2000:]
                raise ToolError(f"boptest {run_id} produced no valid report: {tail}") from exc
            gate = report.get("gate")
            if config["gate"] and (not isinstance(gate, dict) or "passed" not in gate):
                raise ToolError(f"boptest {run_id} has no machine-readable gate result")
            if proc.returncode == 1 and gate.get("passed") is not False:
                tail = log_path.read_text(errors="replace")[-2000:]
                raise ToolError(f"boptest {run_id} failed: {tail}")
            if proc.returncode == 0 and config["gate"] and gate.get("passed") is False:
                raise ToolError(f"boptest {run_id} returned an inconsistent gate status")
            convert_boptest_contract(str(report_path), str(contract), case=run_id)
            contract_summary, _ = inspect_contract(contract)
            case_key = make_case_key(
                "boptest", config["testcase"], config, contract_summary["goals_sha256"], __version__,
            )
            manifest.update({
                "status": "complete",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "case_key": case_key,
                "report_ok": report.get("ok") if isinstance(report.get("ok"), bool) else None,
            })
            write_manifest(run_dir, manifest)
            return {
                "run_id": run_id,
                "case_name": config["testcase"],
                "case_key": case_key,
                "report": report,
                "contract_meta": contract_summary["contract_meta"],
                "contract_steps": contract_summary["contract_steps"],
                "files": files,
            }
        except Exception as exc:
            if manifest is not None:
                manifest.update({
                    "status": "stopped" if self.stopped.is_set() and "stopped" in str(exc) else "failed",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[-1000:],
                })
                try:
                    write_manifest(run_dir, manifest)
                except OSError:
                    pass
            raise
        finally:
            if not locked:
                self.run_slot.release()

    def boptest_sweep(self, configs):
        if not self.run_slot.acquire(blocking=False):
            raise ToolError("another offline run is already running; retry when it finishes")
        self.stopped.clear()
        limit = sum(MAX_OFFICIAL_SECONDS for c in configs if c["scenario"] in OFFICIAL_RUNS) or MAX_SWEEP_SECONDS
        deadline = time.monotonic() + limit
        run_ids = []
        try:
            for config in configs:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ToolError(f"boptest sweep exceeded {limit} seconds")
                result = self._boptest(config, remaining, locked=True)
                run_ids.append(result["run_id"])
            return {
                "variants": configs,
                "run_ids": run_ids,
                "comparison": self.registry.compare(run_ids),
            }
        finally:
            self.run_slot.release()


class MCPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, runner, token):
        super().__init__(address, handler)
        self.runner = runner
        self.token = token
        self.access = Access(runner.data)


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
        host, caller = self.headers.get("Host", ""), self.client_address[0]
        if not at_home(caller):                      # the server is never one for the internet
            return False
        try:
            if on_this_computer(caller) and urlparse("http://" + host).hostname not in {"127.0.0.1", "localhost"}:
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
        """Sets ``guest``: None for the app itself, else what an assistant may do here (see mcp_access)."""
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        if scheme != "Bearer":                       # Home Assistant only knows an address: the key can be its last part
            token = urlparse(self.path).path[len("/mcp/"):] if self.path.startswith("/mcp/") else ""
        here, token = on_this_computer(self.client_address[0]), token.encode("utf-8", "replace")
        self.guest = None
        if here and hmac.compare_digest(token, self.server.token.encode()):
            return True
        access = self.server.access.now()
        self.guest = access
        return bool(access["on"] and access["key"] and (here or access["reach"] == "network") and hmac.compare_digest(token, access["key"].encode()))

    def _tools(self):
        reader = self.guest is not None and not self.guest["run"]
        return [t for t in tool_definitions() + mcp_lab.TOOLS if not reader or t["annotations"]["readOnlyHint"]]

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
        if urlparse(self.path).path != "/mcp" and not self.path.startswith("/mcp/"):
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
        if method != "initialize" and self.headers.get("MCP-Protocol-Version") not in PROTOCOL_VERSIONS:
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
            wanted = params["protocolVersion"]
            client = params.get("clientInfo")
            if self.guest is not None and isinstance(client, dict):
                self.server.runner.audit("initialize", "ok", via=str(client.get("title") or client.get("name") or "?")[:60])
            return self._rpc_result(request_id, {
                "protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "moprecont", "title": "HeatMind Lab", "version": __version__},
                "instructions": "HeatMind Lab: a simulated house with the controller of HeatMind. To find out what a change does (battery, panels, insulation, contract, "
                                "profile, wish), look at the house with house_get, start what_if_run and read what_if_get. boptest_run and replay_run are for research; a long run is "
                                "in runs_list when it is done. Simulations only: nothing here can change a real house or read it live.",
            })
        if method == "ping":
            return self._rpc_result(request_id, {})
        if method == "tools/list":
            return self._rpc_result(request_id, {"tools": self._tools()})
        if method != "tools/call":
            return self._rpc_error(request_id, -32601, f"Method not found: {method}")
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return self._rpc_error(request_id, -32602, "tools/call requires name and object arguments")
        if name not in {tool["name"] for tool in self._tools()}:
            return self._rpc_error(request_id, -32602, f"Unknown tool: {name}")
        try:
            guest = self.guest
            result = self.server.runner.call(name, args, **({"guest": True} if guest is not None else {}))
            if guest is not None and not guest["names"]:
                result = self.server.runner.without_names(result)
            self.server.runner.audit(name, "ok", run_id=result.get("run_id"), **({"via": "assistant"} if guest is not None else {}))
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
    parser.add_argument("--bind", default="127.0.0.1", choices=["127.0.0.1", "localhost", "0.0.0.0"],
                        help="0.0.0.0 lets in who has the key of access.json from the home network, when that is allowed there")
    parser.add_argument("--data", default=DEFAULT_DATA)
    args = parser.parse_args(argv)
    if args.bind == "0.0.0.0" and not (lambda a: a["on"] and a["reach"] == "network")(Access(args.data).now()):
        parser.error("argument --bind: invalid choice: '0.0.0.0' as long as access from the home network is off (see access.json)")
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
        runner.stop()                          # a run has a process group of its own and would go on alone
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
