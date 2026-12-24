"""Local replay UI and control API.

    moprecont-replay --days 7 --workers 2
    python3 -m bench.serve --data /tmp/moprecont-replay --no-start

The server binds to loopback only. Runtime files live outside the installed package;
only the UI, replay feed, report and documented API routes are served.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from bench.boptest_ui import BoptestJobs, BoptestUIError
from bench.ha_source import FILES as HA_FILES, HAError, HomeAssistant
from bench import houses
from bench.house_ui import FILES as HOUSE_FILES, HouseBook, HouseRunner
from bench.mcp_common import DEFAULT_DATA as MCP_DEFAULT_DATA
from bench.runtime import replay_command
from bench.scenarios import list_scenarios
from moprecont import simcase

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.dirname(os.path.abspath(__file__))
UI = os.path.join(BENCH, "replay_live.html")
DEFAULT_DATA = os.environ.get("MOPRECONT_REPLAY_DIR") or str(Path.home() / ".moprecont" / "replay")
RUNTIME = DEFAULT_DATA
GOALS = os.path.join(RUNTIME, "goals.json")
LIVE = os.path.join(RUNTIME, "live.jsonl")
OUT = os.path.join(RUNTIME, "replay_year.json")
LOG = os.path.join(RUNTIME, "replay_year.log")
CLOG = os.path.join(RUNTIME, "control.log")
BOPTEST = None
HOUSE = None
HA = None
BOOK = None
APP = os.path.join(BENCH, "app.html")
HOUSES_UI = os.path.join(BENCH, "houses.html")


def dashboard():
    """The HeatMind pages (Diorama, control) of heatmind-dashboard, where bench.get_dashboard put them."""
    places = [os.environ.get("MOPRECONT_DASHBOARD"), os.path.join(BENCH, "web", "heatmind-dashboard.js"),
              os.path.join(RUNTIME, "heatmind-dashboard.js")]
    return next((p for p in places if p and os.path.isfile(p)), places[1])



def configure(data_dir):
    global RUNTIME, GOALS, LIVE, OUT, LOG, CLOG
    RUNTIME = os.path.abspath(os.path.expanduser(data_dir))
    os.makedirs(RUNTIME, exist_ok=True)
    GOALS = os.path.join(RUNTIME, "goals.json")
    LIVE = os.path.join(RUNTIME, "live.jsonl")
    OUT = os.path.join(RUNTIME, "replay_year.json")
    LOG = os.path.join(RUNTIME, "replay_year.log")
    CLOG = os.path.join(RUNTIME, "control.log")


def read_case():
    try:
        with open(GOALS) as f:
            raw = json.load(f)
    except FileNotFoundError:
        return simcase.default_case()
    return simcase.normalize_case(raw)


def write_case(case):
    temporary = GOALS + ".tmp"
    with open(temporary, "w") as f:
        json.dump(case, f, indent=1)
    os.replace(temporary, GOALS)


def case_response(case):
    out = {"ok": True, "case": case, "goals": simcase.legacy_goals(case),
           "profiles": simcase.profiles(), "scenarios": list_scenarios()}
    if BOOK is not None and BOOK.chosen():         # without a chosen house the replay has its own four rooms
        house = BOOK.current()
        out["house"] = {"name": house["name"], "battery": bool(house["battery_kwh"]), "car": bool(house["car_kwh"]),
                        "rooms": [{"id": houses.slug(r["name"]), "name": r["name"], "heated": r["heated"], "wish": r["wish"]}
                                  for r in houses.ordered(house)]}
    return out


def move_in(house):
    """The goals of the replay follow the rooms of a newly chosen house."""
    with CTL.lock:
        case = read_case()
        case["goals"]["setpoints"] = {r["name"]: r["wish"] for r in house["rooms"] if r["heated"]}
        ids = [houses.slug(r["name"]) for r in houses.ordered(house)]
        if case["devices"]["blinds"]["zone"] not in ids:
            case["devices"]["blinds"]["zone"] = ids[0]
        write_case(simcase.normalize_case(case))


def houses_post(action, raw):
    """use, save, delete, check, from-ha: everything the page with houses can do."""
    if action == "check":
        return BOOK.check(raw)
    if action == "save":
        return BOOK.save(raw)
    if action == "delete":
        return BOOK.delete(raw)
    if action == "from-ha":
        house, notes = houses.from_heatmind(HA.file("mpc.json"), str(raw.get("name") or "My house")[:60])
        return {"house": house, "facts": houses.facts(house), "notes": notes}
    if action == "use":
        house = BOOK.use(raw)
        move_in(house)
        log_ctl("house", source=house["source"], rooms=len(house["rooms"]))
        if HOUSE.running():
            scenario = HOUSE.status().get("scenario")
            HOUSE.command("reset", {"scenario": scenario} if scenario in list_scenarios() else {})
        return {"house": house, "facts": houses.facts(house)}
    raise ValueError("unknown action")


def log_ctl(action, **details):
    rec = {"ts": round(time.time(), 1), "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "action": action, **details}
    try:
        with open(CLOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass
    print(f"[serve] ctl {action} {details}", flush=True)


class Ctl:
    proc = None
    run = str(time.time_ns())     # names the feed file: a page with another run starts over
    workers = 0
    days = 365.0
    step_s = 3600.0
    seed = 20261213
    scenario = None
    outlook = False
    thermal = False
    paused = False
    lock = threading.Lock()


CTL = Ctl()


def _query_number(query, key, default, integer=False):
    raw = query.get(key, [None])[0]
    if raw is None:
        return default
    try:
        value = int(raw) if integer else float(raw)
    except (TypeError, ValueError):
        kind = "an integer" if integer else "a number"
        raise ValueError(f"{key} must be {kind}") from None
    if not integer and not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def _query_boolean(query, key, default):
    raw = query.get(key, [None])[0]
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{key} must be true or false")


def _query_int(query, key, default):
    raw = query.get(key, [str(default)])[0]
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise BoptestUIError(f"{key} must be an integer") from None


def restart_settings(query):
    settings = {
        "workers": _query_number(query, "workers", CTL.workers or 24, integer=True),
        "days": _query_number(query, "days", CTL.days),
        "step_s": _query_number(query, "step_s", CTL.step_s),
        "seed": _query_number(query, "seed", CTL.seed, integer=True),
        "outlook": _query_boolean(query, "outlook", CTL.outlook),
        "thermal": _query_boolean(query, "thermal", CTL.thermal),
    }
    settings["workers"] = max(1, min(settings["workers"], os.cpu_count() or 4))
    if settings["days"] <= 0 or settings["step_s"] <= 0:
        raise ValueError("days and step_s must be positive")
    if settings["thermal"] and settings["workers"] != 1:
        raise ValueError("thermal replay requires workers=1 because plant trajectories are path-dependent")
    if settings["thermal"] and settings["step_s"] % 900 != 0:
        raise ValueError("thermal replay requires step_s to be a multiple of 900")
    if not 0 <= settings["seed"] <= 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-1")
    cycles = settings["days"] * 86400 / settings["step_s"]
    if not math.isfinite(cycles) or cycles < 1:
        raise ValueError("days and step_s must produce a finite run of at least one cycle")
    return settings


def _pythonpath():
    entries = [ROOT, os.path.join(ROOT, "src")]
    if os.environ.get("PYTHONPATH"):
        entries.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(entries)


def start_replay(workers):
    stop_replay()
    CTL.run = str(time.time_ns())
    for path in (LIVE, LIVE + ".plan"):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    cmd = replay_command(["--days", str(CTL.days), "--step-s", str(CTL.step_s),
                          "--seed", str(CTL.seed), "--workers", str(workers),
                          "--live", LIVE, "--out", OUT])
    if CTL.scenario:
        cmd += ["--scenario", CTL.scenario]
    if BOOK is not None and BOOK.chosen():
        cmd += ["--house", BOOK.chosen()]
    if CTL.outlook:
        cmd += ["--outlook"]
    if CTL.thermal:
        cmd += ["--thermal"]
    env = dict(os.environ, PYTHONPATH=_pythonpath(), MOPRECONT_REPLAY_GOALS=GOALS)
    with open(LOG, "w") as log:
        CTL.proc = subprocess.Popen(
            cmd, cwd=RUNTIME, env=env, stdin=subprocess.DEVNULL,         # see bench.runtime.new_group
            stdout=log, stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
        )
    CTL.workers = workers
    CTL.paused = False
    log_ctl("start", workers=workers, pid=CTL.proc.pid, days=CTL.days,
            step_s=CTL.step_s, seed=CTL.seed, scenario=CTL.scenario, outlook=CTL.outlook,
            thermal=CTL.thermal)
    print(f"[serve] replay started: workers={workers} pid={CTL.proc.pid}", flush=True)


def stop_replay():
    proc = CTL.proc
    if proc and proc.poll() is None:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=10, check=False)
                proc.wait(timeout=10)
            else:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
        except Exception:
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        log_ctl("stop", pid=proc.pid)
    CTL.proc = None
    CTL.paused = False


def last_record(path, tail=1 << 18):
    """The last complete JSON line of a file that is still growing, without reading all of it."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - tail))
            lines = f.read().splitlines()
    except FileNotFoundError:
        return {}
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            return rec
    return {}


def status():
    rec = last_record(LIVE)
    k, n, done, report = rec.get("k"), rec.get("n"), bool(rec.get("done")), rec.get("report")
    if not done:
        try:
            with open(OUT) as f:
                report = json.load(f)
        except (OSError, ValueError):
            report = None
    return {"running": CTL.proc is not None and CTL.proc.poll() is None,
            "paused": CTL.paused, "workers": CTL.workers, "days": CTL.days,
            "step_s": CTL.step_s, "seed": CTL.seed, "seed_text": str(CTL.seed), "outlook": CTL.outlook,
            "thermal": CTL.thermal, "k": k, "n": n, "done": done, "report": report}


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        # the pages work with what this server gives them and nothing else
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline' 'unsafe-eval' data: blob:; "
                                                    "frame-ancestors 'self'; form-action 'self'")
        super().end_headers()

    def _json(self, obj, code=200, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except FileNotFoundError:
            return self._json({"error": "not found"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _feed(self, query):
        """The complete feed lines from byte ``from`` of run ``run`` on; from the start for another run."""
        run = CTL.run
        try:
            start = int(query["from"][0])
        except ValueError:
            start = 0
        try:
            with open(LIVE, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                if query.get("run") != [run] or not 0 <= start <= size:
                    start = 0
                f.seek(start)
                body = f.read()
        except FileNotFoundError:
            start, body = 0, b""
        body = body[:body.rfind(b"\n") + 1]
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Feed-Run", run)
        self.send_header("X-Feed-From", str(start))
        self.send_header("X-Feed-Next", str(start + len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        host = self.headers.get("Host", "")
        try:
            return urlparse("http://" + host).hostname in {"127.0.0.1", "localhost"}
        except ValueError:
            return False

    def _post_ok(self):
        if not self._host_ok():
            return False
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlparse(origin)
                if parsed.scheme != "http" or parsed.netloc.lower() != self.headers.get("Host", "").lower():
                    return False
            except ValueError:
                return False
        return self.headers.get("Sec-Fetch-Site", "same-origin") in {"same-origin", "none"}

    def _boptest(self, callback, code=200):
        if BOPTEST is None:
            return self._json({"ok": False, "error": "BOPTEST UI is not configured"}, 503)
        try:
            result = callback()
        except BoptestUIError as exc:
            return self._json({"ok": False, "error": str(exc)}, exc.status)
        return self._json({"ok": True, **result}, code)

    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "invalid host"}, 403)
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/status":
            return self._json(status())
        if path == "/api/house":
            return self._json({**HOUSE.status(), "pages": os.path.isfile(dashboard()), "scenarios": list_scenarios()})
        if path == "/api/ha":
            return self._json(HA.status())
        if path == "/api/houses":
            lang = parse_qs(parsed.query).get("lang", ["en"])[0]
            return self._json({**BOOK.overview(lang), "connected": HA.status()["connected"]})
        if path.startswith("/ha/house/") and path[10:] in HA_FILES:
            try:
                return self._json(HA.file(path[10:]))
            except HAError as exc:
                return self._json({"error": str(exc)}, 502)
        if path.startswith("/local/house/") and path[13:] in HOUSE_FILES:
            return self._file(HOUSE.file(path[13:]), "application/json")
        if path == "/api/boptest/options":
            return self._boptest(lambda: BOPTEST.options())
        if path == "/api/boptest/runs":
            query = parse_qs(parsed.query, keep_blank_values=True)
            return self._boptest(lambda: BOPTEST.runs(_query_int(query, "limit", 20)))
        if path == "/api/boptest/compare":
            query = parse_qs(parsed.query, keep_blank_values=True)
            ids = query.get("ids", [""])[0].split(",")
            return self._boptest(lambda: BOPTEST.compare(ids))
        if path == "/api/boptest/run":
            query = parse_qs(parsed.query, keep_blank_values=True)
            run_id = query.get("id", [""])[0]
            return self._boptest(lambda: BOPTEST.run(
                run_id, _query_int(query, "tail", 200)))
        if path == "/api/boptest/progress":
            return self._boptest(lambda: BOPTEST.progress())
        if path == "/api/boptest/job":
            query = parse_qs(parsed.query, keep_blank_values=True)
            return self._boptest(lambda: BOPTEST.job(query.get("id", [""])[0]))
        if path in {"/api/goals", "/api/case"}:
            try:
                case = read_case()
            except (OSError, ValueError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            if path == "/api/case":
                return self._json(case_response(case))
            return self._json(simcase.legacy_goals(case))
        if path == "/api/log":
            entries = []
            try:
                with open(CLOG) as f:
                    for line in f:
                        try:
                            entries.append(json.loads(line))
                        except ValueError:
                            pass
            except FileNotFoundError:
                pass
            return self._json({"entries": entries[-100:]})
        if path in {"/api/pause", "/api/resume", "/api/restart", "/api/stop"}:
            return self._json({"error": "use POST"}, 405, {"Allow": "POST"})
        if path in {"/", ""}:
            self.send_response(302)
            self.send_header("Location", "/bench/replay_live.html")
            self.end_headers()
            return
        if path == "/bench/live.jsonl":
            query = parse_qs(parsed.query, keep_blank_values=True)
            if "from" in query:
                return self._feed(query)
        files = {
            "/app": (APP, "text/html; charset=utf-8"),
            "/app/houses": (HOUSES_UI, "text/html; charset=utf-8"),
            "/app/heatmind-dashboard.js": (dashboard(), "text/javascript; charset=utf-8"),
            "/bench/replay_live.html": (UI, "text/html; charset=utf-8"),
            "/bench/live.jsonl": (LIVE, "application/x-ndjson"),
            "/bench/live.jsonl.plan": (LIVE + ".plan", "application/json"),
            "/bench/replay_year.json": (OUT, "application/json"),
        }
        if path in files:
            filename, content_type = files[path]
            return self._file(filename, content_type)
        return self._json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        if not self._post_ok():
            return self._json({"error": "cross-origin or invalid host request"}, 403)
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith(("/api/house/", "/api/houses/")) or path in {"/api/ha/connect", "/api/ha/disconnect"}:
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= 65_536:
                    return self._json({"ok": False, "error": "body too large"}, 413)
                raw = json.loads(self.rfile.read(length) if length else b"{}")
                if path == "/api/ha/connect":
                    result = HA.connect(raw)
                elif path == "/api/ha/disconnect":
                    result = HA.disconnect()
                elif not isinstance(raw, dict):
                    raise ValueError("JSON object required")
                elif path.startswith("/api/houses/"):
                    result = houses_post(path[12:], raw)
                else:
                    result = HOUSE.command(path[11:], raw)
            except (ValueError, UnicodeDecodeError) as exc:       # HouseError and HAError are ValueErrors
                return self._json({"ok": False, "error": str(exc)}, 400)
            return self._json({"ok": True, **result}, 202)
        if path == "/api/boptest/stop":
            log_ctl("boptest_stop")
            return self._boptest(lambda: BOPTEST.stop())
        if path in {"/api/boptest/run", "/api/boptest/sweep"}:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json({"ok": False, "error": "invalid Content-Length"}, 400)
            if length <= 0:
                return self._json({"ok": False, "error": "JSON body required"}, 400)
            if length > 65_536:
                return self._json({"ok": False, "error": "body too large"}, 413)
            try:
                raw = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)

            def start():
                sweep = path == "/api/boptest/sweep"
                result = BOPTEST.start_sweep(raw) if sweep else BOPTEST.start(raw)
                log_ctl("boptest_sweep_start" if sweep else "boptest_start",
                        job_id=result["job"]["job_id"])
                return result
            return self._boptest(start, 202)
        if path in {"/api/pause", "/api/resume"}:
            pause = path == "/api/pause"
            if os.name == "nt":
                return self._json({"ok": False, "error": "pause/resume is not supported on Windows"}, 501)
            if CTL.proc and CTL.proc.poll() is None:
                try:
                    os.killpg(CTL.proc.pid, signal.SIGSTOP if pause else signal.SIGCONT)
                    CTL.paused = pause
                    log_ctl("pause" if pause else "resume", k=status().get("k"))
                except ProcessLookupError:
                    pass
            return self._json({"ok": True, "paused": CTL.paused})
        if path == "/api/restart":
            try:
                settings = restart_settings(parse_qs(parsed.query, keep_blank_values=True))
            except ValueError as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            with CTL.lock:
                log_ctl("restart", **settings, prev_workers=CTL.workers, k=status().get("k"))
                CTL.days = settings["days"]
                CTL.step_s = settings["step_s"]
                CTL.seed = settings["seed"]
                CTL.outlook = settings["outlook"]
                CTL.thermal = settings["thermal"]
                start_replay(settings["workers"])
            return self._json({"ok": True, **settings, "seed_text": str(settings["seed"])})
        if path == "/api/stop":
            with CTL.lock:
                stop_replay()
            return self._json({"ok": True, "running": False})
        if path in {"/api/goals", "/api/case"}:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 1_000_000:
                return self._json({"ok": False, "error": "body too large"}, 413)
            try:
                raw = json.loads(self.rfile.read(length) if length else b"{}")
                with CTL.lock:
                    before = read_case()
                    case = simcase.normalize_case(raw, before)
                    write_case(case)
                    goals = simcase.legacy_goals(case)
                    log_ctl("case" if path == "/api/case" else "goals",
                            before=before, after=case)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            if path == "/api/case":
                return self._json(case_response(case))
            return self._json({"ok": True, "goals": goals})
        return self._json({"error": "unknown endpoint"}, 404)


def main(argv=None, ready=None):
    """Serve until interrupted; ``ready(server)`` is called once the port is open."""
    global BOPTEST, HOUSE, HA, BOOK
    parser = argparse.ArgumentParser(prog="moprecont-replay")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bind", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--days", type=float, default=365.0)
    parser.add_argument("--step-s", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--outlook", action="store_true", help="compute the 7-day outlook for slot/reserve device commands")
    parser.add_argument("--thermal", action="store_true", help="independent base/MPC thermal trajectories; requires one worker")
    parser.add_argument("--data", default=DEFAULT_DATA, help="writable runtime directory")
    parser.add_argument("--mcp-url", default=os.environ.get(
        "MOPRECONT_MCP_URL", "http://127.0.0.1:8766/mcp"), help="loopback MCP endpoint for the BOPTEST UI")
    parser.add_argument("--mcp-data", default=MCP_DEFAULT_DATA, help="MCP data directory containing mcp_token")
    parser.add_argument("--no-start", action="store_true", help="serve only, do not start the replay")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.days) or not math.isfinite(args.step_s)
            or args.days <= 0 or args.step_s <= 0 or args.workers < 1):
        parser.error("--days and --step-s must be finite and positive; --workers must be positive")
    if not 0 <= args.seed <= 2**63 - 1:
        parser.error("--seed must be between 0 and 2^63-1")
    if args.thermal and args.workers != 1:
        parser.error("--thermal requires --workers 1")
    if args.thermal and args.step_s % 900 != 0:
        parser.error("--thermal requires --step-s to be a multiple of 900")
    try:
        BOPTEST = BoptestJobs(args.mcp_url, args.mcp_data)
    except BoptestUIError as exc:
        parser.error(str(exc))
    configure(args.data)
    BOOK = HouseBook(RUNTIME)
    HOUSE = HouseRunner(RUNTIME, dict(os.environ, PYTHONPATH=_pythonpath()), BOOK)
    HA = HomeAssistant(RUNTIME)
    CTL.workers = args.workers
    CTL.days = args.days
    CTL.step_s = args.step_s
    CTL.seed = args.seed
    CTL.scenario = args.scenario
    CTL.outlook = args.outlook
    CTL.thermal = args.thermal
    server = ThreadingHTTPServer((args.bind, args.port), H)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, interrupt)
    try:
        if not args.no_start:
            start_replay(args.workers)
        print(f"[serve] http://127.0.0.1:{server.server_address[1]}/bench/replay_live.html", flush=True)
        print(f"[serve] app: http://127.0.0.1:{server.server_address[1]}/app", flush=True)
        print(f"[serve] runtime data: {RUNTIME}", flush=True)
        if ready:
            ready(server)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_replay()
        HOUSE.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
