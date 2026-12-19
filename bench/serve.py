"""Local replay UI and control API.

    moprecont-replay --days 7 --workers 2
    python3 -m bench.serve --data /tmp/moprecont-replay --no-start

The server binds to loopback only. Runtime files live outside the installed package;
only the UI, replay feed, report and documented API routes are served.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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
    return {"ok": True, "case": case, "goals": simcase.legacy_goals(case),
            "profiles": simcase.profiles(), "scenarios": list_scenarios()}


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
    workers = 0
    days = 365.0
    step_s = 3600.0
    scenario = None
    outlook = False
    paused = False
    lock = threading.Lock()


CTL = Ctl()


def _pythonpath():
    entries = [ROOT, os.path.join(ROOT, "src")]
    if os.environ.get("PYTHONPATH"):
        entries.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(entries)


def start_replay(workers):
    stop_replay()
    for path in (LIVE, LIVE + ".plan"):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    cmd = replay_command(["--days", str(CTL.days),
                          "--step-s", str(CTL.step_s), "--workers", str(workers),
                          "--live", LIVE, "--out", OUT])
    if CTL.scenario:
        cmd += ["--scenario", CTL.scenario]
    if CTL.outlook:
        cmd += ["--outlook"]
    env = dict(os.environ, PYTHONPATH=_pythonpath(), MOPRECONT_REPLAY_GOALS=GOALS)
    with open(LOG, "w") as log:
        CTL.proc = subprocess.Popen(
            cmd, cwd=RUNTIME, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
        )
    CTL.workers = workers
    CTL.paused = False
    log_ctl("start", workers=workers, pid=CTL.proc.pid)
    print(f"[serve] replay started: workers={workers} pid={CTL.proc.pid}", flush=True)


def stop_replay():
    proc = CTL.proc
    if proc and proc.poll() is None:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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


def status():
    k = n = None
    done = False
    report = None
    try:
        with open(LIVE) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k, n, done = rec.get("k"), rec.get("n"), bool(rec.get("done"))
                    if done:
                        report = rec.get("report")
                except (ValueError, TypeError):
                    pass
    except FileNotFoundError:
        pass
    if not done:
        try:
            with open(OUT) as f:
                report = json.load(f)
        except (OSError, ValueError):
            report = None
    return {"running": CTL.proc is not None and CTL.proc.poll() is None,
            "paused": CTL.paused, "workers": CTL.workers, "outlook": CTL.outlook,
            "k": k, "n": n, "done": done, "report": report}


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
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

    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "invalid host"}, 403)
        path = urlparse(self.path).path
        if path == "/api/status":
            return self._json(status())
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
        files = {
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
            workers = int(parse_qs(parsed.query).get("workers", [CTL.workers or 24])[0])
            workers = max(1, min(workers, os.cpu_count() or 4))
            with CTL.lock:
                log_ctl("restart", workers=workers, prev_workers=CTL.workers, k=status().get("k"))
                start_replay(workers)
            return self._json({"ok": True, "workers": CTL.workers})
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


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moprecont-replay")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bind", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--days", type=float, default=365.0)
    parser.add_argument("--step-s", type=float, default=3600.0)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--outlook", action="store_true", help="compute the 7-day outlook for slot/reserve device commands")
    parser.add_argument("--data", default=DEFAULT_DATA, help="writable runtime directory")
    parser.add_argument("--no-start", action="store_true", help="serve only, do not start the replay")
    args = parser.parse_args(argv)
    if args.days <= 0 or args.step_s <= 0 or args.workers < 1:
        parser.error("--days, --step-s and --workers must be positive")
    configure(args.data)
    CTL.workers = args.workers
    CTL.days = args.days
    CTL.step_s = args.step_s
    CTL.scenario = args.scenario
    CTL.outlook = args.outlook
    server = ThreadingHTTPServer((args.bind, args.port), H)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, interrupt)
    try:
        if not args.no_start:
            start_replay(args.workers)
        print(f"[serve] http://127.0.0.1:{server.server_address[1]}/bench/replay_live.html", flush=True)
        print(f"[serve] runtime data: {RUNTIME}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_replay()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
