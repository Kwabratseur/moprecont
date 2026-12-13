"""Dev server for the replay live dashboard: static files + process control API.

    python3 bench/serve.py --port 8765 --workers 24
    # open http://127.0.0.1:8765/bench/replay_live.html

API (used by the dashboard controls):
  GET  /api/status               {running, paused, workers, k, n, done, report?}
  GET  /api/pause                SIGSTOP the replay process group (sim freezes)
  GET  /api/resume               SIGCONT
  GET  /api/restart?workers=N    stop + start the replay with N parallel workers
  GET  /api/goals                current house goals (bench/goals.json)
  POST /api/goals  (json body)   write bench/goals.json — the replay picks it up next cycle
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench")
GOALS = os.path.join(BENCH, "goals.json")
LIVE = os.path.join(BENCH, "live.jsonl")
OUT = os.path.join(BENCH, "replay_year.json")
LOG = os.path.join(BENCH, "replay_year.log")
CLOG = os.path.join(BENCH, "control.log")


def log_ctl(action, **details):
    """Append a process-control event (start/stop/pause/resume/restart/goals) to bench/control.log."""
    rec = {"ts": round(time.time(), 1), "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "action": action, **details}
    try:
        with open(CLOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass
    print(f"[serve] ctl {action} {details}", flush=True)


class Ctl:
    proc = None
    workers = 0
    paused = False
    lock = threading.Lock()


CTL = Ctl()


def start_replay(workers):
    stop_replay()
    for f in (LIVE, LIVE + ".plan"):
        try:
            os.remove(f)
        except FileNotFoundError:
            pass
    cmd = [sys.executable, "-m", "bench.replay", "--days", "365", "--step-s", "3600",
           "--workers", str(workers), "--live", LIVE, "--out", OUT]
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    log = open(LOG, "w")
    CTL.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    CTL.workers = workers
    CTL.paused = False
    log_ctl("start", workers=workers, pid=CTL.proc.pid)
    print(f"[serve] replay started: workers={workers} pid={CTL.proc.pid}", flush=True)


def stop_replay():
    p = CTL.proc
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=10)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        log_ctl("stop", pid=p.pid)
    CTL.proc = None
    CTL.paused = False


def status():
    k = n = None
    done = False
    report = None
    try:
        with open(LIVE) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                    k, n, done = r.get("k"), r.get("n"), bool(r.get("done"))
                    if done:
                        report = r.get("report")
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    if not done:
        try:
            with open(OUT) as f:
                report = json.load(f)
        except Exception:
            report = None
    return {"running": CTL.proc is not None and CTL.proc.poll() is None,
            "paused": CTL.paused, "workers": CTL.workers, "k": k, "n": n,
            "done": done, "report": report}


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/status":
            return self._json(status())
        if p == "/api/pause":
            if CTL.proc and CTL.proc.poll() is None:
                try:
                    os.killpg(CTL.proc.pid, signal.SIGSTOP)
                    CTL.paused = True
                    log_ctl("pause", k=status().get("k"))
                except ProcessLookupError:
                    pass
            return self._json({"ok": True, "paused": CTL.paused})
        if p == "/api/resume":
            if CTL.proc and CTL.proc.poll() is None:
                try:
                    os.killpg(CTL.proc.pid, signal.SIGCONT)
                    CTL.paused = False
                    log_ctl("resume", k=status().get("k"))
                except ProcessLookupError:
                    pass
            return self._json({"ok": True, "paused": CTL.paused})
        if p == "/api/restart":
            w = int(parse_qs(urlparse(self.path).query).get("workers", [CTL.workers or 24])[0])
            w = max(1, min(w, os.cpu_count() or 4))
            with CTL.lock:
                log_ctl("restart", workers=w, prev_workers=CTL.workers, k=status().get("k"))
                start_replay(w)
            return self._json({"ok": True, "workers": CTL.workers})
        if p == "/api/goals":
            try:
                with open(GOALS) as f:
                    g = json.load(f)
            except Exception:
                g = {}
            return self._json(g)
        if p == "/api/log":
            entries = []
            try:
                with open(CLOG) as f:
                    for ln in f:
                        ln = ln.strip()
                        if ln:
                            try:
                                entries.append(json.loads(ln))
                            except Exception:
                                pass
            except FileNotFoundError:
                pass
            return self._json({"entries": entries[-100:]})
        if p in ("/", ""):
            self.send_response(302)
            self.send_header("Location", "/bench/replay_live.html")
            self.end_headers()
            return
        return super().do_GET()

    def do_POST(self):
        p = urlparse(self.path).path
        if p == "/api/goals":
            ln = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(ln) if ln else b"{}"
            g = json.loads(body or b"{}")
            try:
                with open(GOALS) as f:
                    before = json.load(f)
            except Exception:
                before = {}
            with open(GOALS, "w") as f:
                json.dump(g, f, indent=1)
            log_ctl("goals", before=before, after=g)
            return self._json({"ok": True, "goals": g})
        return self._json({"error": "unknown endpoint"}, 404)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--no-start", action="store_true", help="serve only, do not start the replay")
    args = ap.parse_args()
    if not args.no_start:
        start_replay(args.workers)
    srv = ThreadingHTTPServer((args.bind, args.port), H)
    print(f"[serve] http://{args.bind}:{args.port}/bench/replay_live.html", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop_replay()
