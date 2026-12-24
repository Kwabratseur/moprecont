"""HeatMind Lab: one program that runs the simulated house, the HeatMind pages and the research tools.

    moprecont-app                     start everything and open the app in the browser
    moprecont-app --no-browser        start everything and print the address (used by the desktop window)

The program serves its pages on this computer only. It starts the BOPTEST server next to it on a free
port and stops everything it started when it ends. It is also its own worker: the simulated house, a
replay and a BOPTEST run are the same executable with an internal flag, so a frozen build needs no Python.
"""
import argparse
import importlib
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from bench.runtime import MODULES, find_certificates, mcp_command, new_group

DEFAULT_DATA = os.environ.get("HEATMIND_LAB_DIR") or str(Path.home() / ".heatmind-lab")


def worker(argv):
    """The exit code of an internal worker, or None when this is not one."""
    for flag, module in MODULES.items():
        if flag in argv:
            sys.argv = [sys.argv[0], *[arg for arg in argv if arg != flag]]
            return importlib.import_module(module).main() or 0
    return None


def start_boptest(data, env):
    """The BOPTEST server on a free port: (process, address), or (None, None) when it cannot start."""
    log = open(data / "boptest.log", "w", encoding="utf-8")
    proc = subprocess.Popen(mcp_command(["--port", "0", "--data", str(data / "boptest")]), env=env, text=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, **new_group())
    address = None
    for line in proc.stdout:
        log.write(line)
        if line.startswith("[mcp] http://"):
            address = line.split()[1]
        if line.startswith("[mcp] token file"):
            break
    threading.Thread(target=lambda: [log.write(line) for line in proc.stdout], daemon=True).start()
    return (proc, address) if address else (None, None)


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)
    else:
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def main(argv=None):
    multiprocessing.freeze_support()                 # a replay worker starts this same executable
    find_certificates()
    argv = sys.argv[1:] if argv is None else argv
    code = worker(argv)
    if code is not None:
        return code
    parser = argparse.ArgumentParser(prog="moprecont-app", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=0, help="port on this computer, 0 = any free one")
    parser.add_argument("--data", default=DEFAULT_DATA, help="folder for runs, logs and the Home Assistant address")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--get-pages", action="store_true", help="fetch the HeatMind pages once (pip installs; packages have them)")
    parser.add_argument("--with-parent", action="store_true", help="stop when standard input closes")
    args = parser.parse_args(argv)
    from bench import get_dashboard, serve

    data = Path(args.data).expanduser().resolve()
    data.mkdir(parents=True, exist_ok=True)
    if args.get_pages:
        return get_dashboard.main(["--target", str(data / get_dashboard.NAME)])
    env = dict(os.environ, PYTHONPATH=serve._pythonpath())
    libraries = Path(getattr(sys, "_MEIPASS", data)) / "boptest-lib"         # only in the Linux packages
    if libraries.is_dir():
        env.setdefault("MOPRECONT_BOPTEST_LIBDIR", str(libraries))
    boptest, address = start_boptest(data, env)

    def ready(server):
        url = f"http://127.0.0.1:{server.server_address[1]}/app"
        print("[app] " + json.dumps({"url": url, "boptest": bool(address)}), flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        if args.with_parent:
            def wait():
                sys.stdin.read()
                threading.Thread(target=server.shutdown, daemon=True).start()
            threading.Thread(target=wait, daemon=True).start()

    try:
        return serve.main(["--port", str(args.port), "--data", str(data), "--no-start", "--workers",
                           str(max(1, (os.cpu_count() or 2) - 1)), "--mcp-data", str(data / "boptest"),
                           *(["--mcp-url", address] if address else [])], ready)
    finally:
        stop(boptest)


if __name__ == "__main__":
    sys.exit(main())
