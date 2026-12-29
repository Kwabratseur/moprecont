"""HeatMind Lab: one program that runs the simulated house, the HeatMind pages and the research tools.

    moprecont-app                     start everything and open the app in the browser
    moprecont-app --no-browser        start everything and print the address (used by the desktop window)
    moprecont-app --mcp               the MCP server on standard input and output, for the Claude app or an editor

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

from bench import extensions, mcp_stdio
from bench.mcp_access import Access, app_file
from bench.mcp_common import server_file
from bench.runtime import INTERNAL_EXTENSION, MODULES, find_certificates, mcp_command, new_group

DEFAULT_DATA = os.environ.get("HEATMIND_LAB_DIR") or str(Path.home() / ".heatmind-lab")


def worker(argv):
    """The exit code of an internal worker, or None when this is not one."""
    for flag, module in MODULES.items():
        if flag in argv:
            sys.argv = [sys.argv[0], *[arg for arg in argv if arg != flag]]
            return importlib.import_module(module).main() or 0
    if len(argv) > 1 and argv[0] == INTERNAL_EXTENSION:
        if argv[1].split(".")[0] not in {package for _, _, package in extensions.packages()}:
            raise SystemExit(f"{argv[1]} is not part of an extension")
        sys.argv = [argv[1], *argv[2:]]
        return importlib.import_module(argv[1]).main() or 0
    return None


def start_boptest(data, env, port=0, bind="127.0.0.1", log="boptest.log"):
    """The BOPTEST and MCP server, on a free port unless one is given: (process, address), or (None, None) when it cannot start."""
    log = open(data / log, "w", encoding="utf-8")
    proc = subprocess.Popen(mcp_command(["--port", str(port), "--bind", bind, "--data", str(data / "boptest")]), env=env, text=True,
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


class McpServer:
    """The MCP server of the app. The app always has one, for BOPTEST. With "AI assistants" on, it is on the port of the
    settings, so that a program can find it again; otherwise on a free one that only the app knows."""

    def __init__(self, data, env):
        self.data, self.env, self.folder = data, env, str(data / "boptest")
        self.access, self.proc, self.url, self.problem, self.used = Access(self.folder), None, None, None, None

    def start(self):
        choice = self.access.now()
        self.used = (choice["port"], "0.0.0.0" if choice["reach"] == "network" else "127.0.0.1") if choice["on"] else (0, "127.0.0.1")
        self.proc, self.url = start_boptest(self.data, self.env, *self.used)
        self.problem = None
        if self.url is None and self.used[0]:
            self.problem = "port"                             # taken by another program: the app itself goes on without it
            self.proc, self.url = start_boptest(self.data, self.env)
        if self.url:
            server_file(self.folder).write_text(json.dumps({"url": self.url}), encoding="utf-8")
        return self.url

    def stale(self):
        """Whether the settings ask for another port or reach than the server has."""
        choice = self.access.now()
        return ((choice["port"], "0.0.0.0" if choice["reach"] == "network" else "127.0.0.1") if choice["on"] else (0, "127.0.0.1")) != self.used or self.problem is not None

    def restart(self):
        self.stop()
        return self.start()

    def stop(self):
        server_file(self.folder).unlink(missing_ok=True)
        stop(self.proc)
        self.proc = self.url = None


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
    parser.add_argument("--mcp", action="store_true", help="be an MCP server on standard input and output, for the Claude app or an editor")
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
    if args.mcp:
        def own():
            proc, address = start_boptest(data, env, log="boptest-mcp.log")
            return address, lambda: stop(proc)
        return mcp_stdio.main(str(data / "boptest"), own)
    mcp = serve.MCP = McpServer(data, env)
    address = mcp.start()
    here = app_file(data / "boptest")

    def ready(server):
        url = f"http://127.0.0.1:{server.server_address[1]}/app"
        here.write_text(json.dumps({"url": url[:-4]}), encoding="utf-8")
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
        here.unlink(missing_ok=True)
        mcp.stop()


if __name__ == "__main__":
    sys.exit(main())
