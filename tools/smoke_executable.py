"""Smoke-test a frozen executable without Python imports or a public listener."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen


def fetch(url):
    with urlopen(url, timeout=1) as response:
        return response.status, response.read()


def stop_process(process):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=10, check=False)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/smoke_executable.py /path/to/moprecont-replay")
    executable = Path(sys.argv[1]).resolve()
    if not executable.is_file():
        raise SystemExit(f"Executable not found: {executable}")
    with tempfile.TemporaryDirectory(prefix="moprecont-executable-") as temporary:
        runtime = Path(temporary)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["MOPRECONT_REPLAY_GOALS"] = str(runtime / "goals.json")
        report = runtime / "report.json"
        live = runtime / "live.jsonl"
        result = subprocess.run([
            str(executable), "--internal-replay", "--days", "0.125", "--step-s", "3600",
            "--workers", "2", "--live", str(live), "--out", str(report),
        ], cwd=runtime, env=env, capture_output=True, text=True, timeout=240)
        if result.returncode:
            raise SystemExit(f"Parallel replay failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
        data = json.loads(report.read_text())
        assert data["ok"] is True, data
        assert data["cycles"] == 3, data
        assert data["workers"] == 2, data
        assert len(data["parts"]) == 2, data
        assert sum(1 for line in live.read_text().splitlines() if json.loads(line).get("k") in {0, 1, 2}) == 3

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log_path = runtime / "server.log"
        with log_path.open("w") as log:
            process = subprocess.Popen([
                str(executable), "--no-start", "--bind", "127.0.0.1", "--port", str(port),
                "--data", str(runtime / "ui"),
            ], cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                base = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + 30
                while True:
                    if process.poll() is not None:
                        raise AssertionError(f"UI server exited early:\n{log_path.read_text()}")
                    try:
                        status, body = fetch(base + "/bench/replay_live.html")
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise AssertionError(f"UI server did not start:\n{log_path.read_text()}")
                        time.sleep(0.1)
                assert status == 200
                assert b"moprecont" in body.lower()
                status, body = fetch(base + "/api/status")
                assert status == 200
                assert json.loads(body)["running"] is False
                status, body = fetch(base + "/api/case")
                assert status == 200
                case = json.loads(body)["case"]
                assert case["schema_version"] == 1
                assert case["case_id"] == "synthetic-replay"
            finally:
                stop_process(process)
    print(f"Executable smoke passed: {executable}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
