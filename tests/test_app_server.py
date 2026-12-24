"""The app as a program: pages, the simulated house behind them, and a clean end."""
import json
import os
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import desktop_app, runtime  # noqa: E402
from bench.house_ui import HouseError, HouseRunner  # noqa: E402


def call(url, payload=None, origin=None):
    headers = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
    data = None if payload is None else json.dumps(payload).encode()
    try:
        with urlopen(Request(url, data=data, headers=headers), timeout=10) as r:
            return r.status, r.read(), r.headers
    except HTTPError as exc:
        with exc:
            return exc.code, exc.read(), exc.headers


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    data = tmp_path_factory.mktemp("lab")
    pages = data / "pages.js"
    pages.write_text("window.__HEATMAMD_PAGES = {};")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.path.join(ROOT, "src")]), MOPRECONT_DASHBOARD=str(pages))
    proc = subprocess.Popen([sys.executable, "-m", "bench.desktop_app", "--no-browser", "--with-parent", "--data", str(data / "d")],
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    info = next(json.loads(line[6:]) for line in proc.stdout if line.startswith("[app] "))
    proc.base, proc.info, proc.data = info["url"][:-4], info, data / "d"
    yield proc
    if proc.poll() is None:
        proc.stdin.close()
        proc.wait(timeout=20)


def test_pages_and_research_tools_are_there(app):
    code, body, headers = call(app.base + "/app")
    assert code == 200 and b"HeatMind Lab" in body
    assert "default-src 'self'" in headers["Content-Security-Policy"]         # nothing from outside this computer
    assert call(app.base + "/app/heatmind-dashboard.js")[1].startswith(b"window.__HEATMAMD_PAGES")
    assert call(app.base + "/bench/replay_live.html")[0] == 200
    code, body, _ = call(app.base + "/api/boptest/options")
    assert app.info["boptest"] and code == 200
    assert "bestest_hydronic" in json.loads(body)["schema"]["properties"]["testcase"]["enum"]
    assert json.loads(call(app.base + "/api/ha")[1])["connected"] is False
    assert call(app.base + "/ha/house/mpc.json")[0] == 502


def test_only_the_app_itself_may_change_something(app):
    for path in ("/api/house/start", "/api/house/call", "/api/ha/connect"):
        assert call(app.base + path, {}, origin="https://example.com")[0] == 403


def test_a_house_from_start_to_finish(app):
    assert json.loads(call(app.base + "/api/house")[1])["state"] == "stopped"
    assert call(app.base + "/local/house/mpc.json")[0] == 404
    assert call(app.base + "/api/house/start", {"lang": "xx"})[0] == 400
    assert call(app.base + "/api/house/start", {"lang": "nl", "speed": 3600}, origin=app.base)[0] == 202
    for _ in range(200):
        s = json.loads(call(app.base + "/api/house")[1])
        if s["state"] == "running" and s["twin"]["with"]["kwh"]:
            break
        time.sleep(.2)
    assert s["state"] == "running" and s["pages"] is True
    assert json.loads(call(app.base + "/local/house/mpc.json")[1])["zones"][0]["name"] == "Woonkamer"
    assert call(app.base + "/local/house/status.json")[0] == 404 and call(app.base + "/local/house/../house/house.log")[0] == 404
    assert call(app.base + "/api/house/speed", {"x": 0})[0] == 202
    code, body, _ = call(app.base + "/api/house/call", {"domain": "select", "service": "select_option",
                                                        "data": {"entity_id": "select.mpc_heating_profiel", "option": "Turbo"}})
    assert code == 202
    for _ in range(100):
        s = json.loads(call(app.base + "/api/house")[1])
        if s["error"]:
            break
        time.sleep(.1)
    assert "Turbo" in s["error"] and s["state"] == "paused"
    assert call(app.base + "/api/house/speed", {"x": -1})[0] == 400


@pytest.mark.skipif(os.name == "nt", reason="counts the processes of a group with ps")
def test_the_end_of_the_window_is_the_end_of_everything(app):
    kids = [int(p) for p in subprocess.run(["ps", "-o", "pid=", "--ppid", str(app.pid)], capture_output=True, text=True).stdout.split()]
    assert len(kids) >= 2                                                     # the house and the BOPTEST server
    app.stdin.close()
    assert app.wait(timeout=20) == 0
    time.sleep(.3)
    assert not [p for p in kids if alive(p)]


def test_every_worker_has_a_way_in(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["moprecont-app"])
    for flag, module in runtime.MODULES.items():
        seen = []
        monkeypatch.setattr(desktop_app.importlib, "import_module",
                            lambda name: type("M", (), {"main": staticmethod(lambda: seen.append((name, sys.argv[1:])))}))
        assert desktop_app.worker([flag, "--port", "1"]) == 0
        assert seen == [(module, ["--port", "1"])]
    assert desktop_app.worker(["--no-browser"]) is None


def test_runner_refuses_what_it_does_not_know(tmp_path):
    runner = HouseRunner(str(tmp_path))
    for action, raw in (("dance", {}), ("speed", {"x": 1}), ("start", {"speed": True}), ("start", {"seed": 1.5}),
                        ("start", {"scenario": "no_such"}), ("call", {"domain": "switch"}), ("start", [])):
        with pytest.raises(HouseError):
            runner.command(action, raw)
    assert runner.status()["state"] == "stopped" and runner.command("stop", {})["state"] == "stopped"
