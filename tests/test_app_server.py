"""The app as a program: pages, the simulated house behind them, and a clean end."""
import json
import os
import socket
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
from test_ha_source import TOKEN, ha  # noqa: E402, F401 - a made-up Home Assistant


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


def test_the_real_house_changes_only_after_you_allow_it(app, ha):  # noqa: F811
    """From the switch in the app to a changed control, and never from another web page."""
    post = lambda path, body, origin=app.base: (lambda a: (a[0], json.loads(a[1])))(call(f"{app.base}/api/ha/{path}", body, origin=origin))  # noqa: E731
    change = {"domain": "number", "service": "set_value", "data": {"entity_id": "number.mpc_heating_anticipation_hours", "value": 24}}
    assert post("connect", {"url": ha.url, "token": TOKEN})[0] == 202
    try:
        assert json.loads(call(app.base + "/api/ha")[1])["control"] is False
        code, answer = post("call", change)
        assert code == 400 and "off" in answer["error"] and ha.sent == []
        for path, body in (("control", {"on": True}), ("call", change), ("command", {"event": "mpc_command", "data": {"cmd": "refit"}})):
            assert post(path, body, origin="https://example.com")[0] == 403
        assert post("control", {"on": "yes"})[0] == 400 and post("control", [])[0] == 400
        code, answer = post("control", {"on": True})
        assert code == 202 and answer["control"] is True and TOKEN not in json.dumps(answer)
        assert post("call", change)[0] == 202 and ha.states["number.mpc_heating_anticipation_hours"] == "24.0"
        assert post("command", {"event": "mpc_command", "data": {"cmd": "refit"}})[0] == 202
        assert [path for path, _ in ha.sent] == ["/api/services/number/set_value", "/api/events/mpc_command"]
        assert post("call", {"domain": "light", "service": "turn_on", "data": {"entity_id": "light.kitchen"}})[0] == 400
        assert post("control", {"on": False})[1]["control"] is False and post("call", change)[0] == 400 and len(ha.sent) == 2
    finally:
        assert post("disconnect", {})[1]["connected"] is False


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def mcp(url, key, method="tools/list", params=None):
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "Authorization": "Bearer " + key, "MCP-Protocol-Version": "2025-06-18"}
    try:
        with urlopen(Request(url, json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode(), headers), timeout=20) as r:
            return json.load(r)["result"]
    except HTTPError as exc:
        with exc:
            return exc.code


def test_the_settings_let_an_assistant_in(app):
    """On and off, another port, a new key, and a question to the house in the app: all while the app runs."""
    settings = lambda action, body, origin=app.base: (lambda a: (a[0], json.loads(a[1])))(call(f"{app.base}/api/settings/{action}", body, origin=origin))
    code, body, _ = call(app.base + "/api/settings")
    was = json.loads(body)
    assert code == 200 and was["ai"]["on"] is False and was["ai"]["has_key"] is False and was["ai"]["managed"] and was["ai"]["running"]
    assert was["ai"]["command"][-1] == "--mcp" and was["program"]["slots"] is None and was["program"]["data"] == str(app.data)
    assert "key" not in was["ai"]
    for action in ("ai", "key", "program"):
        assert settings(action, {}, origin="https://example.com")[0] == 403      # another web page cannot switch it on or read the key
    port = free_port()
    code, now = settings("ai", {"on": True, "port": port})
    assert code == 202 and now["ai"]["url"] == f"http://127.0.0.1:{port}/mcp" and now["ai"]["problem"] is None
    url, key = now["ai"]["url"], settings("key", {})[1]["key"]
    assert len(key) >= 32 and mcp(url, "x" * 43) == 401
    assert "what_if_run" in {t["name"] for t in mcp(url, key)["tools"]}
    seen = json.loads(mcp(url, key, "tools/call", {"name": "house_get", "arguments": {}})["content"][0]["text"])
    assert len(seen["app"]["rooms"]) >= 5 and seen["app"]["rooms"][0]["name"] == "Room 1"
    assert call(app.base + "/api/boptest/options")[0] == 200                      # the app goes along to the new address
    mcp(url, key, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "an-editor", "version": "1"}})
    last = json.loads(call(app.base + "/api/settings")[1])["ai"]["last"]
    assert last["who"] == "an-editor" and last["at"]
    fresh = settings("key", {"new": True})[1]["key"]
    assert fresh != key and mcp(url, key) == 401 and mcp(url, fresh)["tools"]
    with socket.socket() as taken:                                                # another program has the port: say so and go on
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        code, now = settings("ai", {"port": taken.getsockname()[1]})
        assert code == 202 and now["ai"]["problem"] == "port" and now["ai"]["running"]
    code, now = settings("ai", {"on": False})
    assert code == 202 and mcp(now["ai"]["url"], fresh) == 401
    for action, wrong in (("ai", {"port": 1}), ("ai", {"reach": "everyone"}), ("ai", {"key": "mine"}), ("key", {"old": True}), ("program", {"slots": 0}), ("program", {}), ("else", {})):
        assert settings(action, wrong)[0] == 400


def test_the_number_of_houses_at_the_same_time(app):
    done = json.loads(call(app.base + "/api/settings/program", {"slots": 1}, origin=app.base)[1])["program"]
    assert done["slots"] == done["slots_now"] == 1 and json.loads(call(app.base + "/api/whatif")[1])["slots"] == 1
    done = json.loads(call(app.base + "/api/settings/program", {"slots": None}, origin=app.base)[1])["program"]
    assert done["slots"] is None and done["slots_now"] >= 1


def test_the_command_for_another_program(monkeypatch):
    from bench import app_settings
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/HeatMind Lab/moprecont-app")
    assert app_settings.command("/home/me/.heatmind-lab") == ["/opt/HeatMind Lab/moprecont-app", "--data", "/home/me/.heatmind-lab", "--mcp"]
    monkeypatch.setenv("APPIMAGE", "/home/me/Lab.AppImage")                       # unpacked in a folder that is gone when it closes
    assert app_settings.command("/home/me/.heatmind-lab") is None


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
