"""A real house: the token stays here, only a working address is kept, and nothing is changed there until that is allowed."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench.ha_source import HAError, HomeAssistant, clean_url  # noqa: E402

TOKEN = "a-long-lived-token"


class FakeHA(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.seen.append((self.command, self.path, self.headers.get("Authorization")))
        if self.path in self.server.redirect:
            self.send_response(302)
            self.send_header("Location", self.server.redirect[self.path])
            self.end_headers()
            return
        ok = self.headers.get("Authorization") == "Bearer " + TOKEN
        if self.command == "POST" or self.path.startswith("/api/states/"):
            return self.control(ok)
        body = {"/local/house/mpc.json": {"zones": [{"id": "z1"}]}, "/local/house/live.json": {"t": 1},
                "/api/": {"message": "API running."} if ok else None,
                "/api/states": [{"entity_id": "switch.mpc_heating_active", "state": "on"}, "odd"] if ok else None}.get(self.path, 404)
        self.send_response(404 if body == 404 else 401 if body is None else 200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def control(self, ok):
        """The controls: a change is carried out like Home Assistant does, unless ``deaf`` keeps the old value."""
        states, code, body = self.server.states, 200, []
        if self.command == "POST":
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.sent.append((self.path, data))
            value = {"turn_on": "on", "turn_off": "off"}.get(self.path.split("/")[-1]) or data.get("option") or data.get("time") or data.get("value")
            for entity in data.get("entity_id") or []:
                if entity in states and not self.server.deaf:
                    states[entity] = str(float(value)) if entity.startswith("number.") else f"{value}:00" if entity.startswith("time.") else value
            code = self.server.answer
        else:
            entity = self.path.rsplit("/", 1)[1]
            code, body = (200, {"entity_id": entity, "state": states[entity]}) if entity in states else (404, {})
        if self.path.endswith("?return_response"):
            body = {"changed_states": [], "service_response": {"entry": {"new_rooms": [{"name": "Attic"}]}}}
        self.send_response(code if ok else 401)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    do_POST = do_PUT = do_DELETE = do_GET


@pytest.fixture
def ha():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHA)
    server.seen, server.redirect, server.sent, server.deaf, server.answer = [], {}, [], False, 200
    server.states = {"switch.mpc_heating_active": "on", "select.mpc_heating_profiel": "Balans", "number.mpc_heating_anticipation_hours": "120.0",
                     "time.mpc_heating_nacht_start": "23:00:00", "number.mpc_heating_voorkeur_kitchen": "0.0"}
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_connect_read_and_forget(ha, tmp_path):
    source = HomeAssistant(str(tmp_path))
    assert source.status() == {"connected": False, "url": None, "token": False, "control": False}
    status = source.connect({"url": ha.url + "/", "token": f" {TOKEN} "})
    assert status == {"connected": True, "url": ha.url, "token": True, "control": False}
    assert TOKEN not in json.dumps(status)
    assert source.file("mpc.json")["zones"] and source.file("live.json") == {"t": 1}
    assert source.file("states.json") == {"switch.mpc_heating_active": {"entity_id": "switch.mpc_heating_active", "state": "on"}}
    assert {method for method, _, _ in ha.seen} == {"GET"}                       # it can only read
    assert all(auth is None for _, path, auth in ha.seen if path.startswith("/local/"))
    if os.name != "nt":
        assert (tmp_path / "homeassistant.json").stat().st_mode & 0o777 == 0o600
    assert HomeAssistant(str(tmp_path)).status()["connected"]                    # remembered after a restart
    assert source.disconnect()["connected"] is False
    assert not (tmp_path / "homeassistant.json").exists()
    with pytest.raises(HAError):
        source.file("mpc.json")


def test_without_a_token_the_plan_still_shows(ha, tmp_path):
    source = HomeAssistant(str(tmp_path))
    assert source.connect({"url": ha.url})["token"] is False
    assert source.file("states.json") == {} and source.file("mpc.json")


def test_the_stored_token_never_goes_to_another_address(ha, tmp_path):
    """On the settings page an empty token means: keep the one there is."""
    source = HomeAssistant(str(tmp_path))
    source.connect({"url": ha.url, "token": TOKEN})
    assert source.connect({"url": ha.url, "keep": True})["token"] is True
    ha.seen.clear()
    with pytest.raises(HAError, match="another address"):
        source.connect({"url": ha.url.replace("127.0.0.1", "localhost"), "keep": True})
    assert not ha.seen and source.status()["url"] == ha.url
    assert source.connect({"url": ha.url})["token"] is False                     # without keep an empty one is none


def test_check_tells_whether_it_works_now(ha, tmp_path):
    source = HomeAssistant(str(tmp_path))
    with pytest.raises(HAError, match="not connected"):
        source.check()
    source.connect({"url": ha.url, "token": TOKEN})
    assert source.check() == {"connected": True, "url": ha.url, "token": True, "control": False, "generated": None, "zones": 1}
    source.cfg["token"] = "withdrawn"
    with pytest.raises(HAError):
        source.check()


def test_only_a_working_connection_is_kept(ha, tmp_path):
    source = HomeAssistant(str(tmp_path), timeout=2)
    for raw in ({"url": ha.url, "token": "wrong"}, {"url": "http://127.0.0.1:9"}, {"url": "ftp://x"}, {"url": ""}, {},
                {"url": ha.url, "token": "two words"}, {"url": ha.url, "token": "line\r\nX-Other: 1"}, ["url"]):
        with pytest.raises(HAError):
            source.connect(raw)
    assert source.status()["connected"] is False and not os.listdir(tmp_path)


def test_a_redirect_never_gets_the_token(ha, tmp_path):
    ha.redirect["/api/"] = ha.url + "/elsewhere"
    with pytest.raises(HAError):
        HomeAssistant(str(tmp_path)).connect({"url": ha.url, "token": TOKEN})
    assert not any(path == "/elsewhere" for _, path, _ in ha.seen)


@pytest.mark.parametrize("raw,clean", [
    ("homeassistant.local:8123", "http://homeassistant.local:8123"), ("https://ha.example/", "https://ha.example"),
    ("http://ha.local:8123/lovelace/0", "http://ha.local:8123"), ("http://[fe80::1]:8123", "http://[fe80::1]:8123")])
def test_addresses(raw, clean):
    assert clean_url(raw) == clean


@pytest.mark.parametrize("raw", ["http://user:pass@ha.local", "file:///etc/passwd", "http://ha.local:99999", "http://", None, "x" * 400])
def test_no_address(raw):
    with pytest.raises(HAError):
        clean_url(raw)


@pytest.fixture
def allowed(ha, tmp_path):
    source = HomeAssistant(str(tmp_path))
    source.connect({"url": ha.url, "token": TOKEN})
    assert source.allow(True)["control"] is True
    return source


def test_the_controls_are_off_until_you_switch_them_on(ha, tmp_path):
    source = HomeAssistant(str(tmp_path))
    change = ("switch", "turn_off", {"entity_id": "switch.mpc_heating_active"})
    with pytest.raises(HAError, match="not connected"):
        source.call(*change)
    source.connect({"url": ha.url})
    with pytest.raises(HAError, match="access token"):                             # without a token there is nothing to allow
        source.allow(True)
    source.connect({"url": ha.url, "token": TOKEN})
    for attempt in (lambda: source.call(*change), lambda: source.call("mpc_heating", "refresh", {}), lambda: source.command("mpc_command", {"cmd": "refit"})):
        with pytest.raises(HAError, match="off: switch them on"):
            attempt()
    assert ha.sent == [] and ha.states["switch.mpc_heating_active"] == "on"
    with pytest.raises(HAError):
        source.allow("yes")
    assert source.allow(True) == {"connected": True, "url": ha.url, "token": True, "control": True}
    assert HomeAssistant(str(tmp_path)).status()["control"] is True                # it stays on, also after a restart
    assert source.connect({"url": ha.url, "keep": True})["control"] is True        # the same house, saved again
    assert source.connect({"url": ha.url, "token": TOKEN})["control"] is False     # a new token: asked again
    source.allow(True)
    assert source.allow(False)["control"] is False
    with pytest.raises(HAError, match="off"):
        source.call(*change)
    assert ha.sent == []
    del ha.states["switch.mpc_heating_active"]
    with pytest.raises(HAError):                                                   # no HeatMind there
        source.allow(True)


def test_a_change_is_sent_and_read_back(allowed, ha, tmp_path):
    assert allowed.call("number", "set_value", {"entity_id": "number.mpc_heating_anticipation_hours", "value": 24})["states"][
        "number.mpc_heating_anticipation_hours"]["state"] == "24.0"
    allowed.call("select", "select_option", {"entity_id": "select.mpc_heating_profiel", "option": "Zuinig"})
    allowed.call("time", "set_value", {"entity_id": "time.mpc_heating_nacht_start", "time": "22:30"})
    allowed.call("switch", "turn_off", {"entity_id": ["switch.mpc_heating_active"]})
    allowed.call("mpc_heating", "presence_control", {"away": True, "away_hours": 8})
    allowed.command("mpc_command", {"cmd": "learn_on", "days": 3})
    assert ha.sent == [
        ("/api/services/number/set_value", {"entity_id": ["number.mpc_heating_anticipation_hours"], "value": 24}),
        ("/api/services/select/select_option", {"entity_id": ["select.mpc_heating_profiel"], "option": "Zuinig"}),
        ("/api/services/time/set_value", {"entity_id": ["time.mpc_heating_nacht_start"], "time": "22:30"}),
        ("/api/services/switch/turn_off", {"entity_id": ["switch.mpc_heating_active"]}),
        ("/api/services/mpc_heating/presence_control", {"away": True, "away_hours": 8}),
        ("/api/events/mpc_command", {"cmd": "learn_on", "days": 3})]
    last = allowed.last()
    assert [line["what"] for line in last[:3]] == ["mpc_command: learn_on", "mpc_heating.presence_control", "switch.mpc_heating_active"]
    assert {k: last[-1][k] for k in ("what", "from", "to", "now", "ok")} == {
        "what": "number.mpc_heating_anticipation_hours", "from": "120.0", "to": 24, "now": "24.0", "ok": True}
    assert os.stat(tmp_path / "home_assistant_changes.jsonl").st_mode & 0o077 == 0
    assert TOKEN not in (tmp_path / "home_assistant_changes.jsonl").read_text()
    allowed.disconnect()
    assert os.listdir(tmp_path) == []                                              # forgetting the house forgets this too


def test_the_scan_gives_what_it_found(allowed, ha):
    assert allowed.call("mpc_heating", "discover_house", {}) == {"states": {}, "response": {"entry": {"new_rooms": [{"name": "Attic"}]}}}
    assert ha.sent == [("/api/services/mpc_heating/discover_house?return_response", {})] and allowed.last(1)[0]["what"] == "mpc_heating.discover_house"
    assert "Attic" not in json.dumps(allowed.last()) and allowed.call("mpc_heating", "refresh", {}) == {"states": {}}


def test_a_house_that_does_not_follow_is_not_called_done(allowed, ha):
    ha.deaf = True
    with pytest.raises(HAError, match="still Balans"):
        allowed.call("select", "select_option", {"entity_id": "select.mpc_heating_profiel", "option": "Zuinig"})
    assert allowed.last(1)[0]["ok"] is False
    ha.answer = 400
    with pytest.raises(HAError, match="refused"):
        allowed.call("mpc_heating", "refresh", {})
    ha.answer = 401
    with pytest.raises(HAError, match="administrator"):
        allowed.command("mpc_command", {"cmd": "refit"})
    assert "error" in allowed.last(1)[0]


@pytest.mark.parametrize("call", [
    ("light", "turn_on", {"entity_id": "light.kitchen"}), ("switch", "turn_on", {"entity_id": "switch.garden_pump"}),
    ("switch", "turn_on", {"entity_id": ["switch.mpc_heating_active", "switch.garden_pump"]}),
    ("homeassistant", "turn_off", {"entity_id": "switch.mpc_heating_active"}), ("homeassistant", "restart", {}),
    ("input_boolean", "toggle", {"entity_id": "input_boolean.somebody_home"}),
    ("climate", "set_temperature", {"entity_id": "climate.kitchen", "temperature": 30}), ("switch", "turn_on", {"entity_id": "all"}),
    ("switch", "turn_on", {}), ("switch", "turn_on", {"entity_id": "switch.mpc_heating_active", "area_id": "kitchen"}),
    ("number", "set_value", {"entity_id": "switch.mpc_heating_active", "value": 1}), ("number", "set_value", {"entity_id": "number.mpc_heating_band"}),
    ("number", "set_value", {"entity_id": "number.mpc_heating_band", "value": [1]}), ("select", "select_next", {"entity_id": "select.mpc_heating_profiel"}),
    ("switch", "../../events/x", {"entity_id": "switch.mpc_heating_active"}), ("switch", "turn_on", {"entity_id": "switch.mpc_heating_active/../../x"}),
    ("mpc_heating", "import_state", {"path": "secrets.yaml"}), ("mpc_heating", "import_appdaemon_config", {}), ("mpc_heating", "refresh", {"entry_id": "x"}),
    (["switch"], "turn_on", {"entity_id": "switch.mpc_heating_active"}), ("switch", "turn_on", ["switch.mpc_heating_active"])])
def test_nothing_but_heatminds_own_controls(allowed, ha, call):
    with pytest.raises(HAError):
        allowed.call(*call)
    assert ha.sent == []


@pytest.mark.parametrize("event", [("call_service", {"cmd": "refit"}), ("mpc_command", {"cmd": "discover"}), ("mpc_command", {}), ("mpc_corr", {"cmd": "refit"}),
                                   ("mpc_command", {"cmd": "learn_on", "days": 3, "path": "x"}), ("mpc_corr", {"cmd": "accept", "appliance": {"a": 1}}), ("../x", {"cmd": "refit"})])
def test_only_the_commands_of_the_learning_page(allowed, ha, event):
    with pytest.raises(HAError):
        allowed.command(*event)
    assert ha.sent == []


def test_an_assistant_has_no_way_to_the_controls_of_the_real_house():
    """The tools an AI gets are about simulated houses; the pages of the app are the only place that sends a change."""
    for name in os.listdir(os.path.join(ROOT, "bench")):
        if name.startswith("mcp_"):
            with open(os.path.join(ROOT, "bench", name), encoding="utf-8") as fh:
                code = fh.read()
            assert "/api/ha/" not in code and ".allow(" not in code and "HomeAssistant(" not in code, name
