"""Watching a real house: read-only, the token stays here, and only a working address is kept."""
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
        body = {"/local/house/mpc.json": {"zones": [{"id": "z1"}]}, "/local/house/live.json": {"t": 1},
                "/api/": {"message": "API running."} if ok else None,
                "/api/states": [{"entity_id": "switch.mpc_heating_active", "state": "on"}, "odd"] if ok else None}.get(self.path, 404)
        self.send_response(404 if body == 404 else 401 if body is None else 200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    do_POST = do_PUT = do_DELETE = do_GET


@pytest.fixture
def ha():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHA)
    server.seen, server.redirect = [], {}
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_connect_read_and_forget(ha, tmp_path):
    source = HomeAssistant(str(tmp_path))
    assert source.status() == {"connected": False, "url": None, "token": False}
    status = source.connect({"url": ha.url + "/", "token": f" {TOKEN} "})
    assert status == {"connected": True, "url": ha.url, "token": True}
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
    assert source.check() == {"connected": True, "url": ha.url, "token": True, "generated": None, "zones": 1}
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
