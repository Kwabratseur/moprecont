"""Who gets in at the MCP server besides the app, what they may do there, and what they get to see."""
import json
import os
import stat
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from test_mcp_server import ROOT, mcp, request, rpc, tool_call          # noqa: F401 - mcp is a fixture

from bench import mcp_access, mcp_lab, mcp_stdio
from bench.mcp_access import Access, AccessError, at_home, on_this_computer
from bench.mcp_common import PROTOCOL_VERSION, ensure_token
from bench.mcp_server import Handler


def guest(mcp, choice=None, **more):
    """An assistant with the key of the settings."""
    access = Access(mcp.data)
    now = access.save({"on": True, **(choice or {})})
    return lambda payload=None, **kw: request(mcp, payload, headers={"Authorization": "Bearer " + now["key"], **more, **kw.pop("headers", {})}, **kw)


def tools(answer):
    return {t["name"] for t in json.loads(answer[2])["result"]["tools"]}


def test_the_choice_is_checked_and_kept_private(tmp_path):
    access = Access(tmp_path)
    assert access.now() == mcp_access.DEFAULT and not access.path.exists()
    first = access.save({"on": True})
    assert len(first["key"]) >= 32 and access.save({"run": False})["key"] == first["key"]
    if os.name != "nt":
        assert stat.S_IMODE(access.path.stat().st_mode) == 0o600
    assert access.save({}, new_key=True)["key"] != first["key"]
    for wrong in ({"on": 1}, {"reach": "internet"}, {"port": 80}, {"port": "8766"}, {"port": True}, {"key": "x" * 40}, {"else": 1}, []):
        with pytest.raises(AccessError):
            access.save(wrong)
    access.path.write_text("{ half")
    assert access.now() == mcp_access.DEFAULT                            # nobody gets in when it cannot be read


def test_an_assistant_gets_in_only_when_it_is_allowed(mcp):
    assert request(mcp)[0] == 200                                        # the app itself always
    key = Access(mcp.data).save({"on": True})["key"]
    use = lambda k: request(mcp, auth=False, headers={"Authorization": "Bearer " + k})[0]
    assert use(key) == 200 and use("x" * 43) == 401 and use("") == 401
    fresh = Access(mcp.data).save({}, new_key=True)["key"]
    assert use(key) == 401 and use(fresh) == 200                         # a new key locks out the old one at once
    Access(mcp.data).save({"on": False})
    assert use(fresh) == 401 and request(mcp)[0] == 200


def test_the_key_can_be_in_the_address(mcp):
    """Home Assistant only knows an address."""
    key = Access(mcp.data).save({"on": True})["key"]
    assert request(mcp, auth=False, path="/mcp/" + key)[0] == 200
    assert request(mcp, auth=False, path="/mcp/" + "x" * 43)[0] == 401
    assert request(mcp, auth=False, path="/mcp/")[0] == 401
    assert request(mcp, auth=False)[0] == 401
    assert request(mcp, auth=False, path="/else/" + key)[0] == 401


def test_the_home_network_is_let_in_only_when_asked_and_the_internet_never(mcp, monkeypatch):
    key = Access(mcp.data).save({"on": True})["key"]
    real = Handler.setup

    def ask(address, token=key, host="192.168.1.20:8766"):
        def setup(self):
            real(self)
            self.client_address = (address, 5555)
        monkeypatch.setattr(Handler, "setup", setup)
        return request(mcp, auth=False, headers={"Authorization": "Bearer " + token, "Host": host})[0]
    assert ask("192.168.1.5") == 401
    Access(mcp.data).save({"reach": "network"})
    assert ask("192.168.1.5") == 200 and ask("100.101.102.103") == 200
    assert ask("192.168.1.5", mcp.token) == 401                          # the key of the app never leaves this computer
    assert ask("8.8.8.8") == 403 and ask("not an address") == 403
    assert ask("127.0.0.1", host="evil.example") == 403                  # a web page that points its name at this computer
    assert ask("127.0.0.1", host="localhost:8766") == 200


@pytest.mark.parametrize("address, home, here", [
    ("127.0.0.1", True, True), ("::1", True, True), ("::ffff:127.0.0.1", True, True), ("192.168.1.4", True, False), ("10.1.2.3", True, False), ("172.20.0.3", True, False),
    ("fe80::1%eth0", True, False), ("fd12::1", True, False), ("100.64.0.9", True, False), ("::ffff:192.168.1.4", True, False), ("8.8.8.8", False, False),
    ("::ffff:8.8.8.8", False, False), ("2a00:1450::1", False, False), ("100.128.0.1", False, False), ("", False, False)])
def test_addresses(address, home, here):
    assert at_home(address) is home and on_this_computer(address) is here


def test_an_assistant_that_may_only_read_gets_no_other_tools(mcp):
    ask = guest(mcp)
    assert {"what_if_run", "boptest_run", "replay_run", "runs_list"} <= tools(ask())
    Access(mcp.data).save({"run": False})
    seen = tools(ask())
    assert {"house_get", "what_if_get", "runs_list", "run_get"} <= seen and not seen & {"what_if_run", "boptest_run", "boptest_sweep", "boptest_stop", "replay_run"}
    assert json.loads(ask(tool_call("boptest_stop"))[2])["error"]["code"] == -32602
    assert tools(request(mcp)) >= {"boptest_run", "what_if_run"}         # this does not hold for the app


def test_an_assistant_does_not_slow_down_the_app(mcp):
    ask = guest(mcp)
    for _ in range(30):
        ask(tool_call("runs_list"))
    assert "rate limit" in ask(tool_call("runs_list"))[2]
    assert "isError\": false" in request(mcp, tool_call("runs_list"))[2].replace("isError\":false", "isError\": false")


def test_both_versions_of_the_protocol(mcp):
    ask = guest(mcp)
    hello = lambda version: json.loads(ask(rpc("initialize", {"protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "an-editor", "version": "1"}}))[2])["result"]
    assert hello("2025-06-18")["protocolVersion"] == "2025-06-18"
    assert hello(PROTOCOL_VERSION)["protocolVersion"] == PROTOCOL_VERSION == hello("2024-01-01")["protocolVersion"]
    assert ask(headers={"MCP-Protocol-Version": "2025-06-18"})[0] == 200
    lines = [json.loads(x) for x in (mcp.data / "mcp_audit.jsonl").read_text().splitlines()]
    assert lines[-1]["via"] == "an-editor"


HOUSE = {"name": "Villa Zon", "type": "terraced", "insulation": 3, "battery_kwh": 10.0, "rooms": [{"name": "Kamer van Noor", "area": 12.0, "wish": 20.0}, {"name": "Bad", "area": 6.0, "wish": 22.0}]}


@pytest.fixture
def lab(mcp, monkeypatch):
    """The app as the tools see it, with a queue in which the variants are done at once."""
    asked = []

    def app(data_dir, path, body=None):
        if path == "/api/whatif/run":
            asked.append(body)
            jobs = [{"group": "ab12cd34", "label": label} for label in ["", *[v["label"] for v in body["variants"]]]]
            return {"group": "ab12cd34", "queue": jobs, "pace_s": 10, "slots": 3}
        if path == "/api/library":
            card = lambda i, label, ref, cost, kept, cold: {"id": f"{i:016x}", "created_at": "2026-12-24", "status": "complete", "days": 2, "error": None,
                                                           "what_if": {"group": "ab12cd34", "label": label, "reference": ref}, "metrics": {"mpc": {"cost": cost, "kept": kept, "kwh": 30, "hp": 20, "cold": cold}}}
            return {"runs": [card(1, "", True, 12.0, 1.0, .5), card(2, "Kamer van Noor warmer", False, 14.0, 1.0, .2)]}
        return {"house": HOUSE, "start": None, "queue": []}
    monkeypatch.setattr(mcp_lab, "_app", app)
    return SimpleNamespace(asked=asked)


def content(answer):
    result = json.loads(answer[2])["result"]
    return result.get("structuredContent") or json.loads(result["content"][0]["text"]) if not result["isError"] else result["content"][0]["text"]


def test_names_of_rooms_stay_here_unless_they_may_be_seen(mcp, lab):
    ask = guest(mcp)
    seen = json.dumps(content(ask(tool_call("house_get"))))
    assert "Noor" not in seen and "Villa" not in seen and "Room 1" in seen and '"name"' in seen
    Access(mcp.data).save({"names": True})
    assert content(ask(tool_call("house_get")))["app"]["rooms"][0]["name"] == "Kamer van Noor"
    assert content(request(mcp, tool_call("house_get")))["app"]["name"] == "Villa Zon"


def test_names_in_a_stored_test_are_replaced(mcp):
    from bench.library import Library
    folder = Library(mcp.data).folder("00000000000000aa") if hasattr(Library, "folder") else mcp.data / "runs" / "00000000000000aa"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "house.json").write_text(json.dumps(HOUSE))
    (folder / "case.json").write_text(json.dumps({"goals": {"setpoints": {"Studeerkamer Kees": 20}, "schedules": {"Zolder Fleur": []}}}))
    clean = mcp.runner.without_names({"run_id": "00000000000000aa", "case_name": "Villa Zon", "report": {"zones": {"Kamer van Noor": 1, "Studeerkamer Kees": 2, "Bad": 3, "Zolder Fleur": 4}}, "status": "complete"})
    text = json.dumps(clean)
    assert not any(n in text for n in ("Noor", "Kees", "Villa", "Fleur")) and clean["status"] == "complete" and len(clean["report"]["zones"]) == 4


def test_a_question_goes_to_the_app_as_the_page_would_ask_it(mcp, lab):
    ask = guest(mcp)
    variants = [{"battery_kwh": 20}, {"profile": "economical", "wish_k": -1}, {"contract": "day_night", "low": .2}, {"label": "Top", "insulation": 4, "pv_kwp": 0}]
    done = content(ask(tool_call("what_if_run", {"variants": variants, "days": 2, "name": "Loont het?"})))
    assert done["group"] == "ab12cd34" and done["variants"][0] == "as it is" and len(done["variants"]) == 5 and done["expected_seconds"] == round(5 * 2 * 10 / 3)
    sent = lab.asked[0]
    assert (sent["way"], sent["days"], sent["name"]) == ("free", 2, "Loont het?")
    assert [v["change"] for v in sent["variants"]] == [{"house": {"battery_kwh": 20}}, {"controls": {"select.mpc_heating_profiel": "Zuinig"}, "wish_k": -1},
                                                       {"contract": {"kind": "day_night", "buy": .28, "low": .2, "sell": .05}}, {"house": {"pv_kwp": 0, "insulation": 4}}]
    assert [v["label"] for v in sent["variants"]] == ["Home battery 20 kWh", "Economical, -1 °C", "Day and night contract", "Top"]


@pytest.mark.parametrize("args, says", [
    ({"variants": []}, "1 to 8"), ({"variants": [{}]}, "something that changes"), ({"variants": [{"battery_kwh": -1}]}, "0 to 200"), ({"variants": [{"battery": 5}]}, "unknown field"),
    ({"variants": [{"insulation": 2.5}]}, "whole number"), ({"variants": [{"buy": .3}]}, "needs a contract"), ({"variants": [{"profile": "party"}]}, "one of"),
    ({"variants": [{"battery_kwh": 5}], "days": 30}, "0.25 to 7"), ({"variants": [{"battery_kwh": 5}], "house": "real"}, "no copy"), ({"variants": [{"battery_kwh": 5}], "path": "/"}, "unknown argument")])
def test_a_wrong_question_says_what_is_wrong(mcp, lab, args, says):
    answer = content(request(mcp, tool_call("what_if_run", args)))
    assert isinstance(answer, str) and says in answer and not lab.asked


def test_the_outcome_is_the_difference_per_day(mcp, lab):
    found = content(request(mcp, tool_call("what_if_get")))
    assert found["done"] and found["days"] == 2
    base, other = found["variants"]
    assert (base["label"], base["cost_eur"], other["cost_eur"], other["difference_eur_per_day"], other["too_cold_degree_hours"]) == ("as it is", 11.0, 13.0, 1.0, .2)


def test_the_profiles_and_limits_are_those_of_the_page():
    from bench import houses
    page = (ROOT / "bench" / "whatif.html").read_text(encoding="utf-8")
    for name in mcp_lab.PROFILES.values():
        assert f'"{name}"' in page
    for key, (low, high, _) in mcp_lab.SIZES.items():
        house = {**houses.example("en"), key: high}
        assert houses.normalize(house)[key] == high
        assert houses.normalize({**house, key: low})[key] == low
    # the anticipation time: the same limits as the slider in Home Assistant
    from bench.local_house import CONTROLS
    limits, entity = mcp_lab.VARIANT["properties"]["anticipation_h"], "number.mpc_heating_anticipation_hours"
    assert (limits["minimum"], limits["maximum"]) == (CONTROLS[entity][1]["min"], CONTROLS[entity][1]["max"]) and entity in page
    assert mcp_lab.change({"anticipation_h": 12, "profile": "sun"})[1]["controls"] == {"select.mpc_heating_profiel": "Zon", entity: 12}


def test_without_the_app_it_says_so(mcp):
    assert "not open" in content(request(mcp, tool_call("house_get")))


# ---------------------------------------------------------------- over standard input and output
def talk(proc, method, params=None, request_id=1):
    proc.stdin.write(json.dumps(rpc(method, params, request_id)) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline()) if request_id is not None else None


def test_a_program_that_starts_its_own_server(tmp_path):
    """The Claude app and editors do this; it works while the app is closed too."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
    proc = subprocess.Popen([sys.executable, "-m", "bench.desktop_app", "--data", str(tmp_path), "--mcp"], cwd=ROOT, env=env, text=True, encoding="utf-8",
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "claude-ai", "version": "1"}}
        assert "switched off" in talk(proc, "initialize", hello)["error"]["message"]
        Access(tmp_path / "boptest").save({"on": True})
        assert talk(proc, "initialize", hello)["result"]["protocolVersion"] == "2025-06-18"
        talk(proc, "notifications/initialized", request_id=None)
        assert "what_if_run" in {t["name"] for t in talk(proc, "tools/list", request_id=2)["result"]["tools"]}
        answer = talk(proc, "tools/call", {"name": "runs_list", "arguments": {}}, 3)
        assert answer["id"] == 3 and answer["result"]["isError"] is False
        proc.stdin.write("no json\n")
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["error"]["code"] == -32700
    finally:
        proc.stdin.close()
        assert proc.wait(timeout=20) == 0


def test_a_long_test_does_not_hold_up_the_next_question(tmp_path):
    Access(tmp_path).save({"on": True})
    out, first = [], threading.Event()
    bridge = mcp_stdio.Bridge(tmp_path, lambda: ("http://127.0.0.1:1/mcp", lambda: None), None)

    def post(url, message, key):
        if message["method"] == "tools/call":
            first.wait(5)
        return {"id": message["id"], "result": {}}
    bridge._post, bridge.say = post, lambda a: out.append(a["id"])

    def source():
        yield json.dumps(rpc("tools/call", {"name": "boptest_run"}, 1))
        yield json.dumps(rpc("ping", {}, 2))
        assert out == [2]
        first.set()
    bridge.run(source())
    assert out == [2, 1]                                                 # and the last answer is out before it ends


def test_the_home_network_needs_the_setting(tmp_path):
    from bench import mcp_server
    with pytest.raises(SystemExit):
        mcp_server.main(["--bind", "0.0.0.0", "--data", str(tmp_path), "--port", "0"])
    ensure_token(tmp_path)
