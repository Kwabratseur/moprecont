"""The debug log and the report made of it: what a round says, what is kept, and that no name slips through."""
import json
import logging
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import ha_source, local_house as lh  # noqa: E402
from bench.house_ui import HouseError, HouseRunner  # noqa: E402
from moprecont import debuglog as D  # noqa: E402

ENTRY = {"version": 1, "options": {}, "data": {
    "name": "Jones", "rooms": [{"name": "Jane's room", "climate": "climate.jane"}, {"name": "Attic", "climate": "climate.attic_tado"}],
    "presence": ["person.jane"], "t_out": "sensor.jones_garden", "extras": {"x": {"token": "s3cret", "url": "http://jones.example", "lamp": "light.jane"}}}}


@pytest.fixture(scope="module")
def house():
    h = lh.LocalHouse(days=3, history=2)
    h.plan()
    return h


def text_of(eng):
    return [row[2] for row in eng._act["debug"]]


def test_a_round_tells_what_it_read_decided_and_how_long_it_took(house):
    lines = [line for line in text_of(house.eng) if not line.startswith("event")]
    assert [line.split(":")[0] for line in lines][:3] == ["read", "heat", "plan"]
    assert lines[-1].startswith("round took")
    assert "Living room" in lines[0] and "plan: made" in "\n".join(lines) and not [x for x in lines if "not told" in x]


def test_a_failed_plan_says_where(house, monkeypatch):
    h = lh.LocalHouse(days=3, history=2)
    monkeypatch.setattr("moprecont.engine.plan_mod.run_shadow_plan", lambda *a, **k: 1 / 0)
    with pytest.raises(RuntimeError):
        h.plan()
    lines = h.eng._act["debug"]
    assert [r for r in lines if r[1] == "error" and "engine.py:" in r[2] and "ZeroDivisionError" in r[2]]
    assert [r for r in lines if r[2].startswith("plan: FAILED")]


def test_the_log_keeps_a_day_and_never_grows_without_end():
    act = {}
    for t in range(0, 40 * 3600, 900):
        D.add(act, f"round {t}", now=t)
    assert len(act["debug"]) == 97 and act["debug"][0][0] == 40 * 3600 - 900 - D.KEEP_S
    D.add(act, "round 143100", now=143200)
    assert len(act["debug"]) == 97 and act["debug"][-1][0] == 143200, "the same line again is one line"
    for i in range(D.KEEP_LINES + 50):
        D.add(act, f"{i} " + "x" * 9000, now=143300)
    assert len(act["debug"]) == D.KEEP_LINES and len(act["debug"][-1][2]) == D.LINE


def test_what_was_written_left_alone_and_what_failed():
    lines = D.wrote_lines({"wrote": True, "supply": 31.0, "skipped": ["fan: fan.x unavailable"], "errors": {"zone:climate.z": "Timeout()"}})
    assert lines == ['wrote: yes: {"supply": 31.0}', "left alone: fan: fan.x unavailable", "write failed: zone:climate.z: Timeout()"]
    assert D.wrote_lines({"wrote": False, "reason": "marker off (shadow)"}) == ["wrote: no, marker off (shadow)"]


def test_warnings_of_the_loggers_come_along():
    act, log = {}, logging.getLogger("moprecont.test_debuglog")
    catch = D.Catch(lambda: act)
    log.addHandler(catch)
    try:
        log.info("not this")
        try:
            {}["gone"]
        except KeyError:
            log.exception("reading %s", "the sun")
    finally:
        log.removeHandler(catch)
    (_, level, text), = act["debug"]
    assert level == "error" and text.startswith("reading the sun | test_debuglog.py:") and "KeyError" in text


def facts(anonymise):
    return D.facts(None, None, json.loads(json.dumps(ENTRY)), lambda e: ("4.5", {"unit_of_measurement": "°C"}) if e == "sensor.jones_garden" else None, {"x": "1"},
                   anonymise, ["Jane"])


def test_anonymous_means_no_name_anywhere():
    found = facts(True)
    text = D.report(found) + json.dumps(found)
    assert not [w for w in ("jane", "jones", "attic", "s3cret") if w in text.lower()]
    assert '"Room 2"' in text and found["entities"][found["entry"]["data"]["t_out"]] == {"state": 4.5, "unit_of_measurement": "°C"}


def test_with_names_rooms_and_entities_stay_but_people_and_keys_never():
    text = D.report(facts(False))
    assert "sensor.jones_garden" in text and "climate.attic_tado" in text and "Attic" in text
    assert "person.jane" not in text and "s3cret" not in text and "jones.example" not in text


def test_addresses_and_keys_inside_a_message_are_taken_out():
    names = D.Names([], keep=True)
    got = names.text("Timeout for http://192.168.1.9:8123/x?t=1 from 10.0.0.7, me@home.nl, eyJhbGciOiJIUzI1NiJ9.eyJpc3Mi.abc, version 2026.10.4")
    assert got == "Timeout for <url> from <address>, <email>, <key>, version 2026.10.4"


def test_a_long_log_still_fits_in_an_issue():
    found = {**facts(True), "log": [f"12-30 04:{i % 60:02d} line {i} " + "y" * 300 for i in range(900)]}
    text = D.report(found)
    assert len(text) <= D.CLIP and "line 899 " in text and "line 0 " not in text
    assert "older ones are only in the diagnostics file" in text and text.startswith("```text") and text.rstrip().endswith("```")


def round_of(i, water="55 C"):
    at = f"12-30 {i // 4 % 24:02d}:{i % 4 * 15:02d}"
    return [f"{at} read: round {i} " + "r" * 300, f"{at} devices: water: {water}", f"{at} health: level 5; nothing to report"]


def test_what_stays_the_same_is_told_once():
    log = [line for i in range(4) for line in round_of(i)] + round_of(4, "45 C") + round_of(5)
    shown, left = D._log_part(log, 10 ** 6)
    assert left == 0 and [x.split(" ", 2)[2] for x in shown if " devices" in x] == ["devices: water: 55 C", "devices: water: 45 C", "devices: water: 55 C"]
    assert len([x for x in shown if " health" in x]) == 1 and len([x for x in shown if " read" in x]) == 6


def test_what_still_held_is_told_when_the_start_is_cut_off():
    log = [line for i in range(90) for line in round_of(i)]
    shown, left = D._log_part(log, 5000)
    assert shown[:2] == round_of(0)[1:] and shown[-1].startswith("12-30 22:15 read: round 89"), "its own time says since when"
    assert log[left] == shown[2] and sum(len(x) + 1 for x in shown) <= 5000
    assert D._log_part(["12-30 04:00 read: " + "x" * 900], 100) == ([], 1)


def test_the_plan_of_the_battery_has_its_own_line():
    lines = D.wrote_lines({"wrote": True, "battery_preview": {"slots": ["03:15 charge 72%", "05:15 hold"], "now": 1}, "battery_resent": {"n": 2, "t": 1798655039}})
    assert lines == ['wrote: yes: {"battery_resent": {"n": 2}}', "battery plan: 03:15 charge 72%, 05:15 hold; now slot 2"]


def test_an_entity_is_one_line_with_what_it_is_for():
    states = {"sensor.e1": {"state": 4.5, "unit_of_measurement": "W", "device_class": "power"}, "climate.e2": {"state": "heat", "hvac_action": "idle"}}
    roles = [{"role": "Power", "entity": "sensor.e1", "status": "ok"}, {"role": "Room 1", "entity": "climate.e2", "status": "unavailable"},
             {"role": "Attic", "entity": None, "status": "not set"}]
    assert D._entity_lines(states, roles) == ["-: Attic [not set]", "sensor.e1: 4.5 W, power - Power", "climate.e2: heat, idle - Room 1 [unavailable]"]


def test_a_room_and_its_id_get_the_same_kind_of_number():
    names = D.Names([{"name": "Attic"}, {"name": "Guest room"}])
    assert names({"id": "attic", "name": "Attic"}) == {"id": "room_1", "name": "Room 1"}
    assert names({"id": "guest_room", "name": "Guest room"}) == {"id": "room_2", "name": "Room 2"}


def test_the_simulated_house_gives_the_same_report(house):
    named, plain = house.debug_report(False), house.debug_report()
    assert "Living room" in named and "climate.living_room" in named
    assert "Living room" not in plain and "Room 1" in plain and "## Log (" in plain and ": missing" not in plain.split("weather.")[0]
    assert '"planned"' not in plain and "Buitentemperatuur" in plain.split("## Entities")[1]


def test_the_lab_asks_its_house_and_waits_for_the_answer(tmp_path, monkeypatch):
    runner = HouseRunner(str(tmp_path))
    os.makedirs(runner.dir)

    def answer(msg):
        with open(os.path.join(runner.dir, "debug.json"), "w") as fh:
            json.dump({"id": msg["id"], "text": f"report {msg['anonymise']}"}, fh)
    monkeypatch.setattr(runner, "_send", answer)
    monkeypatch.setattr(runner, "running", lambda: True)
    ask = lambda data: runner.command("call", {"domain": "mpc_heating", "service": "debug_report", "data": data})
    assert ask({"anonymise": False}) == {"response": {"house": {"text": "report False"}}}
    with pytest.raises(HouseError):
        ask({"anonymise": "no"})


def test_a_real_house_gives_its_report_without_the_controls(tmp_path, monkeypatch):
    ha, asked = ha_source.HomeAssistant(str(tmp_path)), []
    monkeypatch.setattr(ha, "_get", lambda cfg, path, auth=False, body=None, timeout=None: asked.append((path, body)) or {
        "service_response": {"e": {"text": "hello"}}})
    ha.cfg = {"url": "http://x", "token": "t", "control": False}
    got = ha.call("mpc_heating", "debug_report", {"anonymise": True})
    assert got == {"states": {}, "response": {"e": {"text": "hello"}}} and not ha._lines(), "reading is not a change"
    assert asked == [("/api/services/mpc_heating/debug_report?return_response", {"anonymise": True})]
    with pytest.raises(ha_source.HAError):
        ha.call("mpc_heating", "refresh", {})
    ha.cfg = {"url": "http://x", "token": "", "control": False}
    with pytest.raises(ha_source.HAError):
        ha.call("mpc_heating", "debug_report", {})
