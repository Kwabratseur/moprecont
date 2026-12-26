"""Who is home: any person or device, OR the switch (presence.py), and what the rooms do with it."""
import time

import pytest
from test_house_cende import DATA, CendeEngine, S

from moprecont import presence
from moprecont.const import ENT_PRESENCE_OVERRIDE as SWITCH

A, B = "person.resident_1", "person.resident_2"


def _home(states, cfg=None, persons=()):
    table = {e: v if isinstance(v, S) else S(e, v) for e, v in states.items()}
    return presence.somebody_home(cfg or {}, table.get, persons)[:2]


@pytest.mark.parametrize("a, b, switch, home, by", [
    ("home", "not_home", "off", True, "detected"),
    ("not_home", "home", "off", True, "detected"),
    ("not_home", "not_home", "on", True, "switch"),          # a visitor, or somebody without a phone
    ("home", "home", "on", True, "switch"),
    ("not_home", "not_home", "off", False, "detected"),
    ("Work", "not_home", "off", False, "detected"),          # another place than home is not home
    ("unknown", "home", "off", True, "detected"),
    ("unknown", "not_home", "off", False, "detected"),       # the ones that know decide
    ("unavailable", "unknown", "off", None, None),           # nobody knows: off is no proof that all left
    ("unavailable", "unknown", "on", True, "switch"),
    ("not_home", "not_home", "unavailable", False, "detected"),
    ("home", "not_home", None, True, "detected"),
])
def test_anybody_or_the_switch(a, b, switch, home, by):
    states = {A: a, B: b, **({SWITCH: switch} if switch else {})}
    assert _home(states, {"presence": [A, B]}) == (home, by)
    assert _home(states, persons=[A, B]) == (home, by), "the persons of Home Assistant count without choosing them"


@pytest.mark.parametrize("switch, home", [("on", True), ("off", False), ("unavailable", None), (None, None)])
def test_a_home_without_detection_has_the_switch_alone(switch, home):
    states = {SWITCH: switch} if switch else {}
    by = None if home is None else "switch"
    assert _home(states) == (home, by)
    # a person without a phone says nothing, whichever way it got into the settings
    states[A] = S(A, "unknown", device_trackers=[])
    assert _home(states, persons=[A]) == (home, by) and _home(states, {"presence": A}) == (home, by)
    # with a phone that does not answer yet, off is no proof
    states[A] = S(A, "unknown", device_trackers=["device_tracker.phone"])
    assert _home(states, persons=[A]) == ((True, "switch") if switch == "on" else (None, None))


def test_devices_and_a_switch_of_your_own():
    cfg = {"presence": ["binary_sensor.motion", "device_tracker.phone"], "presence_override": "input_boolean.home"}
    off = {"binary_sensor.motion": "off", "device_tracker.phone": "not_home", "input_boolean.home": "off", SWITCH: "on"}
    assert _home(off, cfg) == (False, "detected"), "the chosen switch replaces the one of HeatMind"
    for entity, state in (("binary_sensor.motion", "on"), ("device_tracker.phone", "home"), ("input_boolean.home", "on")):
        assert _home({**off, entity: state}, cfg)[0] is True, entity


def _cycle(eng, states):
    for entity, state in states.items():
        eng.table[entity] = S(entity, state)
    eng.set_states(eng.table)
    out = eng._presence_adjust([20.5, 20.5], eng.cfg)
    return out, eng._act["presence"]


def test_the_rooms_drop_only_when_nobody_is_home():
    eng = CendeEngine(time.time(), data=dict(DATA))
    gone = {A: "not_home", B: "not_home", SWITCH: "off"}
    out, said = _cycle(eng, gone)
    assert out[0] < 20.5 and (said["present"], said["by"], said["detectors"]) == (False, "detected", [A, B])
    for back in ({A: "home"}, {SWITCH: "on"}):
        out, said = _cycle(eng, {**gone, **back})
        assert out == [20.5, 20.5] and said["present"] is True and said["drop_applied_k"] == 0
    assert said["override_entity"] == eng._goals_block(eng.cfg)["entities"]["presence_override"] == SWITCH


def test_i_am_away_beats_everything_and_the_pattern_only_fills_a_gap():
    eng = CendeEngine(time.time(), data=dict(DATA))
    eng._act["presence_away_until"] = time.time() + 3600
    out, said = _cycle(eng, {A: "home", SWITCH: "on"})
    assert out[0] < 20.5 and said["by"] == "timer"
    eng._act.pop("presence_away_until")
    now = time.time()
    unknown = {A: "unavailable", B: "unavailable", SWITCH: "off"}
    for usual in (True, False):
        eng._act["presence_hist"] = [{"t": now - 7 * 86400, "present": usual}]
        out, said = _cycle(eng, unknown)
        assert (said["present"], said["by"]) == (usual, "pattern") and (out[0] < 20.5) is (not usual)
    eng._act["presence_hist"], eng._act["presence_predict"] = [{"t": now - 7 * 86400, "present": False}], False
    out, said = _cycle(eng, unknown)
    assert out == [20.5, 20.5] and said["present"] is None and said["by"] is None
