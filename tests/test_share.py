"""Sharing a test: one file without the names of rooms and houses, that somebody else can open."""
import copy
import json

import pytest

from test_library import SETTINGS, boptest, call, get, keep, replays, server, until  # noqa: F401  (fixtures)

from bench import houses, share
from bench.library import Library, LibraryError
from moprecont import simcase

HOUSE = houses.normalize({"name": "Villa Zonnehoek", "battery_kwh": 10, "battery_kw": 5, "rooms": [
    {"name": "Slaapkamer Noor", "floor": 1, "area": 20}, {"name": "Noor", "floor": 0, "area": 10, "neighbours": ["Slaapkamer Noor"]},
    {"name": "Werkkamer", "floor": 0, "area": 12, "neighbours": ["Noor"]}]})
SECRETS = ("Noor", "noor", "Zonnehoek", "Werkkamer", "werkkamer", "/home/somebody")


@pytest.fixture
def private(tmp_path, replays):  # noqa: F811
    """A replay whose rooms carry names of people."""
    feed = (replays / "plan.jsonl").read_text()
    rooms = json.loads(feed.splitlines()[0])["measured"]
    for old, new in zip(list(rooms), [r["name"] for r in HOUSE["rooms"]]):
        feed = feed.replace(json.dumps(old), json.dumps(new))
    (tmp_path / "live.jsonl").write_text(feed)
    lib = Library(tmp_path / "mine")
    case = simcase.default_case()
    case["goals"]["setpoints"] = {"Slaapkamer Noor": 19.0, "Werkkamer": 21.0}
    night = {"days": [True] * 7, "from": "22:00", "until": "06:00", "setpoint": 17.0}
    case["goals"]["schedules"] = {"Slaapkamer Noor": [night], "Zolder Kees": [night]}                                 # and a room of an earlier house
    settings = dict(SETTINGS["plan"], path="/home/somebody/data")
    run = lib.keep_replay(str(tmp_path / "live.jsonl"), str(replays / "plan.json"), str(replays / "plan.log"), settings, case, HOUSE, "complete",
                          name="Villa Zonnehoek, Werkkamer 21 °C")
    lib.about(run, note="asked Noor about the bedroom")
    return lib, run


def test_no_name_leaves_the_house(private):
    lib, run = private
    text = json.dumps(share.pack(lib, [run]), ensure_ascii=False)
    assert not [s for s in SECRETS if s in text]
    test = json.loads(text)["tests"][0]
    assert test["name"] == "House, Room 3 21 °C" and "logs" not in test["report"]
    assert [r["name"] for r in test["house"]["rooms"]] == ["Room 1", "Room 2", "Room 3"] and test["house"]["rooms"][0]["neighbours"] == ["Room 2"]
    assert test["case"]["goals"]["setpoints"] == {"Room 1": 19.0, "Room 3": 21.0} and test["house"]["battery_kwh"] == 10
    assert "Kees" not in text and "Room 1" in test["case"]["goals"]["schedules"] and len(test["case"]["goals"]["schedules"]) == 2
    assert not [k for k in lib.settings(run) if "Zolder" in k] and [k for k in lib.settings(run) if k.startswith("goals.schedules.Slaapkamer")]
    assert "Kamer 1" in json.dumps(share.pack(lib, [run], "Kamer"))


def test_somebody_else_opens_it(private, tmp_path):
    lib, run = private
    theirs = Library(tmp_path / "theirs")
    made, = share.unpack(theirs, json.loads(json.dumps(share.pack(lib, [run]))))
    mine, new = lib.card(run), theirs.card(made)
    assert new["shared"] and not mine["shared"] and made != run and new["metrics"] == mine["metrics"] and new["days_done"] == mine["days_done"]
    assert (new["name"], new["house"], new["kind"]) == ("House, Room 3 21 °C", "House", "replay")
    curves = [x.series([i], 20)["series"][i] for x, i in ((lib, run), (theirs, made))]
    assert curves[0].keys() == curves[1].keys() and curves[0]["h"] == curves[1]["h"]
    kind, _, case, house = theirs.again(made)                                  # it can be done again: with this house and these wishes
    assert kind == "replay" and house["rooms"][0]["name"] == "Room 1" and case["goals"]["setpoints"]["Room 1"] == 19.0


def test_names_in_every_shape():
    pack = share.Pack(["Noor", "Slaapkamer Noor", "Jo"])
    for before, after in {"Slaapkamer Noor 19 °C, noor": "Room 2 19 °C, Room 1", "Noor": "Room 1", "climate.slaapkamer_noor": "climate.room_2", "select.mpc_heating_noor": "select.mpc_heating_room_1",
                          "Noordwijk": "Noordwijk", "Jo": "Room 3", "C:\\Users\\noor\\x": "~\\x", "/home/noor/x": "~/x", "Zuinig": "Zuinig"}.items():
        assert pack.clean({"a": [before], before: 1}) == {"a": [after], after: 1}
        pack.check(pack.clean([before]))
    assert pack.clean({"T": {"Noor": 20.5}, "n": None, "ok": True}) == {"T": {"Room 1": 20.5}, "n": None, "ok": True}


def test_a_name_that_is_still_there_stops_it():
    pack = share.Pack(["Noor"])
    for left in ({"events": ["the window of Noor was open"]}, {"Noor": 1}, ["noor is home"]):
        with pytest.raises(LibraryError, match="not shared"):
            pack.check(left)


def test_what_can_be_shared(private):
    lib, run = private
    broken = boptest(lib, "a" * 16, status="failed")
    for ids in ([], [broken], ["b" * 16], [run] * 2 + ["../x"]):
        with pytest.raises(LibraryError):
            share.pack(lib, ids)


@pytest.mark.parametrize("damage", [
    lambda d: d.update(format="other"), lambda d: d.update(format_version=2), lambda d: d.update(tests=[]), lambda d: d.update(tests=["x"]),
    lambda d: d["tests"].extend(copy.deepcopy(d["tests"]) * 24), lambda d: d["tests"][0].pop("steps"), lambda d: d["tests"][0].update(steps=[{"t": "x"}]),
    lambda d: d["tests"][0]["manifest"].update(kind="shell"), lambda d: d["tests"][0]["manifest"].update(status="running"),
    lambda d: d["tests"][0]["manifest"].pop("config"), lambda d: d["tests"][0]["house"].update(rooms="none"),
    lambda d: d["tests"][0]["house"].update(battery_kwh=-3), lambda d: d["tests"][0]["case"].update(goals=4), lambda d: d["tests"][0].update(name="x" * 200),
    lambda d: d["tests"][0]["report"].update(extra="x" * 5000), lambda d: d["tests"].append({}),
], ids=range(16))
def test_a_file_that_is_not_right_adds_nothing(private, tmp_path, damage):
    lib, run = private
    theirs, raw = Library(tmp_path / "theirs"), json.loads(json.dumps(share.pack(lib, [run])))
    damage(raw)
    with pytest.raises(LibraryError):
        share.unpack(theirs, raw)
    assert theirs.list()["runs"] == [] and not list(theirs.registry.runs.iterdir())


def test_a_name_from_outside_stays_text(private, tmp_path):
    lib, run = private
    raw = json.loads(json.dumps(share.pack(lib, [run])))
    raw["tests"][0].update(run_id="../../x")
    raw["tests"][0]["manifest"].update(run_id="../../x", files={"contract": "../../../etc/passwd"}, case_name="<b>case</b>")
    theirs = Library(tmp_path / "theirs")
    made, = share.unpack(theirs, raw)
    manifest = json.loads((theirs.registry.runs / made / "run.json").read_text())
    assert manifest["run_id"] == made and manifest["files"]["contract"] == f"runs/{made}/contract.jsonl"
    page = open(share.__file__.replace("share.py", "library.html"), encoding="utf-8").read()
    assert "innerHTML" not in page.replace("svg.innerHTML", "")                 # what comes from a file is only ever text


def test_through_the_server(server):  # noqa: F811
    api = server + "/api/library"
    get(server + "/api/restart?days=0.125&step_s=3600&workers=1", {})
    run = until(lambda: get(server + "/api/activity")["ended"])[0]["id"]
    whole = get(f"{api}/share?ids={run}&lang=nl")
    assert whole["format"] == share.FORMAT and len(whole["tests"]) == 1
    whole["tests"][0]["report"]["padding"] = ["x" * 1000] * 90                     # more than any other question may send
    made, = get(api + "/import", whole)["ids"]
    assert {r["id"]: r["shared"] for r in get(api)["runs"]} == {run: False, made: True}
    assert call(api + "/import", {"format": "x"})[0] == 400 and call(api + "/share?ids=" + "0" * 16)[0] in (400, 404)
