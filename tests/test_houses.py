"""Houses to simulate: a document that is checked, sizes that make sense, and a copy of what HeatMind publishes."""
import copy
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import houses as H, local_house as lh, replay, serve  # noqa: E402
from bench import real_house  # noqa: E402
from bench.house_ui import HouseBook, HouseError  # noqa: E402
from moprecont.publish import model_json_payload  # noqa: E402


def ten_rooms():
    """Ten rooms on three floors: five with a thermostat, three with only a sensor, two with neither."""
    def r(name, floor, area, near, **more):
        return dict(name=name, floor=floor, area=area, neighbours=near, **more)
    return H.normalize({
        "name": "Test house", "type": "semi", "year": 1998, "insulation": 3, "heat_pump_kw": 9, "pv_kwp": 6.5, "battery_kwh": 32,
        "battery_kw": 10, "car_kwh": 60, "car_kw": 11, "use_kwh": 4100, "rooms": [
            r("Parlour", 0, 36, ["Diner", "Porch"], wish=21), r("Diner", 0, 18, ["Porch"], wish=20.5), r("Porch", 0, 8, [], heated=False),
            r("Front", 1, 16, ["Corridor", "Back"], wish=18.5), r("Back", 1, 14, ["Corridor"], wish=19), r("Studio", 1, 10, ["Corridor", "Laundry"]),
            r("Laundry", 1, 7, ["Corridor"], heated=False, shower=True), r("Corridor", 1, 6, [], heated=False, measured=False),
            r("Loft", 2, 20, ["Store", "Corridor"], heated=False), r("Store", 2, 12, [], heated=False, measured=False)]})


def small(**more):
    return {"name": "Small", "rooms": [{"name": "One", "floor": 0, "area": 20}, {"name": "Two", "floor": 0, "area": 10, "neighbours": ["One"]}], **more}


def test_a_short_description_becomes_a_complete_house():
    h = H.normalize(small())
    assert h["rooms"][0]["neighbours"] == ["Two"]                                   # one side is enough
    assert all(r["loss_w_k"] > 0 and r["strength_w_k"] > 0 for r in h["rooms"])
    assert H.normalize(copy.deepcopy(h)) == h and H.normalize(json.loads(json.dumps(h))) == h
    assert H.digest(h) == H.digest(copy.deepcopy(h)) != H.digest({**h, "pv_kwp": 1.0})


@pytest.mark.parametrize("change", [
    {"rooms": []}, {"rooms": [{"name": "One", "floor": 0, "area": 0}]}, {"rooms": [{"name": "", "floor": 0, "area": 9}]},
    {"rooms": [{"name": "One", "floor": 0, "area": 9, "heated": False}]}, {"rooms": [{"name": "One", "floor": 0, "area": 9, "heated": 1}]},
    {"rooms": [{"name": n, "floor": 0, "area": 9} for n in ("Room 1", "room  1")]}, {"rooms": [{"name": "One", "floor": .5, "area": 9}]},
    {"rooms": [{"name": f"R{i}", "floor": 0, "area": 9} for i in range(25)]}, {"rooms": [{"name": "One", "floor": 0, "area": 9, "colour": 1}]},
    {"id": "../other"}, {"id": 5}, {"type": "castle"}, {"source": "web"}, {"phases": 2}, {"heat_pump_kw": 0}, {"pv_kwp": float("nan")},
    {"pv_kwp": True}, {"year": "1990"}, {"battery_kwh": 5, "battery_kw": 0}, {"schema": 2}, {"extra": 1}, {"name": "x" * 61}, {"model": {"Cm": 3}}])
def test_what_is_not_a_house_is_refused(change):
    with pytest.raises(H.HouseDocError):
        H.normalize(small(**change))


@pytest.mark.parametrize("raw", [None, [], "house", {}, {"name": "x"}, small(name="x", rooms=[None])])
def test_other_json_is_refused_too(raw):
    with pytest.raises(H.HouseDocError):
        H.normalize(raw)


@pytest.mark.parametrize("lang", H.LANGS)
def test_standard_houses_can_be_heated(lang):
    houses = H.standard(lang)
    assert len({h["id"] for h in houses}) == len(houses) == 6
    assert [H.digest({**h, "name": "", "rooms": len(h["rooms"])}) for h in houses] == \
        [H.digest({**h, "name": "", "rooms": len(h["rooms"])}) for h in H.standard("en")]            # only the names differ
    for h in houses:
        f = H.facts(h)
        assert h["source"] == "standard" and f["need_kw"] <= h["heat_pump_kw"] and f["coldest_c"] <= f["cold_c"], h["name"]
        assert 30 <= f["water_c"] <= 55 and .5 <= f["loss_w_k"] / f["area"] <= 3, h["name"]


def test_better_insulation_changes_the_losses_and_not_the_radiators():
    old = ten_rooms()
    new = H.renovate(old, 4)
    assert H.facts(new)["loss_w_k"] < .75 * H.facts(old)["loss_w_k"] and H.facts(new)["water_c"] < H.facts(old)["water_c"]
    assert [r["strength_w_k"] for r in new["rooms"]] == [r["strength_w_k"] for r in old["rooms"]]
    ratio = [a["loss_w_k"] / b["loss_w_k"] for a, b in zip(new["rooms"], old["rooms"])]
    assert max(ratio) - min(ratio) < .02
    assert H.facts(H.renovate(new, 3))["loss_w_k"] == pytest.approx(H.facts(old)["loss_w_k"], abs=2)
    assert old == ten_rooms()                                                       # the original is left alone
    with pytest.raises(H.HouseDocError):
        H.renovate(old, 9)
    with pytest.raises(H.HouseDocError):
        H.renovate(old, kind="castle")


@pytest.fixture(scope="module")
def lived():
    """A HeatMind in the house with ten rooms after a day with sun: (what it publishes, its complete model)."""
    house = lh.LocalHouse(lang="en", days=4, history=96, house=ten_rooms())
    with replay.sim_clock() as clk:
        house.warm_up(clk)
        for _ in range(4):
            clk["t"] = house.now()
            house.plan()
            house.record()
            house.advance()
        clk["t"] = house.now()
        house.plan()
        return json.loads(json.dumps(house.files()["mpc.json"])), json.loads(json.dumps(model_json_payload(house.eng, house.now()), allow_nan=False))


@pytest.fixture(scope="module")
def published(lived):
    return lived[0]


def test_every_room_is_published_also_without_sensor_or_thermostat(published):
    assert [z["name"] for z in published["zones"]] == ["Parlour", "Diner", "Front", "Back", "Studio"]
    rest = {z["name"]: any(v is not None for v in z.get("T") or []) for z in published["uncontrolled"]}
    assert rest == {"Porch": True, "Laundry": True, "Corridor": False, "Loft": True, "Store": False}


def test_a_copy_of_a_real_house_has_the_same_rooms_and_building(published):
    real, (copied, notes) = ten_rooms(), H.from_heatmind(published, "Copy")
    assert copied["source"] == "heatmind" and copied["name"] == "Copy" and len(copied["rooms"]) == 10
    mine = {r["name"]: r for r in copied["rooms"]}
    for r in real["rooms"]:
        c = mine[r["name"]]
        assert (c["floor"], c["heated"], c["measured"], sorted(c["neighbours"])) == (r["floor"], r["heated"], r["measured"], sorted(r["neighbours"]))
        assert c["loss_w_k"] == pytest.approx(r["loss_w_k"], rel=.02) and c["strength_w_k"] == pytest.approx(r["strength_w_k"], rel=.02)
        if r["heated"]:
            assert c["wish"] == r["wish"]
    assert copied["battery_kwh"] == 32 and copied["heat_pump_kw"] == 9 and copied["car_kw"] == pytest.approx(11, abs=.1)
    assert H.facts(copied)["need_kw"] == pytest.approx(H.facts(real)["need_kw"], abs=.2)
    assert {"area", "window_sun_w", "battery_kw", "pv_kwp"} <= set(notes) and "model" not in notes
    assert H.normalize(copied) == copied


def test_with_the_complete_model_the_copy_is_exact(lived):
    real, (copied, notes) = ten_rooms(), H.from_heatmind(*lived[:1], "Copy", lived[1])
    assert set(notes) <= {"pv_kwp", "use_kwh"} and H.normalize(copied) == copied
    mine = {r["name"]: r for r in copied["rooms"]}
    for r in real["rooms"]:
        c = mine[r["name"]]
        assert (c["area"], c["shower"], c["heating"]) == (r["area"], r["shower"], r["heating"]) and sorted(c["neighbours"]) == sorted(r["neighbours"])
        assert c["loss_w_k"] == pytest.approx(r["loss_w_k"], rel=.002) and c["strength_w_k"] == pytest.approx(r["strength_w_k"], rel=.002)
        assert c["sun"] / sum(q["sun"] for q in copied["rooms"]) == pytest.approx(r["sun"] / sum(q["sun"] for q in real["rooms"]), abs=.005)     # a share
    for key in ("battery_kwh", "battery_kw", "car_kwh", "fuse_a", "phases", "year", "type"):
        assert copied[key] == real[key], key


def test_the_model_holds_what_a_simulation_needs_and_no_way_back(lived):
    model = lived[1]
    assert model["schema"] == 1 and len(model["rooms"]) == len(model["state"]["T"]) == 10 and len(model["state"]["mass"]) == len(model["floors"])
    assert {"Cz", "Cm", "Hm", "K", "g", "b"} <= set(model["params"]) and {"UA", "UA_p", "eta"} <= set(model["plant"])
    assert not {"url", "token", "password"} & set(re.findall(r'"([a-z_]+)":', json.dumps(model)))
    assert model_json_payload(type("E", (), {"_p": None, "_est": None, "cfg": {}})()) is None              # before the first plan


def test_the_real_house_gives_a_place_to_start(lived):
    mpc, model = lived
    doc = real_house.start_point(mpc, {}, model)
    n = len(doc["series"]["t_out"])
    assert doc["exact"] and set(doc["mass"]) == {"0", "1", "2"} and n - doc["now"] == real_house.AHEAD * 96 + real_house.TAIL
    assert all(len(v) == n and None not in v for v in doc["series"].values()) and set(doc["rooms"]) == {r["name"] for r in ten_rooms()["rooms"]}
    # the wishes already hold these corrections
    assert (doc["controls"]["number.mpc_heating_felt_weight"], doc["controls"]["switch.mpc_heating_presence_override"]) == ("0", "on")
    assert real_house.check(json.loads(json.dumps(doc)))["house"]["name"] == "My house"
    assert not real_house.start_point(mpc)["exact"] and real_house.start_point(mpc, {}, dict(model, t=0))["mass"] is None
    with pytest.raises(real_house.StartError):
        real_house.start_point({})


def test_a_copy_can_be_simulated(published):
    copied, _ = H.from_heatmind(published)
    house = lh.LocalHouse(days=2, history=4, house=copied)
    with replay.sim_clock() as clk:
        house.warm_up(clk)
        clk["t"] = house.now()
        house.plan()
        made = house.files()["mpc.json"]
    assert len(made["zones"]) + len(made["uncontrolled"]) == 10 and house.out.get("fallback") is None


@pytest.mark.parametrize("raw", [None, {}, {"zones": []}, {"zones": {}}, []])
def test_nothing_published_is_an_answer(raw):
    with pytest.raises(H.HouseDocError):
        H.from_heatmind(raw)


def test_a_bare_plan_still_gives_a_house():
    h, notes = H.from_heatmind({"zones": [{"id": "a", "name": "Same"}, {"id": "b", "name": "Same"}, {"id": "c"}]})
    assert [r["name"] for r in h["rooms"]] == ["Same", "Same 2", "c"] and {"model", "use_kwh"} <= set(notes)


def test_houses_live_in_one_process_after_each_other():
    """The model of the engine is one per process: a small house after a large one starts clean."""
    def lives(doc):
        house = lh.LocalHouse(days=2, history=4, house=doc)
        with replay.sim_clock() as clk:
            house.warm_up(clk)
            clk["t"] = house.now()
            house.plan()
            made = house.files()["mpc.json"]
        return [z["name"] for k in ("zones", "uncontrolled") for z in made[k]], [z["T_plan"][:8] for z in made["zones"]]
    before, large, after = lives(H.example()), lives(ten_rooms()), lives(H.example())
    assert before == after and len(large[0]) == 10 and len(before[0]) == 5


def test_what_else_a_house_has_to_control():
    plain = ten_rooms()
    assert "devices" not in plain and H.devices(plain) == {}
    assert H.digest(H.normalize({**plain, "devices": {"cooling": False}})) == H.digest(plain)            # nothing extra: the same house as ever
    house = H.normalize({**plain, "devices": {"hot_water": True, "ventilation": True, "cooling": False, "blinds": "front"}})
    assert house["devices"] == {"hot_water": True, "ventilation": True, "blinds": "Front"} and H.normalize(copy.deepcopy(house)) == house
    case = H.devices(house)
    assert set(case) == {"dhw", "ventilation", "blinds"} and case["blinds"]["zone"] == "front"
    assert case["ventilation"]["qv_per_pct"] * 35 == pytest.approx(max(house["vent_m3h"], 30), rel=.01)   # its usual fresh air at the usual position
    assert "blinds" not in H.normalize({**house, "devices": {**house["devices"], "blinds": "Gone"}})["devices"]
    for wrong in ([], {"pool": True}, {"cooling": 1}, {"blinds": True}):
        with pytest.raises(H.HouseDocError):
            H.normalize({**plain, "devices": wrong})


def test_a_replay_runs_in_the_chosen_house(tmp_path):
    doc = tmp_path / "house.json"
    doc.write_text(json.dumps(ten_rooms()))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT]))
    rows, runs = {}, []
    for n in (1, 2):                                                                # two workers give the same answers as one
        runs.append(subprocess.Popen([sys.executable, "-m", "bench.replay", "--days", ".25", "--step-s", "3600", "--workers", str(n), "--house", str(doc),
                                      "--live", str(tmp_path / f"{n}.jsonl"), "--out", str(tmp_path / f"{n}.json")], env=env, cwd=tmp_path,
                                     stdout=subprocess.DEVNULL))
    for n, run in zip((1, 2), runs):
        assert run.wait(timeout=100) == 0
        report = json.loads((tmp_path / f"{n}.json").read_text())
        assert report["ok"] and report["house"] == {"name": "Test house", "sha256": H.digest(ten_rooms())}
        rows[n] = [r for r in map(json.loads, (tmp_path / f"{n}.jsonl").read_text().splitlines()) if not r.get("done")]
    clock = {"cycle_s", "elapsed_s"}
    assert len(rows[1]) == 6 and set(rows[1][0]["measured"]) >= {"Parlour", "Loft"}
    assert [{k: v for k, v in r.items() if k not in clock} for r in rows[1]] == [{k: v for k, v in r.items() if k not in clock} for r in rows[2]]


# ------------------------------------------------------------------ the list on this computer
def test_the_book_keeps_changes_and_removes_houses(tmp_path):
    book = HouseBook(str(tmp_path))
    assert book.chosen() is None and book.current("nl")["name"] == "Voorbeeldhuis" and book.saved() == []
    kept = book.save({"house": H.standard()[1]})["house"]
    assert kept["source"] == "own" and kept["id"].startswith("my_") and book.saved() == [kept]
    again = book.save({"house": {**kept, "pv_kwp": 2.0}})["house"]
    assert again["id"] == kept["id"] and [h["pv_kwp"] for h in book.saved()] == [2.0]             # the same house, changed
    assert book.save({"house": H.standard()[1]})["house"]["id"] != kept["id"] and len(book.saved()) == 2
    book.use({"house": kept})
    assert book.chosen() and book.current() == kept
    if os.name != "nt":
        assert os.stat(book.chosen()).st_mode & 0o77 == 0 and os.stat(os.path.join(book.dir, kept["id"] + ".json")).st_mode & 0o77 == 0
    assert book.delete({"id": kept["id"]}) == {"deleted": kept["id"]} and len(book.saved()) == 1
    for wrong in ({"id": kept["id"]}, {"id": "../house"}, {}, {"id": ["x"]}):
        with pytest.raises((HouseError, ValueError)):
            book.delete(wrong)
    (tmp_path / "house.json").write_text("{broken")
    (tmp_path / "houses" / "odd.json").write_text("[]")
    assert book.current()["id"] == "example" and len(book.saved()) == 1


def test_the_check_estimates_again_and_renovates():
    house = ten_rooms()
    house["rooms"][0]["loss_w_k"] = 90.0
    assert HouseBook.check({"house": house})["house"]["rooms"][0]["loss_w_k"] == 90
    assert HouseBook.check({"house": house, "again": ["loss_w_k"]})["house"]["rooms"][0]["loss_w_k"] == ten_rooms()["rooms"][0]["loss_w_k"]
    assert HouseBook.check({"house": house, "insulation": 1})["facts"]["loss_w_k"] > 2 * H.facts(ten_rooms())["loss_w_k"]
    for wrong in ({"again": ["name"]}, {"again": "loss_w_k"}, {"insulation": 0}, {"type": "castle"}):
        with pytest.raises(ValueError):
            HouseBook.check({"house": house, **wrong})


def test_goals_follow_the_rooms_of_a_chosen_house(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "BOOK", HouseBook(str(tmp_path)))
    for name in ("GOALS", "CLOG"):
        monkeypatch.setattr(serve, name, str(tmp_path / name))
    monkeypatch.setattr(serve, "HOUSE", type("Off", (), {"running": staticmethod(lambda: False)}))
    before = serve.case_response(serve.read_case())
    assert before.get("house") is None
    serve.houses_post("use", {"house": ten_rooms()})
    after = serve.case_response(serve.read_case())
    assert {"Parlour": 21, "Diner": 20.5, "Front": 18.5, "Back": 19, "Studio": 20}.items() <= after["goals"]["setpoints"].items()
    assert len(after["house"]["rooms"]) == 10 and after["case"]["devices"]["blinds"]["zone"] in {r["id"] for r in after["house"]["rooms"]}
    with pytest.raises(ValueError):
        serve.houses_post("paint", {})
    # what this house can control is on in a replay, and off again for the next house
    on = lambda: {name for name, device in serve.read_case()["devices"].items() if device.get("enabled")}
    had = on()
    serve.houses_post("use", {"house": {**ten_rooms(), "devices": {"hot_water": True, "blinds": "Front"}}})
    assert on() == had | {"dhw", "blinds"} and serve.read_case()["devices"]["blinds"]["zone"] == "front"
    serve.houses_post("use", {"house": ten_rooms()})
    assert on() == had


# ------------------------------------------------------------------ the page
def test_a_connected_house_is_never_mixed_with_the_simulated_one():
    """The pages ask for /local/house/...: for a real house that has to go to /ha/house/..., or the page shows the
    rooms of the simulated house (the bug of 1.20.0)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is only needed for the inline UI checks")
    with open(os.path.join(ROOT, "bench", "app.html"), encoding="utf-8") as fh:
        page = fh.read()
    real = re.search(r'^  const REAL = (".*");$', page, re.M).group(1)
    assert 'CLOCK + (source === "ha" ? REAL : "")' in page
    script = f"""
const asked = [], window = {{ fetch: (u, o) => {{ asked.push([u, o]); }} }};
eval({real}.replace(/^<script>|<\\/script>$/g, ""));
window.fetch("/local/house/mpc.json?t=1", {{ cache: "no-store" }}); window.fetch("mpc.json"); window.fetch("/api/x/local/house/");
const seen = JSON.stringify(asked); if (seen !== '[["/ha/house/mpc.json?t=1",{{"cache":"no-store"}}],["mpc.json",null],["/api/x/local/house/",null]]') throw new Error(seen);
"""
    subprocess.run([node, "-e", script], check=True, timeout=30)
