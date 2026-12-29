"""The game: every mission can be won and is not won by accident, the simulator around it is the ordinary one, and the
progress is kept. Scripted players do what a person could do; their plans are in missions.json."""
import json
import os
import re
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import game, game_home, game_shop, game_ui, houses, local_house as L, replay as R  # noqa: E402

BOOK = game.load()
MISSIONS = [m for c in BOOK["chapters"] for m in c.get("missions", [])]
LANGS = {"nl", "en"}
WRITTEN = [m for m in MISSIONS if "made" not in m]            # the others are made on the spot: see chapter 8


@pytest.fixture(autouse=True, scope="module")
def dutch_clock():
    """On the clock the missions were weighed on, whatever the clock of this computer."""
    was = os.environ.get("TZ")
    os.environ["TZ"] = game.ZONE
    time.tzset()
    yield
    os.environ.pop("TZ") if was is None else os.environ.update(TZ=was)
    time.tzset()


# ------------------------------------------------------------------ the texts
def texts(node, where=""):
    """Every {nl, en} in the book."""
    if isinstance(node, dict):
        if set(node) & LANGS:
            yield where, node
        for key, value in node.items():
            yield from texts(value, f"{where}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from texts(value, f"{where}/{i}")


def test_every_text_is_there_in_both_languages():
    found = list(texts(BOOK))
    assert len(found) > 60
    for where, text in found:
        assert text.get("nl") and text.get("en"), where
        if isinstance(text["nl"], list):
            assert len(text["nl"]) == len(text["en"]) >= 1 and all(text["nl"] + text["en"]), where
            for nl, en in zip(text["nl"], text["en"]):
                assert max(len(nl), len(en)) <= 130, f"too long for a cat: {nl}"
                assert set(re.findall(r"{\w+}", nl)) == set(re.findall(r"{\w+}", en)), where


def test_the_cat_always_has_something_to_say():
    cat = BOOK["cat"]
    assert len(cat["end"]) == 4
    assert set(cat["service"]) == {"silent", "silentout", "cold", "high", "right", "none", "lying", "fault", "nothing", "cat", "sent", "called",
                                   "window", "valve", "lamp", "battery", "silly", "hands", "didbattery", "didwindow", "didmove", "didnothing",
                                   "saywindow", "sayvalve", "saylamp", "saybattery", "saydrift", "saynothing"}
    assert set(cat["shop"]) == {o["id"] for m in MISSIONS if "shop" in m for o in m["shop"]["offers"]} | {"fix", "loan", "back", "hum", "humtuna", "broke", "cold", "gain", "same"}
    assert set(cat["home"]) == {"making", "try", "trybad", "veto", "bet", "off", "win", "lose", "draw", "share"}
    for kind in ("plan", "run", "ai", "rules"):
        assert cat[kind][-1]["if"] == {} and all(line["if"] for line in cat[kind][:-1])
    assert all(line["mood"] in {"cold", "warm", "sleep", "smug", "angry", "grumpy", "happy"} for line in cat["run"])


# ------------------------------------------------------------------ the missions
def best():
    with open(game.BEST, encoding="utf-8") as fh:
        return json.load(fh)["missions"]


@pytest.mark.parametrize("one", WRITTEN, ids=lambda m: m["id"])
def test_a_mission_can_be_won_and_not_by_accident(one):
    got, kept = {}, best().get(one["id"], {})
    for name, values in {**one["players"], "nothing": {}}.items():
        if one.get("smart"):                                                                # minutes each: played by `python -m bench.game --record`
            assert kept[name]["values"] == game.check_values(one, values), "record the missions of HeatMind again"
            score = kept[name]["score"]
            got[name] = game.stars(one, score)
        else:
            score, got[name], _ = game.play(one, values, calls=one.get("calls", {}).get(name, ()))
        assert got[name] == 3 or game.hint(one, score) is not None                          # there is always a next step
    assert got["good"] == 3 and got["mistake"] <= 1 and got["nothing"] <= 1 and 1 <= got["careful"] <= 2, got


@pytest.mark.parametrize("one", [m for m in WRITTEN if not m.get("smart") and not set(m["controls"]) <= {"battery", "car_from", "car_kw"}], ids=lambda m: m["id"])          # those with a thermostat
def test_leaving_the_heating_off_never_wins(one):
    off = {**one, "controls": {**{k: c for k, c in one["controls"].items() if k == "battery"}, "night_k": {"min": 0, "max": 9, "step": 1, "start": 0}, "day_k": {"min": -9, "max": 0, "step": 1, "start": 0}}, "fixed": {}}
    score, stars, _ = game.play(off, {"day_k": -6})
    assert score["saved_pct"] > 10 and stars == 0


def test_watching_does_not_change_the_result():
    one = {**MISSIONS[0], "days": 1}
    seen, unseen = (game.play(one, one["players"]["good"], unseen=how)[0] for how in (False, True))
    assert seen == unseen


def test_the_house_without_a_player_is_the_ordinary_one():
    """The wish as the setpoint, all day: exactly the thermostat next to it."""
    one = {**MISSIONS[1], "days": 1}
    score, _, house = game.play(one, {"night_k": 0})
    assert score["cost"] == score["cost_ref"] and score["cold_h"] == score["cold_h_ref"] and score["owed"] == 0
    assert house.thermal.x["mpc"].tolist() == house.thermal.x["base"].tolist()
    assert isinstance(house, L.LocalHouse) and L.LocalHouse.plan is not game.GameHouse.plan


def test_values_are_checked():
    one = MISSIONS[1]
    assert game.check_values(one, {"night_k": 4})["night_k"] == 4 and game.check_values(one, {})["night_from"] == 23
    for bad in ({"night_k": 6}, {"night_k": True}, {"night_k": "3"}, {"night_from": 20}, [], {"other": 1}):
        with pytest.raises(game.GameError):
            game.check_values(one, bad)


def test_painted_hours():
    one = game.mission("2.1", BOOK)
    hours = [1] * 6 + [0] * 12 + [-1] * 6
    plan = game.check_values(one, {"hours": hours})
    assert [game.offset(plan, h) for h in (0, 5.75, 6, 18, 23.75)] == [1, 1, 0, -1, -1]
    assert game.offset(game.check_values(game.mission("2.3", BOOK), {"hours": hours, "early_k": 3, "late_k": 2}), 20) == -2
    for bad in ([0] * 23, [0] * 23 + [2], [0] * 23 + [True], [0] * 23 + ["1"], 3, None):
        with pytest.raises(game.GameError):
            game.check_values(one, {"hours": bad})


def test_the_day_of_chapter_2():
    """The prices of the day that is shown are those that are paid, and the house has nothing but its heat pump."""
    house = game.GameHouse(game.mission("2.3", BOOK))
    house.first = house.k = game.HISTORY
    assert min(house.day_prices()) == pytest.approx(.26, abs=.01) and max(house.day_prices()) == pytest.approx(1.09, abs=.01)
    assert not (house.house["pv_kwp"] or house.house["battery_kwh"] or house.house["car_kwh"])


def test_the_board_does_not_tell_what_the_plan_will_do():
    """The weather ahead is shown and is right; what the rooms will do is for the player to find out."""
    with game.R.sim_clock() as clk:
        house = game.GameHouse(MISSIONS[0])
        house.begin(clk)
        mpc = house.files()["mpc.json"]
        outside, zone = house.weather(), mpc["zones"][0]
        assert len(outside) == 24 * MISSIONS[0]["days"] + 1 and outside[0] == round(float(house.Y["t_out"][house.k]), 1)
        for room in mpc["zones"] + mpc["uncontrolled"]:
            assert room["T_plan"][0] is not None and set(room["T_plan"][4:]) == {None} == set(room["T_base"][4:])
            assert any(v is not None for v in room["T"])
        assert set(mpc["future"]["sup"][1:]) == {None} and mpc["future"]["P"][:game.DAY] == mpc["future"]["P"][game.DAY:2 * game.DAY]      # the heat pump as the day before
        assert zone["sp_plan"][0] == house.wish[0] - 5 and zone["sp_plan"][40] == house.wish[0]                # midnight and ten in the morning
        assert None not in mpc["future"]["price"] and None not in mpc["future"]["To"]


def test_the_page_knows_the_same_paces():
    with open(os.path.join(ROOT, "bench", "game.html"), encoding="utf-8") as fh:
        assert f"const TEMPO = {list(game.DAY_S)};" in fh.read()


def test_the_battery_does_as_it_is_told():
    """One rule per part of the day, next to the same house without a battery; the board shows where the rules lead and later what they did."""
    one = game.mission("3.1", BOOK)
    for bad in (["use"] * 3, ["use"] * 3 + ["eat"], "use", None, [0, 1, 2, 3]):
        with pytest.raises(game.GameError):
            game.check_values(one, {"battery": bad})
    orders = ["charge", "wait", "sell", "use"]
    assert [game.rule({"battery": orders}, h) for h in (0, 5.75, 6, 11, 16.75, 17, 23)] == ["charge", "charge", "wait", "sell", "sell", "use", "use"]
    with game.R.sim_clock() as clk:
        house = game.GameHouse(one)
        house.begin(clk)
        house.values = game.check_values(one, {"battery": orders})
        house.plan()
        ahead = house.files()["mpc.json"]["battery"]["plan"]["soc_kwh"]
        assert len(ahead) == 48 == len(house.sun())
        while not house.done:
            house.record()
            house.quarter(clk)
        col = {k: [r[i] for r in house.rows] for i, k in enumerate(house.ROWS)}
        done = house.review()["doc"]["battery"]["plan"]
    soc = col["soc"]
    assert soc[23] == 100 and soc[24:44] == [100] * 20 and soc[67] == pytest.approx(10, abs=.1)                 # full, held, empty
    assert max(abs(a - b) for a, b in zip(ahead[:17], done["soc_kwh"])) < .3                                     # the forecast came true
    assert done["soc_kwh"][-1] == pytest.approx(soc[-1] * house.mpc.bat_kwh / 100, abs=.01)
    assert house.base.bat_w == 0 and house.score()["cost_ref"] == round(house.base.cost, 3) and house.score()["sold_kwh"] > 3
    assert L.Meter(house.house).battery(-500) == -500                                                             # the simulator's own meter has no rules


def test_the_page_knows_the_same_battery_rules():
    with open(os.path.join(ROOT, "bench", "game.html"), encoding="utf-8") as fh:
        assert f"const PARTS = {list(game.PARTS)}, RULES = {json.dumps(game.RULES)};" in fh.read()


def test_the_plan_of_a_day():
    plan = {"night_k": 3, "night_from": 23, "night_to": 5, "away_from": 9, "away_to": 13, "day_k": 1}
    assert [game.offset(plan, h) for h in (22.75, 23, 0, 4.75, 5, 9, 12.75, 13)] == [1, -3, -3, -3, 1, -3, -3, 1]
    assert game.offset({"night_k": 0, "night_from": 23, "night_to": 5, "away_to": 13}, 2) == 0


# ------------------------------------------------------------------ the tab
def until(what, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = what()
        if found:
            return found
        time.sleep(.05)
    raise AssertionError("waited too long")


def test_playing_through_the_server(tmp_path):
    """Start, set, run and finish; the attempt counts once, opens the next mission and gives its view."""
    it = game_ui.GameRunner(str(tmp_path), dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT])))
    first = MISSIONS[0]["id"]
    try:
        assert it.open_missions() == [first] and it.views() == ["huis"] and it.status() == {"state": "empty"}
        with pytest.raises(game.GameError, match="locked"):
            it.command("start", {"mission": MISSIONS[1]["id"]})
        with pytest.raises(game.GameError, match="no mission"):
            it.command("speed", {"x": 3600})
        it.command("start", {"mission": first, "lang": "nl"})
        until(lambda: it.status().get("state") == "ready")
        assert all(os.path.isfile(it.file(name)) for name in game_ui.FILES if name != "review.json") and it.file("status.json") is None
        it.command("set", {"values": {"night_to": 99}})
        until(lambda: it.status().get("error"))
        it.command("set", {"values": MISSIONS[0]["players"]["good"]})
        for bad in (True, -1, 1e9, "fast"):
            with pytest.raises(game.GameError):
                it.command("speed", {"x": bad})
        it.command("speed", {"x": game.SPEEDS[-1]})
        until(lambda: it.status().get("rows"))
        it.command("speed", {"x": 0})
        until(lambda: it.status()["state"] == "paused")
        it.command("speed", {"x": game.SPEEDS[-1]})
        done = until(lambda: (s := it.status())["state"] == "done" and s)
        assert done["stars"] == 3 and len(done["rows"]) == MISSIONS[0]["days"] * game.DAY and len(done["rows"][0]) == len(done["keys"])
        with open(it.file("review.json"), encoding="utf-8") as fh:                          # to look back through the house: all of it measured
            kept = json.load(fh)
        assert kept["attempt"] == done["attempt"] and [w["from"] for w in kept["windows"]] == [0]
        doc = kept["windows"][0]["doc"]
        hours = 24 * MISSIONS[0]["days"]
        assert doc["t_past0"] == done["begin"] and doc["t_now"] == done["begin"] + 12 * 3600 and doc["future"] == {} and doc["window"] == {"t0": done["begin"], "hours": hours, "measured": True}
        coldest = [min(z["T"][i] - done["wish"] for z in doc["zones"]) for i in (30, 150)]
        assert None not in doc["zones"][0]["T"] + doc["past"]["To"] + doc["past"]["P"][:-1] and len(doc["past"]["P"]) == 4 * hours + 1 and len(set(coldest)) == 2
        it.status()
        assert it.progress()["missions"][first] == {"stars": 3, "score": done["score"], "values": done["values"], "attempts": 1}
        assert it.open_missions() == [m["id"] for m in MISSIONS[:2]] and it.views() == ["huis", MISSIONS[0]["reward"]]
    finally:
        it.stop()
    again = game_ui.GameRunner(str(tmp_path))
    assert again.progress()["missions"][first]["stars"] == 3
    worse = {"mission": first, "attempt": 2, "stars": 1, "score": {"saved_pct": 1}, "values": {}}
    again._count(worse)
    assert again.progress()["missions"][first]["stars"] == 3 and again.progress()["missions"][first]["attempts"] == 2
    again.command("forget", {})
    assert again.open_missions() == [first]


def test_the_same_plan_in_another_house(tmp_path):
    """Mission 2.2 ends with the apartment next to it; the result of the house itself stays what it is."""
    one = game.mission("2.2", BOOK)
    (tmp_path / "game.json").write_text(json.dumps({"attempts": 5, "missions": {m["id"]: {"stars": 1, "attempts": 1} for m in MISSIONS if m["id"] < "2.2"}}))
    it = game_ui.GameRunner(str(tmp_path), dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT])))
    try:
        it.command("start", {"mission": "2.2", "lang": "en"})
        assert len(until(lambda: it.status().get("prices"))) == 24
        it.command("set", {"values": one["players"]["good"]})
        it.command("speed", {"x": game.SPEEDS[-1]})
        done = until(lambda: (s := it.status())["state"] in ("done", "failed") and s, 90)
        assert done["state"] == "done" and done["stars"] == 3 and done["score"]["cold_h"] <= 1 and done["other"]["cold_h"] > 5 and done["other"]["saved_pct"] < 3
        it.command("start", {"mission": "1.1", "lang": "en"})                               # and another house can follow
        assert until(lambda: (s := it.status()).get("mission") == "1.1" and s)["other"] is None
    finally:
        it.stop()


def test_damaged_progress_is_a_new_player(tmp_path):
    for text in ("", "[]", "{", '{"missions": 3, "attempts": 1}', '{"missions": {"1.1": {"stars": 9}}, "attempts": 1}'):
        (tmp_path / "game.json").write_text(text)
        assert game_ui.GameRunner(str(tmp_path)).progress()["missions"] == {}


def test_the_book_is_valid_and_unique():
    ids = [m["id"] for m in MISSIONS]
    assert len(ids) == len(set(ids)) >= 3 and [c["id"] for c in BOOK["chapters"]] == list(range(1, 9))
    for one in MISSIONS:
        assert len(one["limits"]) == 3 and one["hints"][-1]["if"] == {}
        for values in one["players"].values():
            if "shop" in one:                                    # a plan is what to buy in which year; whether there is money shows when it is played
                assert all(1 <= int(y) <= one["shop"]["years"] for y in values) and {w for x in values.values() for w in x} <= {o["id"] for o in one["shop"]["offers"]} | {"fix:" + m["what"] for m in one["shop"].get("mishaps", [])}
            elif "quest" in one:                                 # which ideas to try and to bet on
                assert set(values) <= {"try", "bet"}
            else:
                game.check_values(one, values)
    json.dumps(BOOK, allow_nan=False)
    assert R.BENCH_DATA in game.MISSIONS


def test_the_car_and_the_fuse():
    """The car charges when and as fast as it is told; too much at once ends the attempt; a car that is not full does not make a cheap bill."""
    one = game.mission("4.2", BOOK)
    plan = game.check_values(one, {"car_from": 24.5, "car_kw": 7})
    assert [game.charging(plan, h) for h in (18, 0.25, 0.5, 7.75, 8)] == [0, 0, 7000, 7000, 0]
    score, stars, house = game.play(one, one["players"]["mistake"])
    grid = [r[house.ROWS.index("grid")] for r in house.rows]
    assert house.fuse_kw == pytest.approx(17.25) and score["blown"] == 1 and stars == 0
    assert max(grid[:house.blown]) <= 17250 < grid[house.blown] and len(house.rows) < one["days"] * game.DAY and house.done
    assert all(r[house.ROWS.index("car")] == 0 for r in house.rows[house.blown + 1:])
    car = game.mission("4.1", BOOK)
    late, _, house = game.play(car, car["players"]["mistake"])
    good, _, _ = game.play(car, car["players"]["good"])
    assert late["short_kwh"] > 10 and good["short_kwh"] == 0 and late["saved_eur"] < good["saved_eur"]
    assert not house.house["battery_kwh"] and "ev" in house.ROWS


def test_looking_back_works_when_the_fuse_ended_it():
    one = game.mission("4.2", BOOK)
    _, _, house = game.play(one, one["players"]["mistake"])
    view = house.review()
    assert view["from"] == 0 and view["doc"]["n_past"] == len(house.rows) + 1 == len(view["doc"]["past"]["P"])
    assert view["doc"]["window"]["hours"] == 72 and len(view["doc"]["energy"]["hist"]["grid"]) == len(house.rows)       # the hours after it stay empty


def test_the_view_of_the_energy_has_its_numbers():
    """Where the heat of the rooms comes from, now and when looking back."""
    one = {**game.mission("4.1", BOOK), "days": 2}
    _, _, house = game.play(one, one["players"]["good"], unseen=False)
    now, then = ({n["name"]: n["inputs"] for n in doc["network"]["nodes"] if "inputs" in n} for doc in (house.files()["mpc.json"], house.review()["doc"]))
    assert len(now) > 3 and all("ventilatie" in v for v in now.values()) and then.keys() == now.keys() and then != now


def test_heatmind_still_plays_as_it_was_kept():
    """The first of the three days of 5.2, planned for real. When this fails HeatMind steers differently: `python -m bench.game --record`."""
    one, kept, profile = game.mission("5.2", BOOK), best()["5.2"]["good"], "select.mpc_heating_profiel"
    with game.R.sim_clock() as clk:
        house = game.GameHouse(one)
        house.unseen = True
        house.begin(clk)
        house.values = game.check_values(one, one["players"]["good"])
        house.plan()
        while len(house.rows) < game.DAY:
            house.record()
            house.quarter(clk)
            assert len(house.rows) == game.DAY or house.controls[profile][0] == "Comfort"
    assert house.controls[profile][0] == "Goedkoop"                                                                 # at midnight the next guests are told
    now, was = house.guests(), kept["guests"][0]
    assert now[0]["over"] and now[0]["happy"] and not any(g["over"] for g in now[1:])
    assert now[0]["coldest"] == pytest.approx(was["coldest"], abs=.03) and now[0]["saved_eur"] == pytest.approx(was["saved_eur"], abs=.05)
    assert max(abs(r[4] - r[5]) for r in house.rows) > 500 and max(abs(r[3]) for r in house.rows) < .5             # it shifts, the neighbours do not


def test_heatmind_fills_the_car_as_far_as_it_is_told():
    one = {**game.mission("5.1", BOOK), "days": 1}
    _, _, house = game.play(one, {**one["players"]["good"], "car_pct": 75})
    col = {k: [r[i] for r in house.rows] for i, k in enumerate(house.ROWS)}
    before, charged = col["ev"][7 * 4 + 2], [h for h, w in zip(col["hour"], col["car"]) if w > 100]
    assert 74.5 <= before <= 79 and charged and not set(charged) & {18, 19, 20}                              # one quarter at 11 kW is 3.7 %; not in the dear evening, as next door
    assert max(col["bat"]) > 300 and min(col["bat"]) < -300


def test_nobody_feels_the_cold_while_everybody_is_away():
    house = game.GameHouse(game.mission("5.3", BOOK))
    house.first, seen = game.HISTORY, []
    for quarter in (7 * 4 + 3, 8 * 4, 40 * 4, 63 * 4 + 3, 64 * 4):
        house.k = house.first + quarter + 1
        seen.append(house.somebody(time.struct_time((2026, 1, 1, 10, 0, 0, 0, 1, 0))))
    assert seen == [True, False, False, False, True]


def test_choices_are_checked():
    one = game.mission("5.2", BOOK)
    assert game.check_values(one, {"profile_2": "Goedkoop"}) == {"profile_1": "Balans", "profile_2": "Goedkoop", "profile_3": "Balans",
                                                                      "run_boiler_1": 5, "run_boiler_2": 5, "run_boiler_3": 5, "run_dish": "auto", "run_wash": "auto"}
    for bad in ("Warm", 1, None, ["Balans"]):
        with pytest.raises(game.GameError):
            game.check_values(one, {"profile_1": bad})


def test_the_board_shows_the_whole_mission():
    """What was lived grows from left to right over a window that stays where it is; weather, price and sun are there to the end."""
    one = game.mission("4.2", BOOK)
    with game.R.sim_clock() as clk:
        house = game.GameHouse(one)
        house.begin(clk)
        house.values = game.check_values(one, one["players"]["good"])
        house.plan()
        for lived in (0, 90):
            while len(house.rows) < lived:
                house.record()
                house.quarter(clk)
            doc, rest = house.files()["mpc.json"], 3 * game.DAY - lived
            begin = house.start + house.first * game.STEP_S
            assert doc["window"] == {"t0": begin, "hours": 72, "measured": False} and doc["t_past0"] == begin and doc["t_now"] == begin + lived * game.STEP_S
            assert {len(v) for v in doc["past"].values()} == {lived + 1} == {len(z["T"]) for z in doc["zones"] + doc["uncontrolled"]} == {doc["n_past"]}
            assert {len(v) for v in doc["future"].values() if isinstance(v, list)} == {rest} and None not in doc["future"]["price"] + doc["future"]["pv"] + doc["future"]["P"]
            assert set(doc["zones"][0]["T_plan"][1:]) == {None} and None not in doc["zones"][0]["sp_plan"]
            assert doc["battery"]["plan_t0"] + 3600 * len(doc["battery"]["plan"]["grid_w"]) == begin + 72 * 3600
            assert doc["past"]["P"][:lived] == [r[house.ROWS.index("hp")] for r in house.rows]


# ------------------------------------------------------------------ chapter 5: machines that HeatMind does not start
def test_the_kitchen_group_and_the_order_of_things():
    one = {**game.mission("5.1", BOOK), "smart": False, "days": 2, "fixed": {}}
    good = {k: v for k, v in one["players"]["good"].items() if k.startswith("run_")}
    house = game.GameHouse(one)
    house.first, house.values = house.k, game.check_values(one, good)
    assert house.housework() == {"late": 0, "tripped": 0}
    ids, mine, theirs = house.machines(house.k + 4 * 4)                                                                # 4:00: only the hot water, a little more because it waits until 7:00
    assert ids == ["boiler"] and mine == pytest.approx(3000) and theirs == 0
    assert house.machines(house.k + 13 * 4)[0] == ["dry"] and house.machines(house.k + 17 * 4)[2] > 3500               # next door everything in the evening
    warm, cold = (game.spread(one["chores"][3], h) for h in (4, 12))
    assert warm == pytest.approx(9) and cold == pytest.approx(9 * 1.32)
    for change, late in (({"run_dry": 12}, 2), ({"run_dish": 6}, 2), ({"run_wash": 21, "run_dry": 21}, 2 + 2)):
        house.values = game.check_values(one, {**good, **change})
        assert house.housework()["late"] == late, change
    house.values = game.check_values(one, {**good, "run_boiler": 2})
    on = house.machines(house.k + 2 * 4)[0]
    assert sorted(on) == ["boiler", "dish"] and sum(c["kw"] for c in one["chores"] if c["id"] in on) > one["group_kw"]


def test_a_group_that_trips_ends_the_attempt():
    one = {**game.mission("5.2", BOOK), "smart": False, "days": 1}
    one["guests"] = one["guests"][:1]
    score, stars, house = game.play(one, {"run_boiler_1": 3})
    assert score["blown"] == score["tripped"] == 1 and stars == 0 and house.blown == 14 and len(house.rows) == 16      # the dishes start at 3:30 by themselves
    score, _, house = game.play(one, {"run_boiler_1": 6})
    price = house.Y["price"][house.first:]
    euro = lambda c, h: sum(price[int((h + q / 4) * 4)] for q in range(int(c["h"] * 4))) / 4 / c["h"] * game.spread(c, h)
    ones = [house.chore_on(c, 0) for c in house.chores]
    assert score["shifted_eur"] == pytest.approx(sum(euro(c, c["usual"]) - euro(c, house.start_of(c, 0)) for c in ones), abs=.006)
    assert not score["blown"] and house.guests()[0]["wait_h"] == 1 and not house.guests()[0]["happy"]                  # the bath is ready at 9:00


def test_they_come_home_early():
    one = {**game.mission("5.3", BOOK), "smart": False, "days": 1, "gone": [2, 20], "surprise": {"at": 10, "back": 12}, "controls": {}, "fixed": {}}
    _, _, house = game.play(one, {})
    home = [r[1] for r in house.rows]
    assert house.gone == [2, 12] and house.mission["gone"] == [2, 20] and not any(home[7 * 4:12 * 4]) and all(home[12 * 4:20 * 4])


# ------------------------------------------------------------------ chapter 6: things that break
FAULTY = [m for m in MISSIONS if m.get("faults")]


@pytest.mark.parametrize("one, turn", [(m, t) for m in FAULTY for t in range(1, max(len(f["what"]) for f in m["faults"] if isinstance(f["what"], list)))], ids=lambda v: v if isinstance(v, int) else v["id"])
def test_every_room_that_may_break_can_be_won(one, turn):
    """What breaks is in another room every attempt; the first of them is played above."""
    _, stars, house = game.play(one, {}, calls=one["calls"]["good"], turn=turn)
    assert stars == 3 and house.faults[-1]["what"] == one["faults"][-1]["what"][turn]


def test_a_thermostat_that_lies_makes_its_room_cold():
    """It shows the wish; the room is as much colder as it reads too high. The neighbours have no such trouble."""
    one = game.mission("6.2", BOOK)
    one = {**one, "days": 1, "faults": one["faults"][:1]}
    _, _, house = game.play(one, {}, turn=1)
    assert house.faults[0]["what"] == "study_in_the_attic" and house.news == [["cold", 2]]
    room = "Study in the attic"
    at = list(house.thermal.zone_names).index(room)
    wish = house.wish[at]
    evening = [(t["mpc"][room], t["base"][room], house.told[house.first + i]["study_in_the_attic"]) for i, t in enumerate(house.temps) if 72 <= i < 88]
    for true, next_door, says in evening:
        assert says == pytest.approx(wish, abs=.4) and true == pytest.approx(says - 2.5, abs=.01) and next_door == pytest.approx(wish, abs=.4)


def alone(kind, what, **more):
    """One day in which only this goes wrong, from 8:00."""
    return {**game.mission("6.1", BOOK), "days": 1, "faults": [{"what": what, "kind": kind, "from": 8, **more}]}


@pytest.mark.parametrize("kind, more, cure", [("window", {"k": 60}, "window"), ("valve", {}, None), ("lamp", {"k": 3, "lit": [17, 22.5]}, "move"), ("battery", {"dies": 6}, "battery")])
def test_every_culprit_leaves_its_own_trail(kind, more, cure):
    """What the sensor says tells them apart; the cat and the witness name it, and only the right hand mends it."""
    room, slug = "Study in the attic", "study_in_the_attic"
    calls = [[18, "ask", slug], [18, "cat", slug], [19.5, "fix" if cure is None else cure, slug]]
    score, _, house = game.play(alone(kind, slug, **more), {}, calls=calls)
    told = [house.told[house.first + i][slug] for i in range(80)]
    true = [t["mpc"][room] for t in house.temps]
    quiet = [v is None for v in told[32:]]
    assert any(quiet) == (kind == "battery") and (kind != "battery" or not all(quiet[:20]))                            # it blinks before it stays away
    if kind in ("window", "valve"):
        assert all(abs(a - b) < .01 for a, b in zip(told[33:], true[33:])) and min(true) < (19 if kind == "window" else 17.5)
    if kind == "lamp":
        assert told[70] - true[70] > 2.5 and abs(told[60] - true[60]) < .3
    assert [t["says"] for t in house.talks] == [kind] and house.reports[0]["verdict"] == kind and house.reports[0]["at"] == 19
    assert not score["broken"] and house.faults[0]["fixed"] == (20.5 if cure is None else 20)
    assert score["repair_eur"] == {None: 120, "battery": 3}.get(cure, 0)
    assert all(abs(t["base"][room] - house.wish[list(house.thermal.zone_names).index(room)]) < .5 for t in house.temps[28:])      # next door nothing is wrong


def test_your_own_hands():
    """One thing at a time, not at night; the wrong thing costs time only. A second room in the same visit costs less."""
    one = alone("window", "bathroom", k=60)
    score, _, house = game.play(one, {}, calls=[[9, "battery", "bathroom"], [9, "window", "bathroom"], [10, "ask", "bathroom"], [15, "ask", "bathroom"], [23.25, "move", "kitchen"]])
    assert [(j["at"], j["do"], j["found"]) for j in house.jobs] == [(9.5, "battery", "nothing"), (10, "window", "fixed")]
    assert house.asked[0]["at"] == 31.5 and score["repair_eur"] == 3 and [t["says"] for t in house.talks] == ["nothing", "nothing"]
    score, _, house = game.play({**one, "faults": [*one["faults"], {"what": "kitchen", "kind": "valve", "from": 8}]}, {}, calls=[[9, "fix", "kitchen", "now"], [9, "fix", "bathroom", "now"]])
    assert [(v["eur"], v["found"]) for v in house.visits] == [(120, "fault"), (40, "silly")] and score["repair_eur"] == 160 and score["wrong"] == 1
    fresh = game.GameHouse(one)
    fresh.first, fresh.seen = fresh.k, {"kitchen": 20.0, "outside": 1.0}
    for bad in (("window", "outside"), ("move", "garage"), ("ask", "outside"), ("ask", "kitchen")):                      # it is midnight: everybody is asleep
        with pytest.raises(game.GameError):
            fresh.call_for(*bad)


def test_the_board_shows_what_the_sensors_say_and_afterwards_the_truth():
    one = {**game.mission("6.1", BOOK), "days": 1}
    _, _, house = game.play(one, {}, unseen=False)
    now, then = ({z["name"]: z["T"] for z in doc["zones"]} for doc in (house.files()["mpc.json"], house.review()["doc"]))
    assert now["Second bedroom"][-1] is None and then["Second bedroom"][-1] < 18.2 and None not in then["Second bedroom"]
    assert now["Second bedroom"][20] is not None and now["Kitchen"][-1] == pytest.approx(then["Kitchen"][-1], abs=.01) and len(house.service()["told"]["kitchen"]) == 97
    assert house.seen["outside"] is None and house.service()["faults"] and [n[:2] for n in house.news][:2] == [["silent", "outside"], ["silent", "second_bedroom"]]


def test_calling_somebody():
    """The cat walks for free and tells what he feels; a mechanic costs money, also when there is nothing to mend; the cat himself is a fault too."""
    one = {**game.mission("6.3", BOOK), "days": 1}
    _, _, house = game.play(one, {}, calls=[[16, "cat", "kitchen"], [18, "cat", "living_room"], [20, "fix", "living_room", "now"], [22, "fix", "outside", "morning"]])
    assert [(r["what"], r["verdict"]) for r in house.reports] == [("kitchen", "right"), ("living_room", "lying")]
    assert [(v["what"], v["found"], v["eur"]) for v in house.visits] == [("living_room", "cat", 190)]
    assert house.score()["repair_eur"] == 285 and house.score()["wrong"] == 1 and house.asked[0]["at"] == 33            # the visit of tomorrow is paid already
    _, _, house = game.play({**one, "days": 1}, {}, calls=[[1, "cat", "bathroom"]])
    living = [t["mpc"]["Living room"] for t in house.temps]
    assert min(living[60:]) > 20.4                                                                                    # nobody lies against it any more
    fresh = game.GameHouse(one)
    fresh.first = fresh.k
    fresh.seen = {"kitchen": 20.0, "outside": 1.0}
    for bad in (("cat", "outside"), ("cat", "garage"), ("fix", "kitchen", "never"), ("fix", "garage"), ("dog", "kitchen"), (None, None)):
        with pytest.raises(game.GameError):
            fresh.call_for(*bad)
    fresh.call_for("fix", "kitchen")
    with pytest.raises(game.GameError, match="already"):
        fresh.call_for("fix", "kitchen", "morning")
    with pytest.raises(game.GameError, match="nobody"):
        game.GameHouse(MISSIONS[0]).call_for("cat", "kitchen")


def test_the_game_stops_when_something_happens(tmp_path):
    it = game_ui.GameRunner(str(tmp_path), dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT])))
    (tmp_path / "game.json").write_text(json.dumps({"attempts": 4, "missions": {m["id"]: {"stars": 1, "attempts": 1} for m in MISSIONS if m["id"] < "6.1"}}))
    try:
        it.command("start", {"mission": "6.1", "lang": "en"})
        until(lambda: it.status().get("state") == "ready")
        it.command("set", {"values": {}})
        hours = []
        for _ in range(2):
            it.command("speed", {"x": game.SPEEDS[-1]})
            until(lambda: it.status()["state"] == "running")
            stopped = until(lambda: (s := it.status())["state"] == "paused" and s)
            hours.append(stopped["service"]["hours"])
        assert hours == [7, 9] and stopped["outside"] is None and stopped["service"]["faults"] is None
        silent = [s["id"] for s in stopped["service"]["sensors"] if s["says"] is None]
        assert len(silent) == 2 and "outside" in silent
        it.command("call", {"do": "fix", "what": silent[0], "when": "now"})
        assert until(lambda: it.status()["service"]["asked"])[0]["eur"] == 120
        it.command("call", {"do": "ask", "what": silent[0]})
        assert until(lambda: it.status()["service"]["talks"])[0]["says"] == "battery"
        it.command("call", {"do": "fix", "what": "garage"})
        assert "no such sensor" in until(lambda: it.status().get("error"))
    finally:
        it.stop()


# ------------------------------------------------------------------ the shop (chapter 7)
@pytest.fixture
def quick_years(monkeypatch):
    """Years without a house: every purchase saves a round amount, and a broken heat pump leaves the house cold."""
    saves = {"walls": 250, "panels": 400, "floor": 30, "glass": 190, "vent": 180, "battery": 10}

    def season(one, owned, broken, month, clk, lang="en", picture=False):
        on = [w for w in owned if not (w == "panels" and "inverter" in broken)]
        return {"month": month, "cost": (2500 - sum(saves[w] for w in on)) / 4, "kg": 500.0, "cold_h": 300.0 if "pump" in broken else 0.0, "kwh": 0.0}
    monkeypatch.setattr(game_shop, "kept_season", season)


def test_the_purse(quick_years):
    shop = game_shop.Shop(game.mission("7.3", BOOK))
    shop.begin(None)
    with pytest.raises(game.GameError):
        shop.order("panels")                                    # 4500, and there is 1500
    with pytest.raises(game.GameError):
        shop.order("fix:pump")                                  # nothing is broken yet
    with pytest.raises(game.GameError):
        shop.order("a yacht")
    shop.order("walls"); shop.order("tuna"); shop.order("tuna")  # in, and back on the shelf
    assert shop.basket == ["walls"] and shop.left() == 700 and shop.money == 1500
    shop.go(None)
    assert shop.owned == {"walls": 1} and shop.money == 700 + 1000 + 250 and shop.year == 2
    with pytest.raises(game.GameError):
        shop.order("walls")
    shop.go(None)
    assert shop.money == pytest.approx(1950 + 1000 + 250 * 1.03)     # power got dearer, so the walls save more
    assert shop.ledger[-1]["ahead"] == round(shop.money + 800 * (1 - 2 / 50) - 3500)


def test_things_break_and_a_loan_costs_interest(quick_years):
    one = game.mission("7.3", BOOK)
    shop = game_shop.Shop({**one, "shop": {**one["shop"], "money": 0, "allowance": 0}})
    shop.begin(None)
    for _ in range(3):
        assert not shop.broken
        shop.go(None)
    assert shop.broken == {"pump": 1500}
    shop.go(None)
    assert shop.ledger[-1]["cold_h"] == 1200 and shop.broken                       # nobody called the mechanic
    shop.order("fix:pump")
    with pytest.raises(game.GameError):
        shop.order("tuna")                                                       # not on credit
    shop.go(None)
    assert not shop.broken and shop.money == -1500 * 1.08 and shop.score()["debt_eur"] == 1500
    shop.go(None)
    assert not shop.broken                                                       # no panels, so no inverter that can break
    assert shop.ledger[-1]["interest"] == round(1500 * 1.08 * .08)


def test_a_purchase_does_not_pay_for_a_repair_on_credit(quick_years):
    one = game.mission("7.3", BOOK)
    shop = game_shop.Shop({**one, "shop": {**one["shop"], "money": 1000, "allowance": 0}})
    shop.begin(None)
    for _ in range(3):
        shop.go(None)
    shop.order("walls")
    with pytest.raises(game.GameError):
        shop.order("fix:pump")


def test_the_cat_hears_it_coming_and_tells_it_for_tuna(quick_years):
    shop = game_shop.Shop(game.mission("7.3", BOOK))
    shop.begin(None)
    assert shop.status()["hum"] is None
    shop.go(None)
    assert shop.status()["hum"] == {"what": None, "eur": None}
    shop.order("tuna")
    shop.go(None)
    assert shop.status()["hum"] == {"what": "pump", "eur": 1500}
    shop.order("tuna")                                                           # she eats it again next year
    shop.go(None)
    assert shop.status()["hum"] is None and shop.broken


def test_panels_without_an_inverter_give_nothing():
    std = houses.normalize(next(h for h in houses.standard("en") if h["id"] == "terraced"))
    bare = {**std, "pv_kwp": 0, "battery_kwh": 0, "battery_kw": 0}
    assert game_shop.equip(bare, ["panels"])["pv_kwp"] == 4.3 and game_shop.equip(bare, ["panels"], {"inverter"})["pv_kwp"] == 0
    loss = lambda h: sum(r["loss_w_k"] for r in h["rooms"])
    assert loss(game_shop.equip(bare, ["walls"])) == pytest.approx(.75 * loss(bare), rel=.01) and loss(bare) == loss(std)      # and the house in the shop window stays as it was


def test_the_year_of_the_grid_is_near_the_real_one():
    mean = np.mean([game_shop.gram(m, h) for m, _ in game_shop.SEASONS for h in range(24)])
    assert 265 < mean < 285                                                      # 274 g/kWh in 2025, says Electricity Maps
    assert game_shop.gram(7, 13) == 92 and game_shop.gram(1, 17) == 371


def test_shopping_through_the_server(tmp_path, monkeypatch):
    """The commands of the page: buy, let the year pass, and every season of it is there to look at."""
    played = []
    real = game_shop.season
    monkeypatch.setattr(game_shop, "KEPT", {})
    monkeypatch.setattr(game_shop, "season", lambda *a, **k: played.append(a[3]) or real(*a, **k))
    book = json.loads(json.dumps(BOOK))
    lines = iter([{"cmd": "start", "mission": "7.1", "attempt": 4}, {"cmd": "set", "values": {}}, {"cmd": "call", "do": "buy", "what": "vent"}, {"cmd": "call", "do": "buy", "what": "glass"}, {"cmd": "call", "do": "year"}])
    game.serve(str(tmp_path), "nl", stdin=(json.dumps(x) + "\n" for x in lines), book=book)
    now, kept = (json.loads((tmp_path / n).read_text(encoding="utf-8")) for n in ("status.json", "review.json"))
    assert now["state"] == "done" and now["stars"] >= 1 and now["shop"]["owned"] == {"vent": 1} and played == [1, 4, 7, 10] * 2      # glass did not fit
    assert kept["attempt"] == 4 and [s["month"] for s in kept["seasons"]] == [1, 4, 7, 10]
    for s in kept["seasons"]:
        assert len(s["rows"]) == 192 and len(s["weather"]) == 49 and s["sun"] is None and len(s["gram"]) == 24 and s["doc"]["past"]


def test_the_shop_names_its_sources():
    for one in (m for m in MISSIONS if "shop" in m):
        for o in one["shop"]["offers"]:
            assert o.get("yearly") or o["source"]["url"].startswith("https://") and "2026" in o["source"]["name"]


# ------------------------------------------------------------------ your own house (chapter 8)
STANDARD = {h["id"]: h for h in houses.standard("en")}


def composed(name, setup=None, own=None, attempt=0, now=None):
    with R.sim_clock() as clk:
        return game_home.compose(game.mission(name, BOOK), setup, own, "en", clk, attempt, now)


def test_the_week_is_the_same_for_everybody():
    twists = game.mission("8.2", BOOK)["twists"]
    at = lambda *day: time.mktime((*day, 12, 0, 0, 0, 0, -1))
    assert game_home.week_of(at(2026, 12, 29)) == (2026, 53) and game_home.week_of(at(2027, 1, 3)) == (2026, 53) and game_home.week_of(at(2027, 1, 4)) == (2027, 1)
    weeks = [game_home.setup_of_week(2027, w, twists) for w in range(1, 53)]
    assert weeks == [game_home.setup_of_week(2027, w, twists) for w in range(1, 53)]
    assert all(a["twists"] != b["twists"] for a, b in zip(weeks, weeks[1:])) and len({w["house"] for w in weeks}) == 4 and {t for w in weeks for t in w["twists"]} == set(twists)
    for week in weeks:
        assert game_home.check_setup(week, twists) == week


def test_every_hint_is_about_something_that_is_counted():
    known = {"cold_h", "saved_pct", "saved_eur", "coldest", "sold_kwh", "short_kwh", "peak_kw", "blown", "happy", "late", "shifted_eur", "repair_eur", "broken", "wrong", "kg_less", "ahead_eur", "debt_eur", "on", "first", "right", "owned", "guest_1", "guest_2", "guest_3", "tripped", "spent_eur", "dear_pct"}
    for one in MISSIONS:
        for hint in one["hints"]:
            assert all(key.endswith(("_min", "_max")) and key[:-4] in known for key in hint["if"]), (one["id"], hint["if"])


def test_a_house_of_your_own_choice():
    twists = game.mission("8.3", BOOK)["twists"]
    assert game_home.check_setup(None, twists) == {"house": "mine", "month": 1, "spell": "none", "twists": []}
    for bad in ({"house": "castle"}, {"month": 13}, {"month": True}, {"month": "1"}, {"spell": "rain"}, {"twists": ["x"]}, {"twists": "work"}, {"twists": ["work", "work"]}, {"twists": [["work"]]}):
        with pytest.raises(game.GameError):
            game_home.check_setup(bad, twists)


@pytest.mark.parametrize("setup", [{"house": "terraced", "month": 1, "spell": "cold", "twists": ["work", "strike"]}, {"house": "apartment", "month": 7, "spell": "heat", "twists": ["pump"]},
                                   {"house": "semi", "month": 11, "spell": "none", "twists": ["sale"]}], ids=lambda s: s["house"])
def test_what_the_cat_did_wins_and_nothing_does_not(setup):
    one = composed("8.3", setup)
    cat = one["shown"]["cat"]
    score, stars, house = game.play(one, {k: v for k, v in cat["values"].items() if k in one["controls"]})
    assert stars == 3 and score["saved_eur"] == cat["saved_eur"] and score["cold_h"] == cat["cold_h"]
    lazy, none, _ = game.play(one, {})
    assert game.hint(one, lazy) is not None and game.hint(one, score) is not None
    assert none <= 2 or cat["saved_eur"] <= .05, (none, lazy)                                  # in some houses there is nothing to win, and that is the answer
    assert set(one["shown"]) >= {"limits", "controls", "setup", "cat", "name"} and one["shown"]["week"] is None
    by_hour = house.day_prices()
    if "strike" in setup["twists"]:
        assert min(by_hour[17:21]) > max(by_hour[9:16])
    if "sale" in setup["twists"]:
        assert max(by_hour[1:5]) == pytest.approx(.02) and min(by_hour[5:]) > .05


def test_something_breaks_in_your_own_house():
    """The rooms of a house that is not in the book have numbers, and what breaks is somewhere else every time."""
    own = houses.normalize({**STANDARD["terraced"], "id": "my_house", "name": "Ours", "source": "own"})
    one = composed("8.3", {"house": "mine", "twists": ["broken"]}, own, attempt=3)
    other = [composed_fault(own, n) for n in range(8)]
    assert one["own"] and one["shown"]["mine"] and one["shown"]["name"] == "Ours" and len({(f["what"], f["kind"]) for f in other}) > 3
    fault = one["faults"][0]
    cure = next(k["cure"] for k in game_home.KINDS if k["kind"] == fault["kind"])
    at = 18 if "lit" in fault else fault["from"] + 2
    values = {k: v for k, v in one["shown"]["cat"]["values"].items() if k in one["controls"]}
    score, stars, house = game.play(one, values, calls=[[at, cure, fault["what"], *(["now"] if cure == "fix" else [])]])
    assert stars == 3 and not score["broken"] and fault["what"] in {s["id"] for s in house.service()["sensors"]} and house.service()["sensors"][0]["name"]
    score, stars, _ = game.play(one, values)
    assert stars <= 1 and "stuk" in one["hints"][game.hint(one, score)]["nl"]


def composed_fault(own, attempt):
    """Only the choice of what breaks, without the cat playing it."""
    was = game.live
    game.live = lambda one, *a, **k: (_ for _ in ()).throw(StopIteration)
    try:
        with R.sim_clock() as clk, pytest.raises(StopIteration):
            seen = {}
            game.live = lambda one, *a, **k: seen.update(one) or (_ for _ in ()).throw(StopIteration)
            game_home.compose(game.mission("8.3", BOOK), {"house": "mine", "twists": ["broken"]}, own, "en", clk, attempt)
    finally:
        game.live = was
    return seen["faults"][0]


def test_know_your_house():
    """Another house has another best step; a trial tells the truth, and the cat may forbid an idea."""
    one = game.mission("8.1", BOOK)
    score, stars, quest = game_home.play(one, {"bet": ["best", "second", "third"]}, own=STANDARD["apartment"])
    assert stars == 3 and score["right"] == 3 and quest.order_of()[0] == "panels" and quest.cold["price"] > game_home.VETO_H and quest.worth("price") == 0
    assert set(quest.ideas) == {"night", "price", "battery", "panels", "walls", "glass"} and set(quest.ideas) <= set(one["quest"]["ideas"])
    assert quest.status()["known"]["panels"]["eur"] == quest.gain["panels"] and quest.files()["mpc.json"]["zones"] and len(quest.extra()["rows"]) == 192
    fresh = game_home.Quest(one, None)
    assert "car" in fresh.ideas and "store" in fresh.ideas and not fresh.mine and set(fresh.ideas) <= set(one["quest"]["ideas"])
    fresh.gain, fresh.cold = dict.fromkeys(fresh.ideas, 1.0), dict.fromkeys(fresh.ideas, 0.0)
    with pytest.raises(game.GameError, match="three"):
        fresh.go()
    fresh.order("try:car")
    fresh.order("try:car")
    fresh.order("try:walls")
    assert set(fresh.status()["known"]) == {"car", "walls"} and fresh.status()["order"] is None
    for name in ("car", "walls", "glass"):
        fresh.order(name)
    for bad in ("try:glass", "night", "moat", "buy:car", ""):
        with pytest.raises(game.GameError):
            fresh.order(bad)
    fresh.order("walls")
    fresh.order("night")
    fresh.go()
    assert fresh.podium == ["car", "glass", "night"] and fresh.done
    with pytest.raises(game.GameError, match="over"):
        fresh.order("car")


def test_another_week_is_another_result(tmp_path):
    it = game_ui.GameRunner(str(tmp_path))
    done = lambda n, week, stars, eur: it._count({"mission": "8.2", "attempt": n, "stars": stars, "score": {"saved_pct": eur}, "values": {"n": n}, "made": {"week": week}})
    done(1, [2027, 1], 2, 9)
    done(2, [2027, 1], 2, 5)
    assert it.progress()["missions"]["8.2"]["values"] == {"n": 1}
    done(3, [2027, 2], 1, 3)
    kept = it.progress()["missions"]["8.2"]
    assert kept["stars"] == 2 and kept["values"] == {"n": 3} and kept["week"] == [2027, 2] and kept["attempts"] == 3


def test_free_play_in_the_app(tmp_path):
    class Homes:
        chosen = staticmethod(lambda: "somewhere")
        current = staticmethod(lambda lang: STANDARD["apartment"])
    it = game_ui.GameRunner(str(tmp_path), dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT])), Homes())
    (tmp_path / "game.json").write_text(json.dumps({"attempts": 4, "missions": {m["id"]: {"stars": 1, "attempts": 1} for m in MISSIONS}}))
    try:
        with pytest.raises(game.GameError, match="unknown twist"):
            it.command("start", {"mission": "8.3", "lang": "en", "setup": {"twists": ["dragon"]}})
        it.command("start", {"mission": "8.3", "lang": "en", "setup": {"month": 11, "twists": ["sale"]}})
        now = until(lambda: (s := it.status()).get("state") == "ready" and s, 90)
        assert now["made"]["mine"] and now["made"]["name"] == STANDARD["apartment"]["name"] and now["made"]["setup"]["month"] == 11 and now["service"] is None
        it.command("set", {"values": {"late_k": 2}})
        assert until(lambda: it.status()["values"]["late_k"] == 2)
    finally:
        it.stop()
