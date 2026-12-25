"""The simulated house of the app: a closed loop that a page can read and change."""
import json
import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import houses, local_house as lh, replay  # noqa: E402


@pytest.fixture(scope="module")
def house():
    """A house after its (short) past and three hours of its own."""
    h = lh.LocalHouse(lang="nl", days=6, history=8)
    with replay.sim_clock() as clk:
        h.warm_up(clk)
        h.begin = {"mpc": dict(vars(h.mpc)), "base": dict(vars(h.base)),
                   "T": {k: v.copy() for k, v in h.thermal.x.items()}}
        for _ in range(12):
            clk["t"] = h.now()
            h.plan()
            h.record()
            h.advance()
        clk["t"] = h.now()
        h.plan()
        h.made = h.files()
    return h


def test_files_are_what_the_pages_read(house):
    mpc, live, states = (json.loads(json.dumps(house.made[n], allow_nan=False)) for n in ("mpc.json", "live.json", "states.json"))
    assert mpc["api"] == 2 and mpc["source"] == lh.SOURCE and live["source"] == lh.SOURCE
    assert [z["name"] for z in mpc["zones"]] == ["Woonkamer", "Keuken", "Slaapkamer", "Werkkamer"]
    assert all(len(z["T_plan"]) > 96 and None not in z["T_plan"] for z in mpc["zones"])
    assert all(sum(v is not None for v in z["T"]) >= 20 for z in mpc["zones"])          # the past it lived through
    assert mpc["t_now"] == live["t"] == house.now()
    past = mpc["past"]
    assert sum(v is not None for v in past["bat_soc"]) == sum(v is not None for v in past["ev_soc"]) >= 20
    assert {"grid", "solar", "battery", "car", "heat_pump"} <= set(mpc["energy"]["hist"])
    assert states["sensor.mpc_heating_status"]["state"] == "active"
    assert states["select.mpc_heating_profiel"]["attributes"]["options"][1] == "Balans"
    for zone in house.eng.house["zones"]:
        assert "number.mpc_heating_voorkeur_" + zone["id"] in states


def test_the_plan_is_really_carried_out(house):
    """It steers (a fitted model is assumed), and rooms, battery and car follow it."""
    assert house.out.get("fallback") is None
    assert house.thermal.x["mpc"].tolist() != house.thermal.x["base"].tolist()
    assert 0.1 <= house.mpc.soc <= 1.0 and 0.0 < house.mpc.ev <= 1.0


def test_twins_start_equal_and_are_compared_fairly(house):
    a, b = house.begin["mpc"], house.begin["base"]
    assert a == b and a["cost"] == 0
    assert house.begin["T"]["mpc"].tolist() == house.begin["T"]["base"].tolist()
    t = house.twin()
    assert t["saved_eur"] == pytest.approx(t["without"]["cost"] - t["with"]["cost"] + t["stored_eur"], abs=0.002)
    f = house.made["twin.json"]
    assert len(f["rows"]) == 12 and all(len(r) == len(f["keys"]) for r in f["rows"])
    assert f["rows"][-1][f["keys"].index("cost_with")] == t["with"]["cost"]


def test_a_meter_keeps_energy():
    m = lh.Meter(houses.example(), soc=.5, ev=.5)
    assert m.battery(9000) == 5000
    assert m.soc == pytest.approx(.5 + 1.25 * lh.BAT_ETA / 10)
    m.soc = lh.BAT_MIN
    assert m.battery(-4000) == 0 and m.soc == lh.BAT_MIN
    m.soc = 1.0
    assert m.battery(4000) == 0
    m.ev = 1.0
    assert m.car(7000) == 0
    bare = lh.Meter({**houses.example(), "battery_kwh": 0.0, "car_kwh": 0.0})
    assert bare.battery(3000) == bare.car(3000) == 0.0 and (bare.soc, bare.ev) == (.55, .55)


def test_switched_off_the_house_follows_the_schedule():
    controls = json.loads(json.dumps(lh.CONTROLS))
    lh.apply_call(controls, "switch", "turn_off", {"entity_id": "switch.mpc_heating_active"})
    h = lh.LocalHouse(days=3, history=4, controls=controls)
    with replay.sim_clock() as clk:
        h.warm_up(clk)
        for _ in range(4):
            clk["t"] = h.now()
            h.plan()
            h.advance()
        t = h.twin()
    assert t["with"]["cost"] == t["without"]["cost"] and t["with"]["T"] == t["without"]["T"]
    assert t["with"]["soc_pct"] == t["without"]["soc_pct"]


def test_calls_change_controls_like_home_assistant():
    c = json.loads(json.dumps(lh.CONTROLS))
    call = lambda d, s, e, **data: lh.apply_call(c, d, s, {"entity_id": e, **data})  # noqa: E731
    call("select", "select_option", "select.mpc_heating_profiel", option="Zuinig")
    call("number", "set_value", "number.mpc_heating_offset", value=-0.5)
    call("switch", "toggle", "switch.mpc_heating_preheat")
    call("time", "set_value", "time.mpc_heating_ev_ready", time="06:45")
    assert [c[e][0] for e in ("select.mpc_heating_profiel", "number.mpc_heating_offset", "switch.mpc_heating_preheat",
                              "time.mpc_heating_ev_ready")] == ["Zuinig", -0.5, "on", "06:45:00"]
    assert lh.apply_call(c, "mpc_heating", "refresh", {}) == []


@pytest.mark.parametrize("domain,service,data", [
    ("select", "select_option", {"entity_id": "select.mpc_heating_profiel", "option": "Turbo"}),
    ("number", "set_value", {"entity_id": "number.mpc_heating_offset", "value": 9}),
    ("number", "set_value", {"entity_id": "number.mpc_heating_offset", "value": "nan"}),
    ("number", "set_value", {"entity_id": "number.mpc_heating_offset"}),
    ("time", "set_value", {"entity_id": "time.mpc_heating_ev_ready", "time": "25:00"}),
    ("light", "turn_on", {"entity_id": "light.kitchen"}),
    ("switch", "turn_on", {"entity_id": "select.mpc_heating_profiel"}),
    ("switch", "press", {"entity_id": "switch.mpc_heating_active"}),
    ("switch", "turn_on", {}),
    ("switch", "turn_on", ["switch.mpc_heating_active"]),
])
def test_a_wrong_call_changes_nothing(domain, service, data):
    c = json.loads(json.dumps(lh.CONTROLS))
    with pytest.raises(lh.CallError):
        lh.apply_call(c, domain, service, data)
    assert c == lh.CONTROLS


@pytest.fixture(scope="module")
def learned():
    """A house as the app starts it: eight days of memory, two of them planned by HeatMind."""
    h = lh.LocalHouse(days=14, history=lh.LEAD + lh.HISTORY, learns=True)
    with replay.sim_clock() as clk:
        h.warm_up(clk)
        clk["t"] = h.now()
        h.plan()
        yield h


def test_a_fit_learns_the_building_from_its_sensors_and_can_be_undone(learned):
    h, eng = learned, learned.eng
    assert eng._week and "steps" not in (eng._track.get("fit_last") or {})
    with pytest.raises(lh.CallError, match="no earlier model"):
        h.call("mpc_heating", "restore_model", {})
    before = json.dumps(lh.clean(eng._p), sort_keys=True)
    h.call("mpc_heating", "fit_now", {})
    with pytest.raises(lh.CallError, match="already running"):
        h.call("event", "mpc_command", {"cmd": "refit"})
    assert h.fitter.done(wait=True)
    fit = eng._track["fit_last"]
    assert fit["accepted"] and fit["val_new"] < fit["val_old"] and fit["reason"] == "handmatig" and fit["plant_info"]["usable"] > 400
    after = json.dumps(lh.clean(eng._p), sort_keys=True)
    assert after != before
    h.call("event", "mpc_command", {"cmd": "restore"})
    assert json.dumps(lh.clean(eng._p), sort_keys=True) == before and eng._track["last_command"]["cmd"] == "restore"
    h.plan()
    mpc = h.files()["mpc.json"]
    assert mpc["model"] and mpc["network"]["nodes"] and mpc["learning"]["fits"]


def test_a_learning_period_and_being_away(learned):
    h, act = learned, learned.eng._act
    h.call("mpc_heating", "learn_on", {"days": 3})
    h.plan()                                                  # the process plans again after every change
    assert h.files()["mpc.json"]["learning"]["active"]
    h.call("event", "mpc_command", {"cmd": "learn_off"})
    h.plan()
    assert not h.files()["mpc.json"]["learning"]["active"]
    h.call("mpc_heating", "presence_control", {"away": True, "away_hours": 8, "away_k": 3})
    assert act["presence_away_until"] == h.now() + 8 * 3600 and h.controls["number.mpc_heating_away_k"][0] == 3
    cool = h.plan()["setpoints"]
    h.call("mpc_heating", "presence_control", {"away": False})
    warm = h.plan()["setpoints"]
    assert "presence_away_until" not in act and sum(cool.values()) < sum(warm.values())
    act["overrides"] = {"z1": 1, "z2": 1}
    h.call("mpc_heating", "clear_override", {"zone": "z1"})
    assert act["overrides"] == {"z2": 1}
    h.call("mpc_heating", "clear_override", {})
    assert act["overrides"] == {}


@pytest.mark.parametrize("domain,service,data,why", [
    ("mpc_heating", "learn_on", {"days": 0}, "between 0.5 and 14"), ("mpc_heating", "learn_on", {"days": "x"}, "days"),
    ("mpc_heating", "presence_control", {"away": True, "away_hours": 9999}, "away_hours"), ("mpc_heating", "discover_house", {}, "simulated"),
    ("mpc_heating", "import_state", {}, "not possible"), ("event", "mpc_corr", {}, "no appliances"), ("mpc_heating", "refresh", [], "object")])
def test_an_action_this_house_does_not_have_is_said(learned, domain, service, data, why):
    with pytest.raises(lh.CallError, match=why):
        learned.call(domain, service, data)


def test_a_house_without_a_memory_does_not_learn(house):
    with pytest.raises(lh.CallError, match="does not learn"):
        house.call("mpc_heating", "fit_now", {})


def test_the_memory_holds_what_sensors_see_and_forgets(learned):
    from bench.house_memory import DAYS, Memory
    kept = learned.memory.rows
    climate = learned.eng.house["zones"][0]["climate"]
    assert {row[2]["hvac_action"] for row in kept[climate]} == {"heating", "idle"}
    short = Memory(learned.eng)
    for quarter in range(20 * 96):
        short._put(quarter * 900, "sensor.x", 1.0)
    assert (DAYS + 1) * 96 <= len(short.rows["sensor.x"]) <= (DAYS + 2) * 96 + 1


def test_thermostats_ask_for_as_much_time_as_the_heat_takes(learned):
    """A room that gets a quarter of what its radiator can give shows an open valve a quarter of the time."""
    import copy
    t = copy.deepcopy(learned.thermal)
    t.owed, share = {}, .25
    full = [float(t.plant["UA"][i]) * max(float(t.last["mpc"]["Tw"].mean()) - float(t.x["mpc"][i]), 1.0) for i in range(len(t.zone_names))]
    for i, most in enumerate(full):
        t.last["mpc"]["Q"][:, i] = share * most
    opened = [t.valves()[t.zone_names[0]] for _ in range(40)]
    assert sum(opened) == 10


def test_the_days_ahead_are_known_less_well_the_further_away(learned):
    h, days = learned, learned.days_ahead()
    assert len(days) == 8 and all(d["templow"] <= d["temperature"] for d in days)
    t = h.Y["t_out"]
    first = h.k - (h._local().tm_hour * 4 + h._local().tm_min // 15)
    off = [abs(d["temperature"] - float(t[first + i * 96:first + (i + 1) * 96].max())) for i, d in enumerate(days) if first + (i + 1) * 96 <= h.Y["n"]]
    assert off[0] < .06 and max(off) > 0.1


def test_clean_leaves_only_json():
    import numpy as np
    out = lh.clean({"a": float("nan"), "b": np.float64(1.5), "c": np.array([1, 2]), "d": (float("inf"), "x"), 3: None})
    assert out == {"a": None, "b": 1.5, "c": [1, 2], "d": [None, "x"], "3": None}


def test_the_process_takes_commands_and_ends_with_its_input(tmp_path):
    def read(name):
        try:
            return json.loads((tmp_path / name).read_text())
        except FileNotFoundError:
            return {}

    def until(done):
        for _ in range(400):
            if done(read("status.json"), read("states.json")):
                return
            time.sleep(.05)
        raise AssertionError(read("status.json"))

    def set_offset(value):
        return json.dumps({"cmd": "call", "domain": "number", "service": "set_value",
                           "data": {"entity_id": "number.mpc_heating_offset", "value": value}})
    offset = lambda states: states.get("number.mpc_heating_offset", {}).get("state")  # noqa: E731
    seen = {}

    def commands():
        until(lambda s, _: s.get("state") == "paused")
        seen["start"] = read("mpc.json")["t_now"]
        yield "no json"
        yield "[1]"
        yield set_offset(1)
        until(lambda s, st: offset(st) == "1.0")
        seen["again"] = read("mpc.json")["t_now"]
        yield set_offset(99)
        until(lambda s, _: s["error"])
        assert offset(read("states.json")) == "1.0"
        yield json.dumps({"cmd": "speed", "x": 3600})
        until(lambda s, _: s["state"] == "running" and s["t"] > seen["start"] + 1800)
        yield json.dumps({"cmd": "reset", "seed": 5, "scenario": "official_constant"})
        until(lambda s, _: s["born"] == 2 and s["state"] == "running")
        seen["end"] = read("status.json")

    lh.serve(str(tmp_path), speed=0, stdin=commands(), days=2, history=4)
    assert seen["again"] == seen["start"] + 1                   # the same moment, and a page sees that the plan is new
    assert (seen["end"]["seed"], seen["end"]["scenario"], seen["end"]["error"]) == (5, "official_constant", None)
    assert seen["end"]["t"] < seen["start"] + 4000


@pytest.fixture(scope="module")
def equipped():
    """A house with everything HeatMind can control, in July, with a heatwave two days later."""
    chosen = houses.normalize({**houses.example(), "devices": {"hot_water": True, "ventilation": True, "cooling": True, "blinds": "Living room"}})
    h = lh.LocalHouse(days=6, history=8, house=chosen, month=7, spell="heat", learns=True)
    with replay.sim_clock() as clk:
        h.warm_up(clk)
        for _ in range(6):
            clk["t"] = h.now()
            h.plan()
            h.record()
            h.advance()
        h.made = h.files()
    return h


def test_a_house_with_a_tank_a_fan_cooling_and_blinds(equipped):
    assert equipped.has == {"dhw", "ventilation", "cooling", "blinds"} and time.localtime(equipped.start).tm_mon == 7
    twin = equipped.twin()
    assert set(twin["with"]["devices"]) == set(twin["without"]["devices"]) == equipped.has
    states = equipped.made["states.json"]
    assert "number.mpc_heating_tapwater_douches" in states and states["sensor.mpc_heating_tapwater"]["state"] > 30
    day = lambda k: equipped.Y["t_out"][8 + 96 * k: 104 + 96 * k].mean()
    assert max(day(k) for k in range(2, 6)) > day(0) + 4                                                  # there it comes
    # a wish for the showers reaches the people of this house
    equipped.call("number", "set_value", {"entity_id": "number.mpc_heating_tapwater_douches", "value": 1})
    with replay.sim_clock() as clk:
        clk["t"] = equipped.now()
        equipped.plan()
    assert equipped.case["devices"]["dhw"]["showers"] == 1


def test_a_house_without_those_devices_has_no_controls_for_them(house):
    assert house.has == set() and "devices" not in house.twin()["with"]
    assert not any("tapwater" in entity for entity in house.made["states.json"])
