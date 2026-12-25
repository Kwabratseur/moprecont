"""Hot water, ventilation, blinds and cooling of the simulated building: they answer, and the people are the same twice."""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import devices, houses, replay, weather
from moprecont import cooling, fan, simcase


def case(weather_=None, goals=None, **on):
    return {"goals": goals or {}, "devices": {name: {"enabled": True, **values} for name, values in on.items()},
            **({"weather": weather_} if weather_ else {})}


def run(days, step_s, raw, **more):
    eng, outs, Y = replay.replay(days, step_s, goals=raw, thermal=True, **more)
    assert not [out["error"] for out in outs if "error" in out]
    return eng, outs, Y


def rows(outs, kind, name, key):
    return [out["realized"][kind]["devices"][name][key] for out in outs]


@pytest.fixture(scope="module")
def water():
    return run(2, 900, case(dhw={"showers": 2.0, "minutes": 8.0}))


def test_a_shower_empties_the_tank_and_the_heat_pump_fills_it(water):
    eng, outs, _ = water
    for kind in devices.KINDS:
        tank = rows(outs, kind, "dhw", "tank_c")
        assert min(np.diff(tank)) < -3 and max(np.diff(tank)) > 1.5
        assert 0 < rows(outs, kind, "dhw", "kwh_cum")[-1] < 15
    assert rows(outs, "base", "dhw", "shower_min_cum") == rows(outs, "mpc", "dhw", "shower_min_cum")      # the same people
    assert rows(outs, "mpc", "dhw", "tank_c") != rows(outs, "base", "dhw", "tank_c")
    # what the engine saw at the start of a step is what the tank was at the end of the one before
    seen = [out["extras"]["boiler"]["tank"] for out in outs]
    assert seen[1:] == rows(outs, "mpc", "dhw", "tank_c")[:-1]


def test_heatmind_sees_the_showers_and_the_setpoint_it_wrote(water):
    eng, outs, _ = water
    found = eng._act["showers"]["events"]
    assert len(found) >= 2 and all(3 < event["drop_k"] < 14 and 3 <= event["min"] <= 20 for event in found)
    asked = [out["extras"]["boiler"] for out in outs]
    written = [out["sp"] for out in asked if out["allowed"] and out["sp"] is not None]
    assert written and any(out["current"] == written[0] for out in asked)


def test_while_the_tank_is_filled_the_rooms_get_nothing(water):
    _, outs, _ = water
    full = [out["realized"]["mpc"] for out in outs if out["realized"]["mpc"]["devices"]["dhw"]["loading"] == 1.0]
    assert full and all(abs(quarter["q"]) < 1e-6 for quarter in full)


def test_electricity_of_the_devices_is_on_the_meter():
    _, outs, Y = run(.5, 3600, case(dhw={}, ventilation={}))
    before = 0.0
    for i, out in enumerate(outs):
        real = out["realized"]["mpc"]
        used = real["devices"]["dhw"]["kwh_cum"] + real["devices"]["ventilation"]["kwh_cum"]
        other = real["hp_el_w"] + float(Y["base"][i] + Y["ev"][i] - Y["solar"][i] + Y["bat_p"][i])
        assert real["P"] == pytest.approx(other + (used - before) * 1000, abs=2.5)
        before = used


def test_air_gets_fresher_with_more_ventilation():
    _, outs, _ = run(1, 1800, case(dhw={"showers": 2.0}, ventilation={"volume": 180.0}))
    fan, flow = rows(outs, "mpc", "ventilation", "fan_pct"), rows(outs, "mpc", "ventilation", "flow_m3h")
    assert set(rows(outs, "base", "ventilation", "fan_pct")) == {35} and len(set(fan)) > 1
    assert all(b == round(1.89 * a) for a, b in zip(fan, flow))
    assert 100 in fan                                                   # the damp of a shower
    assert max(rows(outs, "base", "ventilation", "co2_ppm")) > 700 > min(rows(outs, "base", "ventilation", "co2_ppm"))
    seen = [out["extras"]["fan"]["current"] for out in outs]
    assert seen[1:] == fan[:-1]


@pytest.fixture(scope="module")
def summer():
    house = houses.example()
    first = houses.slug(houses.ordered(house)[0]["name"])
    return run(6, 3600, case({"month": 7, "spell": "heat"}, cooling={}, blinds={"zone": first}), house=house)


def test_in_a_heatwave_heatmind_turns_to_cooling_by_itself(summer):
    eng, outs, Y = summer
    assert max(Y["t_out"]) > 25
    cool = [out["extras"]["cooling"] for out in outs]
    assert not cool[0]["summer"] and cool[-1]["summer"]                 # after the wait, and it stays
    ran = [i for i, out in enumerate(outs) if out["realized"]["mpc"]["devices"]["cooling"]["heat_w"] > 0]
    assert ran and all(cool[i]["running"] for i in ran)
    assert rows(outs, "mpc", "cooling", "kwh_cum")[-1] > 0
    assert rows(outs, "mpc", "cooling", "drops_h_cum")[-1] == 0         # it stays above the dew point
    # the heating is off as long as HeatMind has the house on summer
    assert all(out["realized"]["mpc"]["q"] < 1 for out, c in zip(outs, cool) if c["active"])


def test_the_blinds_close_at_night_and_shade_on_a_warm_day(summer):
    _, outs, Y = summer
    normal, asked = rows(outs, "base", "blinds", "position"), rows(outs, "mpc", "blinds", "position")
    assert normal[24:30] == [0, 0, 0, 100, 100, 100] or normal[24:30].count(0) in (3, 4)
    assert sum(asked[60:120]) < sum(normal[60:120])
    warm = {kind: rows(outs, kind, "blinds", "over_25c_kh_cum")[-1] for kind in devices.KINDS}
    assert all(math.isfinite(value) for value in warm.values()) and max(warm.values()) > 0


def test_on_a_cool_summer_night_the_fan_brings_the_heat_out():
    raw = case({"month": 7, "spell": "heat"}, cooling={}, ventilation={}, blinds={"zone": "living_room"})
    eng, outs, Y = run(5, 3600, raw)
    asked = [(out["extras"]["fan"], out["extras"]["cooling"]["summer"], np.mean(list(out["realized"]["mpc"]["T"].values())), t) for out, t in zip(outs, Y["t_out"])]
    more = [(f, summer, inside, t) for f, summer, inside, t in asked if "koele buitenlucht" in (f["reason"] or "")]
    assert more and all(summer for _, summer, _, _ in more) and max(f["level"] for f, *_ in more) <= 75
    assert np.mean([inside - t for _, _, inside, t in more]) > 1
    assert eng.sun_known


def test_without_a_cooling_season_the_fan_only_follows_the_air():
    cfg = fan.merge_fan({"entity": "fan.house", "co2": "sensor.co2"})
    grid = 1782864000.0 + 900.0 * np.arange(96)
    co2 = fan.co2_model(cfg, 700.0, np.full(96, 20.0))
    winter, summer = (fan.fan_model(cfg, grid, co2, 1000.0, cooling=on) for on in (False, True))
    assert winter["least"] is None and not np.isnan(winter["fixed"]).any()
    assert np.isnan(summer["fixed"]).any() and (summer["least"] == summer["base"]).all() and max(summer["levels"]) <= 75


def test_the_choice_of_the_heating_mode_reaches_the_heat_pump():
    """HeatMind has this choice itself; it only counted when somebody had made a helper of their own for it."""
    eng, outs, _ = run(.25, 3600, case({"month": 7}, cooling={}))
    helper, cfg = replay.DEVICE_ENTITIES["cooling"]["cv_modus"], copy.deepcopy(eng.cfg)
    own = cfg["extras"]["cooling"]
    names = [room["name"] for room in eng.house["rooms"]]
    grid = eng.t0 + 900.0 * np.arange(96)

    def mode(own_choice, other=None):
        own["cv_modus"] = "input_select.heating_mode" if other else None
        eng.table[helper] = replay.S(helper, own_choice)
        eng.table["input_select.heating_mode"] = replay.S("input_select.heating_mode", other or "Auto")
        eng.set_states(eng.table)
        return eng._extras(cfg, None, grid, [21.0] * len(names), [20.0] * len(names))["cooling"]
    assert mode("Uit")["hvac"] == "off" and mode("Uit")["cv_mode"] == "Uit"
    assert mode("Verwarmen")["cv_mode"] == "Verwarmen" and mode("Koelen")["active"]
    assert mode("Auto")["cv_mode"] == "Auto" and mode("unavailable")["cv_mode"] == "Auto"
    assert mode("Koelen", "Auto")["cv_mode"] == "Koelen" and mode("Auto", "Uit")["cv_mode"] == "Uit"        # either of the two


def test_a_heat_pump_with_a_lower_limit_never_gets_warmer_water_than_it_takes():
    """It would refuse the setting and go on with the colder water of before."""
    eng, outs, _ = run(.25, 3600, case({"month": 7}, cooling={"cv_mode": "Koelen"}))
    entity = replay.DEVICE_ENTITIES["cooling"]["setpoint"]
    cfg, names = copy.deepcopy(eng.cfg), [room["name"] for room in eng.house["rooms"]]

    def supply(most):
        eng.table[entity] = replay.S(entity, "18", min=7, max=most)
        for key, value in (("t_indoor", "26"), ("rh_indoor", "60")):                                            # a dew point of 17.6
            eng.table[replay.DEVICE_ENTITIES["cooling"][key]] = replay.S(replay.DEVICE_ENTITIES["cooling"][key], value)
        eng.set_states(eng.table)
        return eng._extras(cfg, None, eng.t0 + 900.0 * np.arange(96), [26.0] * len(names), [20.0] * len(names))["cooling"]
    assert supply(30)["supply"] == pytest.approx(20.6, abs=.1) and not supply(30)["blocked"]
    assert supply(20)["supply"] is None and supply(20)["blocked"]


def test_without_devices_nothing_changes():
    """The building of before these devices: no quarter by quarter, no extra field in the feed."""
    eng, outs, _ = run(.25, 3600, {})
    assert not eng.thermal_replay.answers and all("devices" not in out["realized"]["mpc"] for out in outs)
    assert "devices" not in eng.thermal_replay.report()["mpc"]


def test_the_wait_for_summer_ends():
    """It began again at every cycle, so with a cycle every quarter of an hour HeatMind never went to summer or back."""
    cfg = cooling.merge_cooling({"climate": "climate.heat_pump"})
    t0 = time.mktime((2026, 7, 10, 0, 0, 0, 0, 0, -1))

    def hours(degrees, summer):
        daily, begin, pending = {f"2026-07-{d:02d}": [degrees * 96, 96] for d in range(1, 10)}, summer, None
        for k in range(96 * 3):
            summer, pending, _ = cooling.season_update(daily, t0 + 900 * k, cfg, summer, pending)
            if summer != begin:
                return k / 4
        return None
    assert hours(22.0, False) == 12.0 and hours(10.0, True) == 12.0
    assert hours(16.5, False) is None and hours(16.5, True) is None      # between the two limits nothing changes


def test_a_case_names_the_month_and_the_spell():
    plain = simcase.normalize_case({})
    assert "weather" not in plain and weather.start(plain) == replay.START
    chosen = simcase.normalize_case({"weather": {"month": 2, "spell": "cold"}})
    assert chosen["weather"] == {"month": 2, "spell": "cold"} and weather.start(chosen) == replay.START + 31 * 86400
    assert simcase.case_digest(chosen) != simcase.case_digest(plain)
    assert simcase.case_digest(simcase.normalize_case({"weather": None})) == simcase.case_digest(plain)
    for wrong in ({"month": 0}, {"month": 13}, {"month": True}, {"month": 7, "spell": "rain"}, {"spell": "heat"}, {"month": 7, "days": 3}, "july"):
        with pytest.raises(ValueError):
            simcase.normalize_case({"weather": wrong})


def test_the_weather_of_a_month():
    mean = lambda month, spell=None: replay.synthetic_year(8, 3600, case={"weather": {"month": month, "spell": spell}})
    july, january = mean(7), mean(1)
    assert np.mean(july["t_out"]) > np.mean(january["t_out"]) + 8 and np.sum(july["solar"]) > 2 * np.sum(january["solar"])
    frost, normal = mean(1, "cold")["t_out"], january["t_out"]
    assert np.allclose(frost[:48], normal[:48]) and np.mean(frost[80:130] - normal[80:130]) < -9
    assert np.ptp(july["t_out"][:24]) > 3                               # a warmer afternoon


def test_a_run_keeps_the_calendar_it_began_with(tmp_path, monkeypatch):
    path = tmp_path / "goals.json"
    path.write_text(json.dumps(case({"month": 7})))
    monkeypatch.setenv("MOPRECONT_REPLAY_GOALS", str(path))
    first = replay.load_case()
    path.write_text(json.dumps(case({"month": 1}, goals={"away_k": 3.0})))
    now = replay.load_during(first)
    assert now["weather"] == {"month": 7, "spell": None} and now["goals"]["away_k"] == 3.0
    path.write_text(json.dumps(case()))
    assert replay.load_during(first)["weather"]["month"] == 7 and "weather" not in replay.load_during(replay.load_case())
