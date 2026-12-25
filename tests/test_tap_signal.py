"""A hot-water signal that is the other way round is noticed from the temperatures and turned round."""
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moprecont import engine as engine_mod, tap_signal as tap
from moprecont.house import StatesView
from test_house_cende import DATA, CendeEngine

T0 = 1_800_000_000
C, U, ROOM = 130 * 4186.0, 140.0, 20.3


def day(hours, runs=((1.0, 30, "rooms"), (4.0, 35, "rooms"), (5.5, 16, "tank"), (8.0, 30, "rooms"))):
    """Per minute: (seconds, runs now, what for, °C of the water that leaves, °C of the tank, kW), sensors in whole degrees.

    As measured in a real house: the water for the rooms gets to 45-50 °C, the tank is at 50-54 °C, and the valve
    turns two minutes before the heat pump starts to warm the tank."""
    water, tank, shown, out = 27.0, 52.0, 27.0, []
    for k in range(int(hours * 60)):
        m = k % (12 * 60)
        now = next((what for h, long, what in runs if h * 60 <= m < h * 60 + long), None)
        valve = now == "tank" or any(what == "tank" and 0 < h * 60 - m <= 2 for h, _, what in runs)
        kw = {"rooms": 8.0, "tank": 4.5, None: 0.0}[now]
        water += ((kw * 1000 if now == "rooms" else 0) - U * (water - ROOM)) * 60 / C
        tank += (4500 * 60 / (150 * 4186) if now == "tank" else 0) - 1.5 / 600
        shown += .35 * ((tank + 5 if now == "tank" else water + (2.5 if now else 0)) - shown) if valve or now else water - shown
        out.append((k * 60, now is not None, "tank" if valve else "rooms", round(shown), round(tank), kw))
    return out


def follow(rows, says, track=None, base=T0):
    track, changed = {} if track is None else track, []
    for s, runs, what, water, tank, _ in rows:
        if tap.follow(track, base + s, runs, says(runs, what), water, tank):
            changed.append(s / 3600)
    return track, changed


RIGHT, WRONG = (lambda runs, what: what == "tank"), (lambda runs, what: what != "tank")


def test_the_wrong_way_round_is_noticed_and_turned():
    track, changed = follow(day(24), WRONG)
    assert tap.inverted(track) and len(changed) == 1 and changed[0] < 6          # after the first runs for the rooms and the tank
    assert tap.making_hot_water(track, False, True) is True and tap.making_hot_water(track, True, True) is False
    assert tap.making_hot_water(track, True, False) is False and tap.making_hot_water(track, None, True) is False
    assert json.loads(json.dumps(track)) == track                                # it is kept over a restart


@pytest.mark.parametrize("says", [RIGHT, lambda runs, what: False, lambda runs, what: True, lambda runs, what: runs and what == "tank",
                                  lambda runs, what: None])
def test_any_other_signal_is_left_as_it_is(says):
    track, changed = follow(day(48), says)
    assert not changed and not tap.inverted(track)
    assert [tap.making_hot_water(track, on, True) for on in (True, False, None)] == [True, False, False]


def test_a_signal_put_right_later_is_believed_again():
    track, _ = follow(day(24), WRONG)
    track, changed = follow(day(24), RIGHT, track, T0 + 86400)
    assert len(changed) == 1 and not tap.inverted(track)


def test_no_verdict_from_what_does_not_tell():
    hot = [(m * 60, True, "rooms", 56, 52, 8.0) for m in range(40)]              # hotter than the tank: it could be either
    short = [(m * 60, m % 30 < 6, "rooms", 35, 52, 8.0) for m in range(240)]     # too short to say anything
    gaps = [(m * 1200, True, "rooms", 35, 52, 8.0) for m in range(40)]           # readings too far apart
    for rows in (hot, short, gaps):
        assert not follow(rows + [(rows[-1][0] + 60, False, "rooms", 40, 52, 0)], WRONG)[0].get("votes")


def test_the_temperatures_go_before_the_signal():
    colder = [(m * 60, True, "rooms", 35, 52, 8.0) for m in range(12)]
    warming = [(m * 60, True, "tank", 58, 48 + m // 3, 4.5) for m in range(12)]
    for on in (True, False, None):
        track, _ = follow(colder, lambda *_: on)
        assert tap.making_hot_water(track, on, True, T0 + 660, 35, 52) is False
        assert tap.making_hot_water(track, on, True, T0 + 660, 54, 52) is bool(on)       # hotter than the tank: ask the signal
        assert tap.making_hot_water(track, on, False, T0 + 660, 35, 52) is False         # standing still
        track, _ = follow(warming, lambda *_: on)
        assert tap.making_hot_water(track, on, True, T0 + 660, 58, 51) is True
    track, _ = follow(colder[:3], lambda *_: True)                                       # the first minutes say nothing yet
    assert tap.making_hot_water(track, True, True, T0 + 120, 35, 52) is True


IDLE_TOO = lambda runs, what: what == "tank" or not runs


@pytest.mark.parametrize("says", [RIGHT, WRONG, IDLE_TOO])
def test_the_heat_balance_learns_the_heating_water_either_way(monkeypatch, says):
    """With the signal the wrong way round every run for the rooms counted as hot water, and with a signal that is on
    while the heat pump stands still the cooling water was never looked at, so nothing was learned."""
    eng, seen = CendeEngine(T0), []
    clock = types.SimpleNamespace(**{k: getattr(engine_mod.time, k) for k in dir(engine_mod.time) if not k.startswith("_")})
    monkeypatch.setattr(engine_mod, "time", clock)
    eng.cfg["supply_setpoint"] = None
    for s, runs, what, water, tank, kw in day(24):
        clock.time = lambda s=s: T0 + s
        for key, value in (("hp_compressor", 51 if runs else 0), ("hp_capacity_kw", kw), ("hp_power", kw * 300), ("hp_outlet", water), ("dhw_tank", tank),
                           ("dhw", "on" if says(runs, what) else "off")):
            eng.table[DATA[key]].state = str(value)
        hf = eng.live_heatflows(types.SimpleNamespace(states=StatesView(eng.table)))
        seen.append((what if runs else None, hf))
    assert seen[-1][1].get("dhw_signal") == ("inverted" if says is WRONG else None)
    assert seen[-1][1]["dhw_votes"] and all(vote.endswith("wrong" if says is WRONG else "right") for vote in seen[-1][1]["dhw_votes"])
    assert 100 <= seen[-1][1]["cv_water"]["litres"] <= 165 and 115 <= seen[-1][1]["cv_water"]["w_per_k"] <= 170
    later = seen[12 * 60:]
    assert all(hf["dhw"] == 4500 and hf["hp_out"] == 0 for what, hf in later if what == "tank")
    assert all(hf["dhw"] == 0 and hf["hp_out"] == 8000 for what, hf in later if what == "rooms")
    still = [hf["gain_water"] for what, hf in later[60 + 40:60 + 100]]           # an hour after a run for the rooms
    assert min(still) > 500
    assert eng._makes_hot_water(eng.cfg) is False
