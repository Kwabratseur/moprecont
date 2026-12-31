"""Usual control: drawn days start and end by themselves, two limits always hold, and the plan becomes the baseline."""
import datetime as dt
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from moprecont import usual  # noqa: E402
from tests.test_house_cende import CendeEngine, S  # noqa: E402

H = 3600


def at(day, hour=0, minute=5):
    return dt.datetime.fromisoformat(day).replace(hour=hour, minute=minute).timestamp()


def run(st, first, hours, on=False, gap=0.2, **kw):
    """Cycles of 15 minutes, with the switch following what the step asks for."""
    seen = []
    for k in range(int(hours * 4)):
        active, turn, why = usual.step(st, on, gap(k) if callable(gap) else gap, now=first + k * 900, **kw)
        on = on if turn is None else turn
        assert active == on
        if why:
            seen.append((k / 4, why))
    return seen, on


def test_a_block_starts_and_ends_by_itself():
    st = {}
    usual.set_days(st, ["2027-02-10", "2027-02-09"])
    seen, on = run(st, at("2027-02-08", 12), 80)
    assert [w for _, w in seen] == ["start", "end"] and not on
    assert seen[0][0] == pytest.approx(12, abs=.3) and seen[1][0] == pytest.approx(60, abs=.3)
    assert st["used_s"] == pytest.approx(2 * 86400, rel=.01)


def test_who_ends_a_block_early_keeps_it_ended_the_next_day_too():
    st = {}
    usual.set_days(st, ["2027-02-09", "2027-02-10"])
    _, on = run(st, at("2027-02-09"), 5)
    assert on
    assert run(st, at("2027-02-09", 6), 40, on=False) == ([], False)


def test_a_day_that_was_missed_still_starts_within_the_block():
    st = {}
    usual.set_days(st, ["2027-02-09", "2027-02-10"])
    assert run(st, at("2027-02-10", 9), 2)[0] == [(0.0, "start")]


def test_the_month_has_a_maximum_also_by_hand():
    st = {}
    seen, on = run(st, at("2027-02-01"), 24 * 8, on=True, max_days=6)
    assert [w for _, w in seen] == ["limit"] and not on and seen[0][0] == pytest.approx(144, abs=.3)
    usual.set_days(st, ["2027-02-20", "2027-03-02"])
    assert run(st, at("2027-02-20"), 5)[0] == []                          # spent: this one does not start
    assert run(st, at("2027-03-02"), 5)[0] == [(0.0, "start")]            # a new month


def test_a_cold_room_ends_the_block_a_morning_rise_does_not():
    assert run({}, at("2027-02-09"), 10, on=True, gap=lambda k: 1.6 if k < 10 else .3)[0] == []
    seen, on = run({}, at("2027-02-09"), 10, on=True, gap=1.4)
    assert seen == [(3.0, "cold")] and not on


def test_a_stop_holds_until_the_switch_has_been_off():
    st = {"cold_since": at("2027-02-09"), "last": None}
    told = [usual.step(st, True, 1.5, now=at("2027-02-09", 4) + k * 900) for k in range(3)]
    assert told == [(False, False, "cold"), (False, False, None), (False, False, None)]
    usual.step(st, False, .2, now=at("2027-02-09", 5))
    assert usual.step(st, True, .2, now=at("2027-02-09", 6))[0]


def test_a_long_gap_does_not_count():
    st = {}
    run(st, at("2027-02-09"), 1, on=True)
    run(st, at("2027-02-09", 9), 1, on=True)
    assert st["used_s"] == pytest.approx(2 * 2700)


def test_only_dates():
    with pytest.raises(ValueError):
        usual.set_days({}, ["tomorrow"])
    assert usual.set_days({"days": ["2027-02-09"]}, []) == []


def test_the_plan_becomes_the_baseline():
    base = {"sp": np.full((4, 2), 20.0), "sup": np.full(4, 35.0)}
    opt = {"sp": np.full((4, 2), 21.0), "sup": np.full(4, 30.0), "res": {"T": 1}, "terms": {"energie": 1.0},
           "base": base, "base_res": {"T": 2}, "base_terms": {"energie": 1.4}, "decisions": {"shift": [0.0]}}
    new = usual.plan(opt)
    assert new["sp"] is base["sp"] and new["sup"] is base["sup"] and new["res"] == {"T": 2} and new["terms"] == {"energie": 1.4}
    assert new["decisions"] == opt["decisions"] and opt["sp"][0, 0] == 21.0
    assert usual.plan({"sp": 1}) == {"sp": 1}


def test_a_whole_cycle_of_usual_control():
    """Normal setpoints, the weather curve and no learning; the forecasts belong to that control."""
    eng = CendeEngine(time.time())
    eng._track["fitted"] = True
    smart = eng.run_cycle()
    assert smart["usual"] == {"active": False, "turn": None, "why": None, "days": [], "used_days": 0.0, "max_days": 6.0}
    eng.table["switch.mpc_heating_usual_control"] = S("switch.mpc_heating_usual_control", "on")
    out = eng.run_cycle()
    assert "error" not in out, out.get("error")
    assert out["usual"]["active"] and out["fallback"] is None and out["gate_veto"] is None
    normal = {n: v for n, v in out["setpoints"].items() if n in out["zones"]}
    assert {n: z["sp_now"] for n, z in out["zones"].items()} == pytest.approx(normal)
    assert out["sup_now"] == 36.5                                      # sensor.boiler_setpoint: the weather curve
    assert out["series"]["T"] == out["series"]["T_base"] and eng._learn_info is None and eng._learn_master is None
    assert out["kpi"]["cost_plan"] == out["kpi"]["cost_base"]
    del eng.table["switch.mpc_heating_usual_control"]
    assert not eng.run_cycle()["usual"]["active"]


def test_a_cold_house_asks_to_turn_the_switch_off(monkeypatch):
    eng = CendeEngine(time.time())
    eng.table["climate.kitchen"].attributes["current_temperature"] = 20.8
    eng.table["climate.kids_room"].attributes["current_temperature"] = 20.8
    eng.table["sensor.office_temperature"].state = "17.0"
    eng.table["switch.mpc_heating_usual_control"] = S("switch.mpc_heating_usual_control", "on")
    assert eng.run_cycle()["usual"]["active"]
    eng._act["usual"]["cold_since"] = time.time() - 4 * 3600
    eng.table["climate.kids_room"].attributes["current_temperature"] = 20.8
    assert eng.run_cycle()["usual"]["active"]                           # the office is cold, but has no thermostat
    assert eng._act["usual"]["cold_since"] is None
    eng.table["climate.kids_room"].attributes["current_temperature"] = 19.4
    eng._act["usual"]["cold_since"] = time.time() - 4 * 3600
    out = eng.run_cycle()["usual"]
    assert (out["active"], out["turn"], out["why"]) == (False, False, "cold")
    assert eng._act["notify"][-1][0] == "mpc_heating_usual"
