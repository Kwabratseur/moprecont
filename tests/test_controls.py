"""The one table of HeatMind's controls, and what a simulation case can do with them."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay  # noqa: E402
from moprecont import const, controls, simcase  # noqa: E402

BAND, NIGHT = "number.mpc_heating_band", "switch.mpc_heating_nachtverlaging"


def test_the_table_has_every_control_and_starts_within_its_own_limits():
    named = {v for k, v in vars(const).items() if k.startswith("ENT_") and isinstance(v, str) and "sensor." not in v} | set(const.ENT_EV_DAYS)
    assert named <= set(controls.ALL)
    for entity, what in controls.ALL.items():
        assert controls.check(entity, what["default"]) == what["default"] and what["name"], entity
    assert controls.definition(controls.ZONE_PREF + "living_room")["max"] == 25 and controls.definition("light.kitchen") is None


@pytest.mark.parametrize("entity,value", [
    (BAND, 9), (BAND, "x"), (BAND, True), (BAND, float("nan")), (NIGHT, "maybe"), ("select.mpc_heating_profiel", "Turbo"),
    ("time.mpc_heating_nacht_start", "25:00"), ("time.mpc_heating_nacht_start", None), ("light.kitchen", "on"), (["x"], 1)])
def test_a_wrong_value_is_refused(entity, value):
    with pytest.raises(controls.ControlError):
        controls.check(entity, value)


def case(**goals):
    return simcase.normalize_case({"goals": goals})


def test_a_case_keeps_controls_schedules_curve_and_learning():
    block = {"days": [True] * 5 + [False] * 2, "from": "22:30", "until": "06:30", "setpoint": 17}
    raw = {"controls": {BAND: "0.5", NIGHT: True}, "schedules": {"kitchen": [block], "study": []},
           "heating_curve": {"at_minus_10": 45, "at_15": 28}, "learn_days": 1}
    one = case(**raw)
    assert one["goals"]["controls"] == {BAND: 0.5, NIGHT: "on"} and one["goals"]["schedules"] == {"kitchen": [block]}
    assert simcase.normalize_case(one) == one and simcase.case_digest(one) != simcase.case_digest(case())
    empty = simcase.normalize_case({**one, "goals": {**one["goals"], "controls": {}, "schedules": {}, "heating_curve": None, "learn_days": 0}})
    assert empty == case()                       # nothing set is the case as it always was, so older tests still compare


@pytest.mark.parametrize("goals,why", [
    ({"controls": {"light.kitchen": "on"}}, "not a control"), ({"controls": {BAND: 7}}, "between 0 and 3"), ({"controls": []}, "object"),
    ({"controls": {"number.mpc_heating_battery_safety": 30}}, "devices.battery.safety_pct"), ({"controls": {"select.mpc_heating_ev_mode": "now"}}, "devices.ev"),
    ({"controls": {"switch.mpc_heating_tapwater_plan": "on"}}, "devices.dhw"), ({"controls": {"number.mpc_heating_voorkeur_kitchen": 19}}, "goals.setpoints"),
    ({"controls": {"switch.mpc_heating_active": "on"}}, "nothing in a replay"), ({"schedules": {"kitchen": [{"days": [True] * 7}]}}, "a block has"),
    ({"schedules": {"kitchen": [{"days": [1] * 7, "from": "22:00", "until": "06:00", "setpoint": 18}]}}, "seven booleans"),
    ({"schedules": {"kitchen": [{"days": [True] * 7, "from": "22:00", "until": "06:00", "setpoint": 40}]}}, "outside 5-28"),
    ({"heating_curve": {"at_minus_10": 30, "at_15": 40}}, "not colder"), ({"learn_days": 1.5}, "whole number")])
def test_a_case_says_what_is_wrong(goals, why):
    with pytest.raises(ValueError, match=why):
        case(**goals)


def test_a_control_of_a_device_goes_with_that_device():
    with pytest.raises(ValueError, match="devices.cooling"):
        simcase.normalize_case({"goals": {"controls": {"select.mpc_heating_cv_modus": "Koelen"}}, "devices": {"cooling": {"enabled": True}}})


def test_a_schedule_runs_past_midnight_on_its_own_days():
    weekdays = case(schedules={"kitchen": [{"days": [True] * 5 + [False] * 2, "from": "22:30", "until": "06:30", "setpoint": 17}]})
    at = lambda day, clock: simcase.scheduled(weekdays, "kitchen", 21.0, day, int(clock[:2]) * 60 + int(clock[3:]))
    assert [at(0, "22:29"), at(0, "22:30"), at(1, "06:29"), at(1, "06:30")] == [21.0, 17, 17, 21.0]
    assert [at(5, "03:00"), at(5, "23:00"), at(0, "03:00")] == [17, 21.0, 21.0]      # Friday's night ends on Saturday, Sunday has none
    assert simcase.scheduled(weekdays, "study", 20.0, 0, 1380) == 20.0


def test_the_heating_curve_is_a_line_with_two_ends():
    curve = case(heating_curve={"at_minus_10": 45, "at_15": 30})
    assert [simcase.curve_supply(curve, t) for t in (-20, -10, 2.5, 15, 25)] == [45, 45, 37.5, 30, 30] and simcase.curve_supply(case(), 0) is None


def run(k, **goals):
    """The states and the plan of one hour of a replay."""
    eng, Y, one = replay.ReplayEngine(), replay.synthetic_year(3, 3600, 1), case(**goals)
    eng.t0 = replay.START
    with replay.sim_clock() as clk:
        out, _ = replay.run_one(eng, clk, Y, k, 3600, one)
    assert "error" not in out
    return eng, out, Y


def test_every_control_at_its_start_changes_nothing_and_a_changed_one_does():
    _, plain, Y = run(30)
    standard = {e: what["default"] for e, what in simcase.case_controls().items()}
    _, same, _ = run(30, controls=standard)
    assert same["kpi"]["cost_plan"] == plain["kpi"]["cost_plan"] and same["setpoints"] == plain["setpoints"]
    eng, warm, _ = run(30, controls={"number.mpc_heating_offset": 1.0}, heating_curve={"at_minus_10": 50, "at_15": 30})
    assert eng.table["number.mpc_heating_offset"].state == "1.0" and eng.table["number.mpc_heating_offset"].attributes["max"] == 2
    assert float(eng.table["sensor.boiler_setpoint"].state) == simcase.curve_supply(case(heating_curve={"at_minus_10": 50, "at_15": 30}), float(Y["t_out"][30]))
    assert warm["setpoints"]["kitchen"] == pytest.approx(plain["setpoints"]["kitchen"] + 1.0)


def test_a_schedule_is_what_the_thermostat_shows():
    block = {"days": [True] * 7, "from": "05:00", "until": "08:00", "setpoint": 16.5}
    eng, _, _ = run(30, schedules={"kitchen": [block]})
    hour = __import__("time").localtime(replay.START + 30 * 3600).tm_hour
    assert eng.table["climate.kitchen"].attributes["temperature"] == (16.5 if 5 <= hour < 8 else 21.0)
    assert eng.table["climate.bedroom"].attributes["temperature"] == 21.0
