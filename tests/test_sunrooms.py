"""The trial that learns which way the glass of a room looks (sunrooms.py), on a house whose windows are known."""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from surface_solar_load_statistics import CloudModel, SolarLoads, Surface

from moprecont import plan as plan_mod
from moprecont import sunrooms

mc = plan_mod.mc
WHERE = (52.2, 5.4)
NAMES = ["East", "South", "West", "Cellar"]
TRUE = {"East": 97.0, "South": 172.0, "West": 266.0}             # between the planes that are tried
FIELDS = [(30.0, 200.0, 4.0)]
START = 1772323200.0 - 3600                                      # 1 March 2026, midnight in the Netherlands


@pytest.fixture(autouse=True)
def dutch(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Amsterdam")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture(scope="module")
def world():
    """Eight weeks of a house: its rooms follow the building model, with the sun through windows that look east, south and west."""
    mc.configure({"zones": [{"id": n.lower(), "name": n, "floor": 0, "envelope": 8.0, "emitter": 60.0, "controlled": n != "Cellar"}
                            for n in NAMES], "attic": False, "floor_envelope": 5.0, "calibration": 1.0})
    p = mc.default_params()
    n = 56 * 96
    grid = START + 900.0 * np.arange(n + 96)
    rng = np.random.default_rng(4)
    weather = CloudModel.load("twenthe").generate(7, years=1)
    hour = (grid - grid[0]) / 3600.0 + 59 * 24 - 1
    ghi = np.interp(hour, np.arange(len(weather.ghi)) + 0.5, weather.ghi)
    t = (grid + 450.0).astype("datetime64[s]")
    glass = [Surface(k, 90.0, az, 3.0) for k, az in TRUE.items()]
    light = SolarLoads(*WHERE, glass)._work(glass, t, ghi)
    panel = [Surface("p", 30.0, 200.0, 20.0, "panel")]
    power = SolarLoads(*WHERE, panel)._work(panel, t, ghi)["p"]["load"] * 0.7          # panels do less than their figures
    sun = np.column_stack([light[k]["load"] if k in light else np.zeros(len(t)) for k in NAMES])
    N = len(grid)
    data = {"grid": grid, "T_o": 6 + 4 * np.sin(2 * np.pi * (hour - 9) / 24), "S": power, "I": np.full(N, 300.0), "Qv": np.full(N, 60.0),
            "Qrad": np.full((N, mc.NZ), 150.0), "Tz": np.zeros((N, mc.NZ))}
    data["T_att"] = data["T_o"]
    system = mc.build_system(p)
    rows, hv = mc.drive_rows(system, p, dict(data, S=np.zeros(N)))
    x, out = np.full(mc.NX, 20.0), np.empty((N, mc.NZ))
    for k in range(N):
        out[k] = x[:mc.NZ]
        extra = sun[k] + rng.normal(60, 60, mc.NZ)                                         # and people, of whom nobody knows
        x = system[0] @ x + rows[k] + system[1][:, 2:] @ (extra - hv[k] * x[:mc.NZ]) + (system.sun @ sun[k] if system.sun is not None else 0)
    data["Tz"] = np.round(out + rng.normal(0, 0.05, out.shape), 1)                         # a thermometer of 0.1 degree
    return p, data, power


def week(data, power, day):
    """The eight days the engine has on the morning after ``day`` days."""
    k = slice(max(0, (day - 8) * 96), day * 96 + 12)
    return {key: v[k] for key, v in data.items()}, power[k]


def run(world, days, **kw):
    p, data, power = world
    state = None
    for day in range(2, days + 1):
        d, w = week(data, power, day)
        state = json.loads(json.dumps(sunrooms.learn(state, mc, p, d, w, FIELDS, WHERE, NAMES, **kw)))      # as it is stored
    return state


def test_the_facing_of_known_windows_is_found(world):
    state = run(world, 56)
    got = {r["room"]: r for r in sunrooms.summary(state, NAMES)["rooms"]}
    for name, az in TRUE.items():
        r = got[name]
        assert abs((r["azimuth"] - az + 180) % 360 - 180) <= 20 and r["sure"] > 0.8, r
        assert r["area_m2"] == pytest.approx(3.0, rel=0.5)
        assert r["error"]["plane"] < r["error"]["panels"] and r["error"]["plane"] < r["error"]["no_sun"]
        assert r["verdict"] == "better"
    assert got["Cellar"]["area_m2"] < 0.3 and got["Cellar"]["verdict"] != "better"        # no window, nothing invented
    assert 1.2 < sunrooms.summary(state, NAMES)["scale"] < 1.7                             # the panels gave 0.7 of their figures
    assert len(json.dumps(state)) < 40000


def test_a_day_counts_once_and_is_judged_before_it_is_learned(world):
    p, data, power = world
    a = run(world, 9)
    d, w = week(data, power, 9)
    assert sunrooms.learn(json.loads(json.dumps(a)), mc, p, d, w, FIELDS, WHERE, NAMES) == a
    s = a["rooms"]["East"]
    assert s["days"] == len(s["judged"]) + sunrooms.MIN_LEARN
    assert sunrooms.summary(a, NAMES)["rooms"][0]["verdict"] == "learning"                 # a week says nothing yet
    # what the last day did cannot have helped to judge it
    b = run(world, 8)
    spoiled = dict(d, Tz=d["Tz"].copy())
    before = sunrooms.learn(json.loads(json.dumps(b)), mc, p, d, w, FIELDS, WHERE, NAMES)["rooms"]["East"]["judged"][-1]
    spoiled["Tz"][-60:, 0] += 1.0
    after = sunrooms.learn(json.loads(json.dumps(b)), mc, p, spoiled, w, FIELDS, WHERE, NAMES)["rooms"]["East"]["judged"][-1]
    assert before[0] == after[0] and before[5] != after[5]


def test_days_with_the_blind_down_or_without_a_thermometer_do_not_count(world):
    p, data, power = world
    d, w = week(data, power, 8)
    closed = {1: np.ones(len(w), bool)}
    d = dict(d, Tz=d["Tz"].copy())
    d["Tz"][:, 2] = np.nan
    state = sunrooms.learn(None, mc, p, d, w, FIELDS, WHERE, NAMES, closed)
    assert "East" in state["rooms"] and "South" not in state["rooms"] and "West" not in state["rooms"]


def test_the_panels_come_from_solcast():
    def st(entity_id, **a):
        return SimpleNamespace(entity_id=entity_id, attributes=a)
    states = [st("sensor.solcast_pv_forecast_roof", azimuth=160, tilt=30, capacity=4), st("sensor.other", azimuth=1, tilt=2, capacity=3),
              st("sensor.solcast_pv_forecast_shed", azimuth=-170, tilt=13, capacity=2), st("sensor.solcast_x", azimuth="?", tilt=1)]
    assert sunrooms.panels(states, 52) == ([(13.0, 170.0, 2.0), (30.0, 200.0, 4.0)], True)
    assert sunrooms.panels([], 52) == ([(35.0, 180.0, 1.0)], False) and sunrooms.panels(None, -33)[0][0][1] == 0.0


def _hours():
    """What a simulated house plans and is told to do, over a few hours."""
    from bench import local_house, replay
    h, took, told = local_house.LocalHouse(days=6, history=5 * 96, learns=True), [], []
    with replay.sim_clock() as clk:
        h.warm_up(clk)
        for k in range(10):
            clk["t"] = h.now()
            if k % 4 == 0:
                h.memory.refresh(h.now())
            h.plan()
            told.append([(k, v.get("sp_now")) for k, v in h.out["zones"].items()] + [h.out.get("supply_sp")])
            took.append(h.out["learning"].get("sun_rooms"))
            h.record()
            h.advance()
    return h, took, told


def test_in_a_house_it_watches_and_changes_nothing(monkeypatch):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    h, seen, told = _hours()
    last = seen[-1]
    from moprecont import debuglog
    text = h.debug_report()
    assert "steers nothing" in text and ": looks " in text and last["rooms"][0]["room"] + ": looks" not in text and debuglog._sun_lines(None) == []
    assert last["trial"] and last["rooms"] and {r["verdict"] for r in last["rooms"]} == {"learning"}, last
    assert all(r["days"] >= 2 for r in last["rooms"])
    from moprecont.engine import EngineCore
    monkeypatch.setattr(EngineCore, "_sun_rooms", lambda self, cfg: None)
    assert _hours()[2] == told                                        # the same house without the trial is told the same


def test_a_failure_stays_inside(monkeypatch):
    from bench import local_house, replay
    asked = []
    monkeypatch.setattr(sunrooms, "learn", lambda *a, **k: asked.append(1) or 1 / 0)
    h = local_house.LocalHouse(days=6, history=5 * 96, learns=True)
    with replay.sim_clock() as clk:
        h.warm_up(clk)
        clk["t"] = h.now()
        h.memory.refresh(h.now())
        h.plan()
    assert h.out["learning"]["sun_rooms"] is None and h.out["zones"] and asked
