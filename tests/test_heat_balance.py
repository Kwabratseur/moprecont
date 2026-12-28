"""Where the heat goes: what the fit, the filter and the balance are told, and what is left unexplained."""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moprecont import appliances, fitdata, fitpipe, forecast, heatflows, network, week
from moprecont import plan as plan_mod
from moprecont.engine import EngineCore

mc = plan_mod.mc
ROOMS = [
    {"id": "living", "name": "Living room", "floor": 0, "envelope": 14.0, "emitter": 80.0, "neighbours": ["hall"]},
    {"id": "bed", "name": "Bedroom", "floor": 1, "envelope": 9.0, "emitter": 40.0, "neighbours": ["hall"]},
    {"id": "hall", "name": "Hall", "floor": 0, "envelope": 5.0, "emitter": 30.0, "controlled": False},
    {"id": "study", "name": "Study", "floor": 1, "envelope": 5.0, "emitter": 0.0, "controlled": False},
]


@pytest.fixture
def house():
    mc.configure({"zones": ROOMS, "attic": False, "floor_envelope": 10.0, "calibration": 2.0})
    yield mc.default_params()


def plant(**kw):
    return dict(mc.DEFAULT_PLANT, UA=[80.0, 40.0], UA_p=[30.0, 0.0], leak=0.0, **kw)


# ---------- the heat of the heating system over the rooms
def test_all_heat_ends_up_in_a_room(house):
    Tz, valve = np.tile([20.0, 18.0, np.nan, 19.0], (4, 1)), np.array([[1, 0], [1, 0], [0, 0], [0, 0]], float)
    q = mc.split_heat(plant(), [900.0, 4000.0, 400.0, 3000.0], np.full(4, 35.0), Tz, valve)
    assert q.sum(axis=1) == pytest.approx([900, 4000, 400, 3000])
    assert (q >= 0).all() and (q[:, 3] == 0).all()                       # a room without a radiator gets none
    assert q[0, 1] == 0 and q[2, :2].sum() == 0                          # little heat: the open valves and the radiators without one
    assert q[1, 1] > 0 and (q[3, :2] > q[3, 2] * .5).all()               # more than those can give: the "idle" ones gave it too
    cold = mc.split_heat(plant(), [500.0], [15.0], [[20.0, 20.0, 20.0, 20.0]], [[1.0, 1.0]])[0]
    assert cold.sum() == pytest.approx(500) and np.isfinite(cold).all()


def test_radiators_that_say_idle_are_no_loss(house):
    n = 96 * 4
    rng = np.random.default_rng(2)
    valve = (rng.random((n // 8, 2)) < .5).astype(float).repeat(8, axis=0)
    data = {"dhw": np.zeros(n), "Pel": np.full(n, 900.0), "T_o": np.full(n, 5.0), "sup_sp": np.full(n, 40.0), "valve": valve,
            "Tz": np.tile([20.0, 20.0, 20.0, 20.0], (n, 1)), "S": np.zeros(n), "Tw_meas": np.full(n, 38.0)}
    pl = plant(stooklijn=[-2.0, 1.0, 0.0])
    dT = 38.0 - 20.0
    data["Qhp"] = (valve * [80.0, 40.0]).sum(axis=1) * dT + 30.0 * dT                                  # the hall has no valve
    fitted, info = mc.fit_plant(data, pl)
    assert info["emitter_used"] and fitted["q_loss"] < 30
    assert mc.measured_emitter_heat(fitted, data)[8:-8].sum(axis=1).mean() == pytest.approx(data["Qhp"][8:-8].mean(), rel=.05)
    old = fitpipe.plant_from_json({"q_loss": 800.0}, mc.DEFAULT_PLANT, mc.NC)
    assert old["q_loss"] == mc.DEFAULT_PLANT["q_loss"] == 250.0          # what older versions learned does not come back


def test_the_fit_does_not_hide_the_heat_loss_in_constants(house):
    """A week of the same weather: a loss that is too small and constants that take heat away look alike."""
    truth = dict(house, k_env=house["k_env"] * 1.5, b=np.array([60.0, -60.0, 40.0, -40.0]))
    n, t = 96 * 7, np.arange(96 * 7)
    d = {"T_o": 6 + 1.5 * np.sin(2 * np.pi * t / 96), "S": np.zeros(n), "I": np.full(n, 400.0), "Qv": np.full(n, 60.0),
         "Qrad": np.tile([900.0, 420.0, 200.0, 0.0], (n, 1)) * (1 + .3 * np.sin(2 * np.pi * t / 40))[:, None]}
    d["T_att"] = d["T_o"].copy()
    d["Tz"] = np.full((n, mc.NZ), 20.0)
    d["Tz"][1:] = mc.segment_sim(mc.build_system(truth), truth, d, np.array([0]), n - 1)[0]
    p, _ = mc.fit_building(d, iters=20)
    keep = mc.HOUSE_B_SIGMA
    try:
        mc.HOUSE_B_SIGMA = 1e9                                           # as it was: every room on its own
        loose, _ = mc.fit_building(d, iters=20)
    finally:
        mc.HOUSE_B_SIGMA = keep
    assert abs(p["b"].sum()) < abs(loose["b"].sum())
    assert abs(mc.model_h(p) - mc.model_h(truth)) < abs(mc.model_h(loose) - mc.model_h(truth))


# ---------- the filter
def filtered(p, readings, **kw):
    est = mc.Estimator(p, **{k: v for k, v in kw.items() if k != "step"})
    est.init(np.full(mc.NZ, 20.0))
    if "step" in kw:
        est.set_resolution(kw["step"])
    out = []
    for y in readings:
        est.step(5.0, 5.0, np.zeros(mc.NZ), y)
        out.append(est.T[:mc.NZ])
    return np.array(out), est


def test_a_sensor_in_the_sun_does_not_move_the_house(house):
    good = np.full((40, mc.NZ), 20.0)
    bad = good.copy()
    bad[30, 2] = 28.0
    a, _ = filtered(house, good)
    b, _ = filtered(house, bad)
    assert abs(b[30, 2] - a[30, 2]) < 2.0 and abs(b[-1] - a[-1]).max() < 0.8
    stays = good.copy()
    stays[20:, 2] = 23.0                                                 # it stays warm: then it is true, and it is followed
    assert filtered(house, stays)[0][-1, 2] == pytest.approx(23.0, abs=.4)


def test_a_sensor_of_whole_degrees_is_trusted_less(house):
    est = mc.Estimator(house)
    est.set_resolution([0.1, 0.0, 1.0, np.nan])
    r = np.sqrt(np.diag(est.R))
    assert r[1] == r[3] == pytest.approx(est.r_meas) and r[0] == pytest.approx(est.r_meas, rel=.05) and r[2] > 2 * est.r_meas


# ---------- outside and the attic
def test_the_forecast_starts_at_the_thermometer():
    now = 1_800_000_000
    grid = now + np.arange(96 * 2) * 900.0
    attrs = {"forecast": [{"datetime": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now + 3600 * h)), "temperature": 10.0} for h in range(48)]}
    t = forecast.weather_to_t_out(attrs, grid, measured=8.0)
    assert t[0] == pytest.approx(8.0) and t[24] == pytest.approx(10 - 2 * np.exp(-1), abs=.01) and t[-1] == pytest.approx(10, abs=.01)
    assert forecast.weather_to_t_out(attrs, grid)[0] == 10 and forecast.weather_to_t_out(attrs, grid, measured=-30.0)[0] == 5
    inp = forecast.make_forecast_inputs(grid, t, np.full(len(grid), .3), np.zeros(len(grid)))
    assert (inp["T_att"] == inp["T_o"]).all()                            # as in the fit: without an attic the roof sees the outdoor air


# ---------- appliances linked to a room
def link(name, zone, w, dk, entity=None, **kw):
    return dict({"appliance": name, "zone": zone, "kind": "power", "dir": "warm", "delta_k": dk, "entity": entity or f"sensor.{name}", "w": w,
                 "on": True, "min_w": 20.0}, **kw)


def test_an_appliance_gives_its_heat_once():
    links = [link("tv", "living", 120.0, .3), link("tv", "bed", 120.0, .1), link("pc", "study", 400.0, 1.0)]
    Iz, moved = appliances.zone_heat(links, ["living", "bed", "hall", "study"], [50.0] * 4)
    assert Iz == pytest.approx([90, 30, 0, 400]) and moved == pytest.approx(520)
    fit = appliances.fit_links(links, {r["id"]: r["name"] for r in ROOMS})
    assert [(f["room"], f["share"]) for f in fit] == [("Living room", .75), ("Bedroom", .25), ("Study", 1.0)]
    assert appliances.fit_links([link("fan", "bed", 30.0, -.4, dir="koel")], {"bed": "Bedroom"}) == []


def test_the_fit_knows_the_same_appliance_heat_as_the_plan(house):
    end, st = 1_800_000_000, lambda e, v: [(end - 9 * 86400 + 1800 * k, v if not callable(v) else v(k), {}) for k in range(9 * 48)]
    cfg = {"t_out": "s.out", "internal_gains": ["s.el"], "hp_capacity_kw": "s.q", "hp_outlet": "s.w", "hp_compressor": "s.c"}
    h = {"zones": [{"name": "Living room", "climate": None}, {"name": "Bedroom", "climate": None}],
         "uncontrolled": [{"name": "Hall", "sensor": "s.h"}, {"name": "Study", "sensor": "s.s"}], "rooms": ROOMS,
         "appliance_links": [{"entity": "s.pc", "room": "Study", "share": 1.0, "min_w": 50.0}]}
    rows = {"s.out": st("", "5.0"), "s.el": st("", "700"), "s.h": st("", "19"), "s.s": st("", "21"), "s.q": st("", "2.0"), "s.w": st("", "35"),
            "s.c": st("", "40"), "s.pc": st("", lambda k: "400" if k % 2 else "8")}
    assert ("A#0", "s.pc") in [(k, e) for k, e, _m in week.week_spec(cfg, h)]
    w = week.build_week(rows, cfg, h, end)
    assert "A#0" not in w and set(np.unique(w["Iz|Study"])) == {0.0, 400.0}          # standby is not heat of the room
    for z in ("Living room", "Bedroom"):
        w[f"{z}|T"], w[f"{z}|sp"], w[f"{z}|valve"] = (np.full(len(w["grid"]), v) for v in (20.0, 20.0, 1.0))
    d = fitdata.build(w, cfg, h, mc, dict(mc.DEFAULT_PLANT))
    assert d["Iz"].shape == (len(w["grid"]), mc.NZ) and d["Iz"][:, :3].sum() == 0
    assert set(np.unique(d["I"])) == {300.0, 700.0} and (d["I"] + d["Iz"].sum(axis=1) == 700).all()
    d["Qrad"], quiet = np.zeros((len(d["I"]), mc.NZ)), dict(d, Iz=None)
    quiet["Qrad"] = d["Qrad"]
    sysd, at = mc.build_system(house), np.array([0])
    more = mc.segment_sim(sysd, house, d, at, 96)[0, -1] - mc.segment_sim(sysd, house, quiet, at, 96)[0, -1]
    assert more[3] > .5 > more[0]


# ---------- the balance
def test_only_what_stays_all_day_is_unexplained():
    s = heatflows.split_rest
    assert s(900, None) == {"stored": 900, "outside": 0.0, "unexplained": 0.0}       # no history yet
    assert s(900, -200) == {"stored": 900, "outside": 0.0, "unexplained": 0.0}       # it goes in now, over the day it came out
    assert s(900, 250) == {"stored": 650, "outside": 0.0, "unexplained": 250}
    assert s(900, 250, outside=200) == {"stored": 650, "outside": 200, "unexplained": 50}
    assert s(-100, -250, outside=200) == {"stored": 0, "outside": 0.0, "unexplained": -100}
    for rest, lasting in ((900, 250), (-700, -80), (50, 400), (0, 10)):
        assert sum(s(rest, lasting, 120).values()) == pytest.approx(rest)


def test_the_network_shows_what_the_filter_was_told(house):
    est = mc.Estimator(house)
    est.init(np.full(mc.NZ, 20.0))
    est.x[mc.NX:] = [10.0, -20.0, 5.0, 0.0]
    inp = {"T_o": 5.0, "T_att": 5.0, "S": 0.0, "I": 300.0, "Qv": 60.0, "Iz": np.array([0, 0, 0, 400.0])}
    nodes = network.build_network(mc, house, plant(), est, inp, ROOMS, Q0=[500.0, 200.0, 150.0, 0.0])["nodes"]
    n = {q["zid"]: q["inputs"] for q in nodes[:mc.NZ]}
    assert (n["living"]["radiator"], n["hall"]["radiator"]) == (500, 150) and "radiator" not in n["study"]
    assert n["study"]["intern"] == pytest.approx(400 + house["kI"][0] * mc.INT_SHARE[3] * 300, abs=1)


# ---------- the engine
def test_the_filter_gets_the_measured_heat_of_the_last_hour(monkeypatch):
    from test_house_cende import CendeEngine, S
    now = [1_800_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    eng = CendeEngine(now[0])
    eng.run_cycle()
    out = eng.run_cycle()
    assert "error" not in out, out.get("error")
    told = eng._act["kalman_in"]
    assert told["ok"] and len(told["rooms"]) == mc.NZ
    assert sum(told["rooms"]) == pytest.approx(4300 - eng._plant["q_loss"], abs=5)     # the figure of the heat pump, not UA · dT
    assert out["network"]["nodes"][0]["inputs"]["radiator"] == told["rooms"][0]
    temps = eng._zone_readings()[0]
    eng.table["sensor.heat_pump_compressor_frequency"] = S("sensor.heat_pump_compressor_frequency", "0")
    eng.table["sensor.heat_pump_capacity"] = S("sensor.heat_pump_capacity", "0")
    eng.set_states(eng.table)
    half = []
    for _ in range(5):                                                                 # it stopped: the radiators go on for a while
        now[0] += 900
        eng._kalman_inputs(temps, 5.0, None)
        half.append(sum(eng._act["kalman_in"]["rooms"]))
    assert half[0] > half[1] > half[2] > 0 and half[-1] == 0


def test_making_hot_water_is_no_heat_for_the_rooms(monkeypatch):
    from test_house_cende import CendeEngine
    eng = CendeEngine(time.time())
    eng.run_cycle()
    eng._made = []
    monkeypatch.setattr(EngineCore, "_makes_hot_water", lambda self, cfg: True)
    q = eng._kalman_inputs(eng._zone_readings()[0], 5.0, None)
    assert q is not None and sum(eng._act["kalman_in"]["rooms"]) == 0
    monkeypatch.setattr(EngineCore, "_heat_now", lambda *a: None)                       # nobody measures the heat pump: the same
    eng._kalman_inputs(eng._zone_readings()[0], 5.0, None)
    assert sum(eng._act["kalman_in"]["rooms"]) == 0


def test_an_update_of_the_method_fits_once_and_replaces_the_old_model():
    from test_house_cende import CendeEngine
    eng = CendeEngine(time.time())
    eng._track["fitted"], eng._week = True, {"grid": np.arange(3.0)}
    eng._fit_new_method()
    assert eng._refit_pending == "nieuwe rekenwijze"
    eng._refit_pending = None
    eng._fit_new_method()
    assert eng._refit_pending is None                                                   # once, then the nights do it
    fresh = CendeEngine(time.time())
    fresh._week = {"grid": np.arange(3.0)}
    fresh._fit_new_method()
    assert fresh._refit_pending is None                                                 # never fitted: the first night does it


def test_the_live_balance_tells_storage_from_what_stays(monkeypatch):
    """The house has something over all day: that part is unexplained; a day that ends warmer went into the house."""
    import types
    from test_house_cende import CendeEngine
    from test_tap_signal import StatesView
    now = [1_800_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    eng = CendeEngine(now[0])
    eng.run_cycle()
    hass = types.SimpleNamespace(states=StatesView(eng.table))
    hf = eng.live_heatflows(hass)
    assert (hf["stored"], hf["outside"], hf["unexplained"]) == (hf["storage"], 0.0, 0.0)          # nothing to compare with yet
    ring = eng._act["past_ring"]
    ring["hf_rest"] = [[now[0] - 900 * k, 200.0] for k in range(96, 0, -1)]
    for r in eng.house["rooms"]:
        ring[f"{r['name']}|T"] = [[now[0] - 900 * k, 20.0] for k in range(97, -1, -1)]
    assert eng._lasting_rest(now[0]) == pytest.approx(200.0)
    hf = eng.live_heatflows(hass)
    lost = hf["gain_electric"] * max(1 - float(np.atleast_1d(eng._p["kI"])[0]), 0)
    assert hf["storage"] > 200 and hf["stored"] == pytest.approx(hf["storage"] - 200, abs=.2)
    assert hf["outside"] == pytest.approx(min(lost, 200), abs=.2) and hf["outside"] + hf["unexplained"] == pytest.approx(200, abs=.2)
    for r in eng.house["rooms"]:
        ring[f"{r['name']}|T"][-1][1] = 21.0                                                      # the whole house a degree warmer
    heavy = (eng._p["Cz"].sum() + eng._p["Cm"].sum()) / 86400
    assert eng._lasting_rest(now[0]) == pytest.approx(200 - heavy, abs=1)
    out = eng.run_cycle()
    assert "error" not in out and ring["hf_rest"][-1][0] > now[0] - 901                           # every cycle remembers its quarter


def test_the_roof_sees_the_outdoor_air_without_an_attic_sensor():
    from test_house_cende import CendeEngine, S
    eng = CendeEngine(time.time())
    grid = np.arange(96) * 900.0
    eng.cfg.pop("t_attic", None)
    eng.house["attic_sensors"] = []
    assert eng._attic_excess() == 0 and (eng._attic_excess(grid) == 0).all()
    eng.cfg["t_attic"], eng.house["attic_sensors"] = "sensor.attic", ["sensor.attic"]
    eng.table["sensor.attic"] = S("sensor.attic", str(eng._snum(eng.cfg["t_out"]) + 6.0))
    eng.set_states(eng.table)
    eng._week = {"T_att": np.full(50, 9.0), "T_o": np.full(50, 7.0)}
    ahead = eng._attic_excess(grid)
    assert eng._attic_excess() == pytest.approx(6) and ahead[0] == pytest.approx(6)              # its thermometer now ...
    assert ahead[24] == pytest.approx(2 + 4 * np.exp(-1), abs=.01) and ahead[-1] == pytest.approx(2, abs=.1)     # ... the mean of the week later


def test_a_temperature_that_cannot_be_is_no_reading():
    """A heat pump says once in a while that its tank is 97280 °C: seen for real, and read as a tank full of heat."""
    from test_house_cende import CendeEngine, S
    eng = CendeEngine(time.time())
    for told, reads in (("97280", None), ("-180000000", None), ("64.0", 64.0), ("-12.5", -12.5)):
        eng.table["sensor.x"] = S("sensor.x", told, unit_of_measurement="°C")
        eng.set_states(eng.table)
        assert eng._snum("sensor.x") == reads and (eng._get("sensor.x") is None) == (reads is None)
    eng.table["sensor.x"] = S("sensor.x", "97280", unit_of_measurement="W")
    eng.set_states(eng.table)
    assert eng._snum("sensor.x") == 97280 and eng._get("sensor.x") == "97280"
