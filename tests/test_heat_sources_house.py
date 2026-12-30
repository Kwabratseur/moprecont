"""A whole house on each kind of heat source: from what its sensors say to the week, the fit, the plan and every page."""
import json
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay  # noqa: E402
from moprecont import fitdata, fitpipe, publish, week  # noqa: E402
from moprecont import sources as S  # noqa: E402
from moprecont.plan import mc  # noqa: E402

DAYS = 8
NOW = 1_737_000_000 // 900 * 900
BARE = ("hp_power", "hp_capacity_kw", "hp_outlet", "hp_compressor", "supply_setpoint", "supply_baseline", "dhw_tank", "dhw", "master")


def engine(heat, **cfg):
    data = {k: v for k, v in replay.DATA.items() if k not in BARE}
    data = {**data, "house": {**data["house"], "heat_source": heat}, **cfg}
    eng = replay.ReplayEngine(data)
    eng.t0 = NOW
    return eng


@pytest.fixture(scope="module")
def truth():
    """Eight winter days of a house with thermostats that switch on and off: what it really used and how warm it was."""
    eng = engine("gas_boiler")
    p, plant = dict(eng._p), {**eng._plant, "q_max": 12000.0}
    n, t = DAYS * 96, NOW - DAYS * 86400 + 900 * np.arange(DAYS * 96)
    rng = np.random.default_rng(4)
    hour = (t / 3600.0) % 24
    T_o = 3.0 + 3.0 * np.sin((hour - 9) / 24 * 2 * np.pi) + np.repeat(rng.normal(0, 2, DAYS), 96)
    sun = np.maximum(np.sin((hour - 8) / 9 * np.pi), 0) * np.repeat(rng.uniform(100, 1200, DAYS), 96)
    inp = {"T_o": T_o, "T_att": T_o + 3, "S": sun, "I": np.full(n, 350.0), "Qv": np.full(n, 120.0)}
    want = np.where((hour[:, None] > 6) & (hour[:, None] < 22), [20.5, 20.0, 18.0, 19.0], [17.0, 17.0, 16.5, 16.0])
    res = mc.simulate(mc.build_system(p), p, plant, np.full(mc.NX, 18.0), np.zeros(mc.NZ), inp, want, np.full(n, 55.0))
    q = res["Q"].sum(axis=1) + res["Qp"].sum(axis=1)
    return {"t": t, "T": res["T"][:-1], "q": np.where(q > 20, q + 250.0, 0.0), "Q": res["Q"], "sp": want, "T_o": T_o, "sun": sun}


def rows(eng, truth, says=False, **sensors):
    """What the recorder of that house holds; ``sensors`` {config key: values}, ``says``: thermostats with an hvac_action."""
    out, t = {}, truth["t"]
    for z, zone in enumerate(eng.house["zones"]):
        i = [r["name"] for r in eng.house["rooms"]].index(zone["name"])
        out[zone["climate"]] = [(t[k], "heat", {"current_temperature": round(truth["T"][k, i], 1), "temperature": truth["sp"][k, z],
                                                **({"hvac_action": "heating" if truth["Q"][k, z] > 20 else "idle"} if says else {})})
                                for k in range(len(t))]
    for room in eng.house.get("uncontrolled", []):
        i = [r["name"] for r in eng.house["rooms"]].index(room["name"])
        out[room["sensor"]] = [(t[k], round(truth["T"][k, i], 1), {}) for k in range(len(t))]
    for key, values in {"t_out": truth["T_o"], "solcast_now": truth["sun"], "price": np.full(len(t), .3), **sensors}.items():
        out[eng.cfg[key]] = [(a, v, {}) for a, v in zip(t, values)]
    return out


def learned(eng, truth, **kw):
    eng.set_states(eng.table)
    w = week.build_week(rows(eng, truth, **kw), eng._with_units(eng.cfg), eng.house, NOW, DAYS)
    d = fitdata.build(w, eng.cfg, eng.house, mc, dict(eng._plant))
    return w, d


def meter(truth, eta=.92, per=S.GAS_KWH_M3, start=8123.0):
    """A counter: what was used up to each moment, in thousandths."""
    used = np.concatenate([[0.0], np.cumsum(truth["q"][:-1]) * .25 / 1000 / eta / per])
    return np.round(start + used, 3)


KINDS = {
    "gas meter": ("gas_boiler", {"source_meter": "sensor.gas"}, "m³", lambda x: {"source_meter": meter(x)}, "meter", .05),
    "gas in kWh": ("gas_boiler", {"source_meter": "sensor.gas"}, "kWh", lambda x: {"source_meter": meter(x, per=1.0)}, "meter", .05),
    "gas flow": ("gas_boiler", {"source_meter": "sensor.gas"}, "m³/h", lambda x: {"source_meter": x["q"] / .92 / 9770}, "meter", .02),
    "heat meter": ("district", {"source_meter": "sensor.heat"}, "GJ", lambda x: {"source_meter": meter(x, 1.0, 1000 / 3.6)}, "meter", .05),
    "burner level": ("gas_boiler", {"source_level": "sensor.level", "source_max_kw": 12.0}, None, lambda x: {"source_level": x["q"] / 120}, "level", .02),
    "electric kWh meter": ("electric_boiler", {"source_meter": "sensor.boiler"}, "kWh", lambda x: {"source_meter": meter(x, 1.0, 1.0)}, "electric", .08),
    "electric power": ("electric_boiler", {"hp_power": "sensor.boiler_power"}, "kW", lambda x: {"hp_power": (x["q"] + 50) / 1000}, "electric", .02),
}


@pytest.mark.parametrize("kind", KINDS)
def test_the_heat_of_every_source_is_known(truth, kind):
    heat, cfg, unit, sensors, how, off = KINDS[kind]
    eng = engine(heat, **cfg)
    for e in cfg.values():
        if isinstance(e, str):
            eng.table[e] = replay.S(e, "1", **({"unit_of_measurement": unit} if unit else {}))
    w, d = learned(eng, truth, **sensors(truth))
    assert d["heat_source"] == how == S.methods(eng._with_units(eng.cfg))[0]
    k = slice(96, -4)
    assert d["Qhp"][k].sum() == pytest.approx(truth["q"][k].sum(), rel=off)
    assert np.corrcoef(d["Qhp"][k], np.interp(d["grid"][k], truth["t"], truth["q"]))[0, 1] > .85
    if heat != "electric_boiler":
        assert "P" not in w and not np.nan_to_num(d["Pel"][k]).any()


@pytest.mark.parametrize("cfg", [{}, {"source_on": "binary_sensor.flame"}])
def test_a_boiler_without_any_meter_still_gives_a_model(truth, cfg):
    """Issue 181: thermostats that only show a temperature and a setpoint. The heat follows from how far they are open."""
    eng = engine("gas_boiler", heat_nominal_w=float(truth["q"].max()), **cfg)
    _, d = learned(eng, truth, **({"source_on": np.where(truth["q"] > 0, "on", "off")} if cfg else {}))
    assert d["Qhp"].sum() * .25 / 1000 > 50 and (d["valve"] > 0).any()
    out = fitpipe.run(mc, d, eng._p, dict(eng._plant), fitdata.caps(eng.cfg), dict(eng.cfg), {"fitted": False}, "test", now=NOW)
    assert not out.get("error") and out.get("p_new") is not None, out


def test_a_gas_meter_teaches_the_model(truth):
    eng = engine("gas_boiler", source_meter="sensor.gas")
    _, d = learned(eng, truth, source_meter=meter(truth))
    out = fitpipe.run(mc, d, eng._p, dict(eng._plant), fitdata.caps(eng.cfg), dict(eng.cfg), {"fitted": False}, "test", now=NOW)
    assert out.get("accepted"), {k: out.get(k) for k in ("error", "reason", "val_new", "val_old", "accepted")}


def test_no_heating_and_a_dead_sensor_are_told_apart(truth):
    summer = {**truth, "T": truth["T"] * 0 + 24.0, "q": truth["q"] * 0, "Q": truth["Q"] * 0}
    said = []
    for key, cfg in ((None, {}), ("source_level", {"source_level": "sensor.level"})):
        eng = engine("gas_boiler", **cfg)
        _, d = learned(eng, summer, **({key: ["unavailable"] * len(truth["t"])} if key else {}))
        said.append(fitpipe.run(mc, d, eng._p, dict(eng._plant), fitdata.caps(eng.cfg), dict(eng.cfg), {"fitted": False}, "test", now=NOW)["error"])
    assert "niet gestookt" in said[0] and "geen waarden" in said[1]


def test_a_combi_boiler_that_burns_for_a_tap_does_not_heat_the_rooms(truth):
    eng, tap = engine("gas_boiler", source_meter="sensor.gas", source_on="binary_sensor.flame"), np.zeros(len(truth["t"]))
    tap[np.flatnonzero(truth["q"] == 0)[2::6]] = 1
    assert tap.sum() > 5
    w, d = learned(eng, truth, says=True, source_meter=meter({**truth, "q": truth["q"] + tap * 9000}), source_on=np.where((truth["q"] > 0) | (tap > 0), "on", "off"))
    assert (d["dhw"][np.interp(d["grid"], truth["t"], tap) == 1] == 1).mean() > .9 and d["dhw"].mean() < .1
    assert w["dhw_frac"].sum() > 5


# ------------------------------------------------------------------ a counter as power
def test_a_counter_becomes_power():
    t = np.arange(0, 7200, 300.0)
    p = S.counter_power([(a, 100 + a / 3600 * 6) for a in t], [3600.0, 5000.0])
    assert p == pytest.approx([6.0, 6.0], abs=.7)
    # silence, then a step: used just before it was told, not in the hours of silence
    quiet = [(a, 5.0) for a in t] + [(7200 + 300 * k, 5.0 + .1 * k) for k in range(1, 6)]
    p = S.counter_power(quiet, np.arange(900, 9000, 900.0))
    assert p[:6].max() == 0 and p[7:].max() > 1.0
    # a daily counter that starts again at zero, and a glitch in between
    p = S.counter_power([(0, 9.0), (300, 9.1), (600, 0.1), (900, None), (1200, .2)], [300.0])
    assert p[0] == pytest.approx(.3 * 4, rel=.4)
    assert S.counter_now([(0, 1.0)], 10) is None and S.counter_now([(0, 1.0), (300, 1.1), (600, 1.2)], 610) == pytest.approx(1.2)
    assert S.counter_now([(0, 1.0), (300, 1.1), (600, 1.2)], 3000) == 0


def test_units_and_prices():
    gas, heat = ({"house": {"heat_source": h}} for h in ("gas_boiler", "district"))
    assert S.meter_kind(gas, "m³") == ("total", 9.77) and S.meter_kind(gas) == ("total", 9.77)
    assert S.meter_kind(heat)[1] == pytest.approx(277.8, abs=.1) and S.meter_kind(heat, "kW") == ("power", 1000.0)
    assert S.meter_kind(gas, "°C") == (None, 0.0)
    assert S.price_per_kwh("EUR/m³") == pytest.approx(1 / 9.77) and S.price_per_kwh("€/GJ") == pytest.approx(.0036)
    assert S.price_per_kwh("EUR/kWh") == S.price_per_kwh(None) == 1.0
    assert S.fixed_price({**gas, "fuel_price": 1.5}) == pytest.approx(1.5 / 9.77) and S.fixed_price({}) is None
    assert S.watts(2.5, "kW") == 2500 and S.watts(2.5, "W") == 2.5 and S.watts(2.5, None, 1000.0) == 2500


def test_the_old_ways_of_saying_it_still_work():
    tank = {"extras": {"boiler": {"entity": "number.tank_setpoint"}}}
    assert S.space(tank)["type"] == "heat_pump"                        # a hot-water tank does not make a gas house
    assert S.space({"extras": {"boiler": {"entity": "climate.boiler"}}})["type"] == "gas_boiler"
    assert S.space({"heat_carrier": "gas", "gas_eta": .9})["eta"] == .9
    for model in ("monoblock", "split", "ventilation_hp"):
        assert S.resolve({"house": {"heat_source": model}})["space"]["type"] == "heat_pump"
    hp = {"eta": .4, "lift": 5.0, "UA": [1.0]}
    assert S.plant_for(hp, {}) == hp
    gas = S.plant_for(hp, {"house": {"heat_source": "gas_boiler"}, "source_max_kw": 24})
    assert (gas["carrier"], gas["q_max"], gas["cop_fixed"]) == ("gas", 24000.0, 1.0) and S.plant_for(gas, {})["eta"] == .4


# ------------------------------------------------------------------ now, the plan, and what the pages get
def cycle(heat, unit=None, state=None, **cfg):
    eng = engine(heat, **cfg)
    Y = replay.synthetic_year(1, 900)
    goals = replay.DEFAULT_GOALS
    with replay.sim_clock() as clk:
        clk["t"] = NOW
        case = replay.simcase.normalize_case(goals)
        replay.states_at(eng, NOW, Y, 70, 900, replay.simcase.legacy_goals(case), case)
        for e, s in (state or {}).items():
            eng.table[e] = replay.S(e, s, **({"unit_of_measurement": unit} if unit else {}))
        for k, zone in enumerate(eng.house["zones"]):
            eng.table[zone["climate"]].attributes.update(current_temperature=18.5, temperature=20.5, hvac_action="heating")
        eng.outlook = True
        out = eng.run_cycle()
        live = eng.build_live(True)
        data = {"plan": out, "live": live, "layout": [], "wrote": {}, "cycles": None}
        mpc = publish.mpc_json_payload(data, eng.cfg, True, now=NOW, params=eng._p, track=eng._track, ring=eng._act.get("past_ring"), events=[])
    assert "error" not in out, out.get("error")
    return eng, out, json.loads(json.dumps(mpc, default=float))


def test_a_gas_house_now_and_ahead():
    eng, out, mpc = cycle("gas_boiler", "m³/h", {"sensor.gas": "1.0"}, source_meter="sensor.gas", fuel_price=1.4)
    flows = eng.live_heatflows(types.SimpleNamespace(states=eng._live_states()))
    assert flows["source"]["heat_w"] == pytest.approx(9770 * .92, rel=.01) and flows["source"]["in_w"] == 9770
    assert flows["source"]["known_by"] == "meter" and flows["source"]["running"]
    text = json.dumps(flows)
    assert "Cv-ketel" in text and "Warmtepomp" not in text
    ahead = mpc["future"]
    burning = np.array(ahead["F"], float)
    assert burning.max() > 1000 and np.array(ahead["Qh"], float) == pytest.approx(burning * .92, abs=2)
    assert max(ahead["P"]) <= 100 and not any(ahead.get("cop") or [])                # only its pump uses electricity
    assert out["inp_series"]["price_gas"][0] == pytest.approx(1.4 / 9.77, abs=.001)
    assert mpc["system"]["heat"] == {**mpc["system"]["heat"], "type": "gas_boiler", "model": "gas_boiler", "carrier": "gas", "outdoor": False}


@pytest.mark.parametrize("heat,carrier", [("monoblock", "electricity"), ("split", "electricity"), ("ventilation_hp", "electricity"),
                                          ("electric_boiler", "electricity"), ("district", "heat"), ("gas_boiler", "gas")])
def test_every_source_plans(heat, carrier):
    _, out, mpc = cycle(heat)
    heat_ = mpc["system"]["heat"]
    assert (heat_["model"], heat_["carrier"], heat_["outdoor"]) == (heat, carrier, heat in ("monoblock", "split"))
    ahead = mpc["future"]
    assert max(ahead["Qh"]) > 1000 and any(v is not None for v in ahead.get("F") or []) == (carrier != "electricity")
    if heat == "electric_boiler":
        assert np.array(ahead["P"], float) == pytest.approx(np.array(ahead["Qh"], float) + 50, abs=2)
    cards = (out.get("outlook") or {}).get("days") or []
    assert cards and any((c.get("cost") or 0) != 0 or (c.get("kwh") or c.get("hp_kwh") or 0) for c in cards) or not cards


def test_a_boiler_with_only_thermostats_shows_heat():
    """Issue 181: the Sankey said 0 W of heating."""
    eng, _, _ = cycle("gas_boiler")
    now_ = eng.live_heatflows(types.SimpleNamespace(states=eng._live_states()))["source"]
    assert now_["heat_w"] == 6000 and now_["known_by"] == "nominal" and now_["in_w"] == pytest.approx(6000 / .92, abs=1)


def test_one_feed_in_price_for_everything():
    """The plan, the tap water and car, and the battery all count with the same price for solar power that is not used."""
    from moprecont import ensemble
    eng = engine("heat_pump")
    grid = NOW + 900 * np.arange(8)
    buy = np.linspace(.2, .4, 8)
    cfg = {k: v for k, v in eng.cfg.items() if k not in ("feed_in_entity", "feed_in_price", "export_price", "price_model")}
    assert np.allclose(eng._export_series({**cfg, "feed_in_price": .11}, grid, buy), .11)
    assert np.allclose(eng._export_series({**cfg, "export_price": .07}, grid, buy), .07), "the setting of older versions"
    assert np.allclose(eng._export_series({**cfg, "feed_in_entity": cfg["price"], "feed_in_price": .11}, grid, buy), buy)
    before = eng._sell_info = {"derived": False}
    eng._export_series({**cfg, "feed_in_entity": cfg["price"]}, grid, buy)
    assert eng._sell_info is before, "asking the price does not change what the pages say about it"
    paid = ensemble.solar_price(buy, [0, 0, 100, 100, 100, 100, 0, 0], {"feed_in_price": .11}, sell=np.full(8, .25))
    assert np.allclose(paid, [buy[0], buy[1], .25, .25, .25, .25, buy[6], buy[7]])


def test_heat_from_appliances_in_any_unit():
    """HeatMind issue 181: a gas meter among the appliances is no heat in the rooms, and 1.5 kW is not 1.5 W."""
    from types import SimpleNamespace
    from moprecont import companions
    assert [S.appliance_w(1.5, u) for u in ("kW", "W", None, "m³", "kWh", "GJ", "€")] == [1500.0, 1.5, 1.5, None, None, None, None]
    gains, unit = ["sensor.pc", "sensor.oven", "sensor.gas"], {"sensor.pc": "W", "sensor.oven": "kW", "sensor.gas": "m³"}
    eng = engine("gas_boiler", internal_gains=gains)
    eng.set_states(types.SimpleNamespace(get=lambda e: SimpleNamespace(state="2", attributes={"unit_of_measurement": unit[e]}) if e in unit else None,
                                         async_all=lambda *a: []))
    cfg = eng._with_units(eng.cfg)
    assert {e: cfg["units"][e] for e in gains} == unit
    said = {key: read((0, "2", {})) for key, _e, read in week.week_spec(cfg, eng.house) if key.startswith("I#")}
    assert (said["I#0"], said["I#1"]) == (2.0, 2000.0) and np.isnan(said["I#2"])
    fc = {"sensor.pc": [100.0, 100.0]}
    states = lambda e: SimpleNamespace(state="2", attributes={"unit_of_measurement": unit[e], **({"forecast": [{"time": NOW + 900 * i, "value": v} for i, v in enumerate(fc[e])]} if e in fc else {})})
    assert np.allclose(companions.internal_series(states, gains, NOW + 900 * np.arange(2), 0), 2100.0)


def test_a_house_that_never_said_what_heats_it_is_asked():
    from moprecont import health
    base = {"t_out": "sensor.out", "rooms": []}
    asked = lambda **c: "source_guess" in {x["id"] for x in health.report({**base, **c}, [], get_state=lambda e, attribute=None: None)["checks"]}
    assert asked() and asked(house={"heat_source": "monoblock"})
    assert not asked(hp_power="sensor.hp") and not asked(house={"heat_source": "gas_boiler"})
