"""A full engine cycle on a real house: the layout and entities of 'Cende' (the HeatMind
developer's home, names anonymised), so CI exercises the same shape of house that runs live.

Seven rooms on three floors (five with a thermostat, two predicted only), an air-to-water heat
pump with power/thermal/outlet/compressor and a writable supply setpoint, a master thermostat,
dynamic prices with a forecast, an hourly weather forecast, Solcast, a ventilation unit and
internal-gain sensors. Checks what a regression in the engine would break first: every room is
read, planned and logged, setpoints stay sane, health has no critical problems.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402

from moprecont.engine import EngineCore  # noqa: E402
from moprecont.house import StatesView, effective_config  # noqa: E402


class S:
    def __init__(self, entity_id, state, **attrs):
        self.entity_id, self.state, self.attributes = entity_id, state, attrs


class Entry:
    entry_id = "CENDE"

    def __init__(self, data):
        self.data, self.options = data, {}


ROOMS = [
    # name, floor, thermostat or sensor, envelope W/K, emitter W/K, neighbours
    ("Living room", 0, "climate.livingroom", 14.8, 80, ["kitchen"]),
    ("kitchen", 0, "climate.kitchen", 11.6, 60, ["Living room"]),
    ("kids room", 1, "climate.kids_room", 9.0, 40, ["bedroom"]),
    ("study", 1, "climate.study", 9.0, 40, ["bedroom", "bathroom"]),
    ("bedroom", 1, "climate.bedroom", 10.0, 45, ["kids room", "study"]),
    ("bathroom", 1, "sensor.bathroom_temperature", None, None, ["study"]),
    ("office", 2, "sensor.office_temperature", None, None, []),
]
DATA = {
    "rooms": [{"name": n, "floor": f, "controlled": e.startswith("climate."),
               **({"climate": e, "envelope": env, "emitter": em} if e.startswith("climate.") else {"sensor": e}),
               "neighbours": nb} for n, f, e, env, em, nb in ROOMS],
    "house": {"floor_envelope": 2.9, "calibration": 1.0},
    "t_out": "sensor.garden_temperature",
    "t_out_fallback": "sensor.heat_pump_ambient_temperature",
    "weather_forecast": "weather.forecast_home",
    "price": "sensor.price_with_forecast",
    "hp_power": "sensor.heat_pump_power",
    "hp_capacity_kw": "sensor.heat_pump_capacity",
    "hp_outlet": "sensor.heat_pump_outlet_temperature",
    "hp_compressor": "sensor.heat_pump_compressor_frequency",
    "supply_setpoint": "number.heat_pump_supply_setpoint",
    "supply_baseline": "sensor.boiler_setpoint",
    "dhw_tank": "sensor.heat_pump_tank_temperature",
    "dhw": "binary_sensor.heat_pump_producing_hot_water",
    "master": "climate.master",
    "ventilation": "sensor.ventilation_rate",
    "solcast_now": "sensor.solcast_power_now",
    "internal_gains": ["sensor.internal_heat_input", "sensor.server_power"],
    "presence": ["person.resident_1", "person.resident_2"],
}


def _states(now):
    hours = [time.strftime("%Y-%m-%dT%H:00:00+00:00", time.gmtime(now + 3600 * h)) for h in range(48)]
    t = {
        "climate.livingroom": S("climate.livingroom", "heat", current_temperature=21.2, temperature=21.0, hvac_action="heating"),
        "climate.kitchen": S("climate.kitchen", "heat", current_temperature=20.0, temperature=21.0, hvac_action="heating"),
        "climate.kids_room": S("climate.kids_room", "heat", current_temperature=19.9, temperature=21.0, hvac_action="heating"),
        "climate.study": S("climate.study", "heat", current_temperature=20.3, temperature=20.8, hvac_action="idle"),
        "climate.bedroom": S("climate.bedroom", "heat", current_temperature=20.2, temperature=21.0, hvac_action="heating"),
        "climate.master": S("climate.master", "heat", current_temperature=20.6, temperature=21.0),
        "sensor.bathroom_temperature": S("sensor.bathroom_temperature", "20.2"),
        "sensor.office_temperature": S("sensor.office_temperature", "19.9"),
        "sensor.garden_temperature": S("sensor.garden_temperature", "5.6"),
        "sensor.heat_pump_ambient_temperature": S("sensor.heat_pump_ambient_temperature", "5.0"),
        "weather.forecast_home": S("weather.forecast_home", "cloudy", temperature=5.6,
                                   forecast=[{"datetime": h, "temperature": 5.6 - 3 * np.sin(i / 7.6), "wind_speed": 12}
                                             for i, h in enumerate(hours)]),
        "sensor.price_with_forecast": S("sensor.price_with_forecast", "0.30",
                                        forecast=[{"time": h, "value": 0.25 + 0.12 * (8 <= (i % 24) <= 20)}
                                                  for i, h in enumerate(hours)]),
        "sensor.heat_pump_power": S("sensor.heat_pump_power", "1482"),
        "sensor.heat_pump_capacity": S("sensor.heat_pump_capacity", "4.3"),
        "sensor.heat_pump_outlet_temperature": S("sensor.heat_pump_outlet_temperature", "34.5"),
        "sensor.heat_pump_compressor_frequency": S("sensor.heat_pump_compressor_frequency", "42"),
        "number.heat_pump_supply_setpoint": S("number.heat_pump_supply_setpoint", "35", min=20, max=55),
        "sensor.boiler_setpoint": S("sensor.boiler_setpoint", "36.5"),
        "sensor.heat_pump_tank_temperature": S("sensor.heat_pump_tank_temperature", "50"),
        "binary_sensor.heat_pump_producing_hot_water": S("binary_sensor.heat_pump_producing_hot_water", "off"),
        "sensor.ventilation_rate": S("sensor.ventilation_rate", "120"),
        "sensor.solcast_power_now": S("sensor.solcast_power_now", "0"),
        "sensor.internal_heat_input": S("sensor.internal_heat_input", "420"),
        "sensor.server_power": S("sensor.server_power", "95"),
        "person.resident_1": S("person.resident_1", "home"),
        "person.resident_2": S("person.resident_2", "home"),
    }
    return t


class CendeEngine(EngineCore):
    def __init__(self, now, data=None):
        super().__init__(effective_config(Entry(data or DATA)), location=(52.2, 6.9))
        self.table = _states(now)
        self.set_states(self.table)

    def _live_states(self):
        return StatesView(self.table)


NAMES = [r[0] for r in ROOMS]


def test_cycle_reads_plans_and_logs_every_room():
    now = time.time()
    eng = CendeEngine(now)
    out = eng.run_cycle()
    assert "error" not in out, out.get("error")
    temps, sps, names = eng._zone_readings()
    assert names == NAMES and all(t is not None for t in temps), (names, temps)
    assert temps[NAMES.index("bathroom")] == 20.2 and temps[NAMES.index("office")] == 19.9
    # every controlled room gets a planned setpoint in a sane range
    zp = out.get("zones") or {}
    for n, f, e, *_ in ROOMS:
        if e.startswith("climate."):
            assert n in zp, (n, list(zp))
            assert 15.0 <= float(zp[n]["sp_now"]) <= 25.0, (n, zp[n])
    # the past ring logs a temperature for every room, uncontrolled ones included (HeatMind #49)
    eng.append_ring(now=now)
    ring = eng._act["past_ring"]
    for n in NAMES:
        assert ring.get(f"{n}|T"), n


def test_health_has_no_critical_problems():
    eng = CendeEngine(time.time())
    out = eng.run_cycle()
    ents = ((out.get("health") or {}).get("entities")) or []
    bad = [e for e in ents if e.get("entity") and e.get("status") not in ("ok", "niet ingesteld")]
    assert not bad, bad
    checks = (out.get("health") or {}).get("checks") or []
    assert not [c for c in checks if c.get("status") == "fail" and c.get("id") in ("stale_rooms", "entities")], checks


def test_day_ahead_market_replaces_flat_buy_fill_and_drives_sell_prices(monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    data = dict(DATA, price_model={"market": "sensor.market"}, feed_in_entity="sensor.sell")
    eng = CendeEngine(now, data)
    eng.table["sensor.price_with_forecast"] = S(
        "sensor.price_with_forecast", "0.322",
        forecast=[{"start": now + h * 3600, "value": 0.322} for h in range(48)])
    eng.table["sensor.market"] = S(
        "sensor.market", "0.20", prices=[[now + h * 3600, 0.20 + h * 0.01] for h in range(4)])
    eng.table["sensor.sell"] = S("sensor.sell", "0.20")
    eng.set_states(eng.table)
    inp, grid = eng._forecast_inputs(24)
    assert np.allclose(inp["price"][:16], np.repeat([0.322, 0.332, 0.342, 0.352], 4))
    assert np.allclose(inp["price"][16:], 0.322)
    sell = eng._sell_series(eng.cfg, grid, buy=inp["price"])
    assert np.allclose(sell[:16], np.repeat([0.20, 0.21, 0.22, 0.23], 4))
    assert np.allclose(sell[16:], 0.20)
    assert eng._sell_info["market_hours"] == 4.0


def test_the_sell_entity_says_how_far_selling_is_from_the_market(monkeypatch):
    """Where feed-in is set off against use, a sold kWh is worth as much as a bought one. The published
    market prices used to replace that, so for the known hours the battery saw 11 cents less."""
    now, tax = 1_800_000_000.0, 0.1109
    monkeypatch.setattr(time, "time", lambda: now)
    market = [0.17, 0.12, 0.05, 0.21]

    def sell(entity, state, feed_in="sensor.sell", **attrs):
        eng = CendeEngine(now, dict(DATA, price="sensor.all_in", price_model={"market": "sensor.market"}, feed_in_entity=feed_in))
        eng.table["sensor.all_in"] = S("sensor.all_in", str(market[0] + tax))
        eng.table["sensor.market"] = S("sensor.market", str(market[0]), prices=[[now + h * 3600, v] for h, v in enumerate(market)])
        if entity:
            eng.table[entity] = S(entity, state, **attrs)
        eng.set_states(eng.table)
        inp, grid = eng._forecast_inputs(24)
        return eng, grid, np.asarray(inp["price"]), eng._sell_series(eng.cfg, grid, buy=inp["price"])

    known = np.repeat(market, 4)
    # the same sensor for buying and selling: the same price, for the known hours and after them
    eng, grid, buy, got = sell(None, None, feed_in="sensor.all_in")
    assert np.allclose(got, buy) and np.allclose(got[:16], known + tax)
    # also after a week in which another sensor taught it another slope
    eng._track["sell_pairs"] = [(now - 3600 * k, .2 + .01 * (k % 9), .2 + .014 * (k % 9)) for k in range(100, 0, -1)]
    later = buy + np.linspace(0, .1, len(buy))
    assert np.allclose(eng._sell_series(eng.cfg, grid, buy=later)[16:], later[16:])
    # another sensor with the same price
    eng, grid, buy, got = sell("sensor.sell", str(market[0] + tax))
    assert np.allclose(got[:16], buy[:16])
    # it is away for a moment: the difference stays what it was
    eng.table["sensor.sell"].state = "unavailable"
    assert np.allclose(eng._sell_series(eng.cfg, grid, buy=buy)[:16], buy[:16])
    # a sensor with the market price, a fee, and no sensor at all
    assert np.allclose(sell("sensor.sell", str(market[0]))[3][:16], known)
    assert np.allclose(sell("sensor.sell", str(market[0] - .02))[3][:16], known - .02)
    assert np.allclose(sell(None, None, feed_in=None)[3][:16], known)
    # a forecast of its own goes before the market, for as long as it lasts
    own = [{"start": now + h * 3600, "value": v} for h, v in enumerate((.3, .1))]
    got = sell("sensor.sell", "0.3", forecast=own)[3]
    assert np.allclose(got[:8], np.repeat([.3, .1], 4)) and np.allclose(got[8:16], known[8:] + .3 - market[0])


def test_two_cycles_and_outlook_stay_consistent():
    now = time.time()
    eng = CendeEngine(now)
    a = eng.run_cycle()
    b = eng.run_cycle()
    assert "error" not in b, b.get("error")
    assert set((a.get("zones") or {})) == set((b.get("zones") or {}))
    ol = eng.run_outlook(eng.cfg)
    assert "error" not in ol or ol["error"] == "nog geen plan/model", ol.get("error")



def test_the_battery_reserve_for_cold_starts_at_the_anticipation_time(monkeypatch):
    """The whole week kept 20 kWh back for a cold night three days away; now the user says from when."""
    from moprecont import const, ensemble
    now = time.time()
    eng = CendeEngine(now, dict(DATA, battery_capacity_kwh=32.0, battery_soc="sensor.battery_soc"))
    eng.table["sensor.battery_soc"] = S("sensor.battery_soc", "60")
    eng.set_states(eng.table)
    eng.run_cycle()
    seen = []
    real = ensemble.run

    def run(mc, ctx, **k):
        ctx = dict(ctx, T_o=np.where(ctx["grid"] < ctx["grid"][0] + 60 * 3600, ctx["t_out_now"], ctx["t_out_now"] - 12.0))
        seen.append(ctx)
        return real(mc, ctx, **dict(k, seed=1))      # as many draws of the weather as in a house: with 8, one in 25 begins hours early
    monkeypatch.setattr(ensemble, "run", run)

    def outlook(hours, cold="on"):
        eng.table[const.ENT_ANT_HOURS] = S(const.ENT_ANT_HOURS, str(hours))
        eng.table[const.ENT_ANT_COLD] = S(const.ENT_ANT_COLD, cold)
        eng.set_states(eng.table)
        return eng.run_outlook(eng.cfg)

    out = outlook(24)
    assert out["ahead_h"] == 24 and out["cold_snap"]["strength"] == 1.0, out["cold_snap"]
    assert out["cold_snap"]["reacts"] is False and out["acts_on"]["cold_snap"]["strength"] == 0.0
    starts = {24: (out["battery"].get("cold") or {}).get("from_t")}
    out = outlook(120)
    assert out["cold_snap"]["reacts"] is True and out["acts_on"]["cold_snap"]["strength"] == 1.0
    starts[120] = out["battery"]["cold"]["from_t"]
    t0 = out["t0"]
    assert starts[120] == t0 and round((starts[24] - t0) / 3600, 2) == 36, (starts, t0)
    # switched off: the battery does not react either
    out = outlook(120, "off")
    assert seen[-1]["cold_hours"] == 0 and "cold" not in out["battery"]
    assert out["cold_snap"]["strength"] == 1.0 and out["cold_snap"]["reacts"] is False


def test_the_same_price_for_buying_and_selling_when_the_sensor_is_late(monkeypatch):
    """EnergyZero passes on the new hour minutes late: at 00:01 its state is still the price of 23:00."""
    now = 1_800_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    prices = [0.30, 0.20, 0.25, 0.28, 0.35, 0.22]
    fc = [{"start": now + h * 3600, "value": v} for h, v in enumerate(prices)]

    def sell(feed_in):
        eng = CendeEngine(now, dict(DATA, price="sensor.all_in", feed_in_entity=feed_in))
        eng.table["sensor.all_in"] = S("sensor.all_in", "0.24", forecast=fc)          # still the hour before
        eng.table["sensor.sell"] = S("sensor.sell", "0.14")                            # and so is this one
        eng.set_states(eng.table)
        grid = now + np.arange(6) * 3600.0
        return eng._sell_series(eng.cfg, grid, buy=np.array(prices))
    assert np.allclose(sell("sensor.all_in"), prices)
    assert np.allclose(sell("sensor.sell"), np.array(prices) - 0.10)


def test_water_meter_is_sampled_and_checked():
    """A cumulative water meter (m³): litres per cycle, a 24 h summary and an ok health check."""
    now = time.time()
    data = dict(DATA, water_meter="sensor.water_meter_total")

    class E(CendeEngine):
        def __init__(self, now):
            EngineCore.__init__(self, effective_config(Entry(data)), location=(52.2, 6.9))
            self.table = _states(now)
            self.table["sensor.water_meter_total"] = S("sensor.water_meter_total", "123.400",
                                                         unit_of_measurement="m³")
            self.set_states(self.table)

    eng = E(now)
    eng.run_cycle()
    eng._act["water_prev"][0] -= 300                       # pretend the last reading was 5 min ago
    eng.table["sensor.water_meter_total"] = S("sensor.water_meter_total", "123.415", unit_of_measurement="m³")
    out = eng.run_cycle()
    w = eng._act.get("water_last")
    assert w and w["available"] and w["kind"] == "cumulative", w
    assert abs(w["litres_24h"] - 15.0) < 0.01, w
    chk = [c for c in (out.get("health") or {}).get("checks") or [] if c.get("id") == "water"]
    assert chk and chk[0]["status"] == "ok", chk


def test_energy_for_hot_water_does_not_depend_on_how_fast_a_round_is(monkeypatch):
    """The time a round takes was used as the time between two rounds: on a fast computer every sample was a gap."""
    from moprecont import water as water_mod
    asked = []
    real = water_mod.summary
    monkeypatch.setattr(water_mod, "summary", lambda *a, **k: asked.append(k["cycle_s"]) or real(*a, **k))
    test_water_meter_is_sampled_and_checked()
    assert set(asked) == {900}


def test_no_water_meter_no_water_block():
    eng = CendeEngine(time.time())
    eng.run_cycle()
    assert "water_last" not in eng._act and eng.water_cfg() is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok {name}")


def test_learning_leaves_held_zones_alone():
    """A zone the trust safety net put back on normal is not varied (or probed) by the learning mode."""
    eng = CendeEngine(time.time())
    eng.run_cycle()
    zid = eng.house["zones"][1]["id"]
    eng._track["holds"] = {zid: {"until": time.time() + 3600, "reason": "test"}}
    captured = {}
    import moprecont.learn as lm
    orig = lm.apply
    def spy(*a, **kw):
        captured["fixed"] = list(a[5])
        return orig(*a, **kw)
    lm.apply = spy
    try:
        eng.run_cycle()
    finally:
        lm.apply = orig
    assert "fixed" in captured, "learning was not applied in the cycle"
    assert bool(captured["fixed"][1]) and not bool(captured["fixed"][0])


def test_passive_bathroom_and_unmeasured_corridor():
    """Bathroom radiator without control (passive) and a downstairs corridor with a radiator but no sensor."""
    now = time.time()
    rooms = [dict(r) for r in DATA["rooms"]]
    for r in rooms:
        if r["name"] == "bathroom":
            r.update(emitter=30.0, passive=True)
        if r["name"] == "office":
            r["emitter"] = 40.0                     # a stored form default, not a passive radiator
    rooms.append({"name": "corridor", "floor": 0, "controlled": False, "emitter": 25.0, "passive": True,
                  "neighbours": ["Living room", "kitchen"]})
    data = dict(DATA, rooms=rooms)

    class E(CendeEngine):
        def __init__(self, now):
            EngineCore.__init__(self, effective_config(Entry(data)), location=(52.2, 6.9))
            self.table = _states(now)
            self.set_states(self.table)

    eng = E(now)
    from moprecont.plan import mc
    out = eng.run_cycle()
    assert "error" not in out, out.get("error")
    zi = {z: i for i, z in enumerate(mc.ZONES)}
    assert not mc.MEASURED[zi["corridor"]] and mc.MEASURED[zi["bathroom"]]
    assert mc.PASSIVE[zi["bathroom"]] == 30.0 and mc.PASSIVE[zi["corridor"]] == 25.0
    assert mc.PASSIVE[zi["office"]] == 0.0
    out = eng.run_cycle()
    temps, _sps, names = eng._zone_readings()
    q = eng._kalman_inputs(temps, 4.0, None)
    assert q is not None and np.isfinite(q).all() and len(q) == mc.NZ
    assert eng._act["kalman_in"]["ok"] and abs(q).sum() > 0             # inputs really reach the filter
    assert np.isfinite(eng._est.T[zi["corridor"]])                      # corridor estimated
    checks = (out.get("health") or {}).get("checks") or []
    stale = [c for c in checks if c.get("id") == "stale_rooms" and c.get("status") != "ok"]
    assert not any("corridor" in (c.get("detail") or "") for c in stale), stale   # no sensor: never "stale"



def test_kalman_gets_heat_inputs_every_cycle():
    """Regression (HACS port stepped the filter with zeros): after a cycle the filter has had non-zero inputs
    and the health card says so."""
    eng = CendeEngine(time.time())
    eng.run_cycle()
    out = eng.run_cycle()
    k = eng._act.get("kalman_in")
    assert k and k["ok"], k
    assert abs(k["known"]) + abs(k["vent"]) + abs(k["radiators"]) > 0, k
    chk = [c for c in (out.get("health") or {}).get("checks") or [] if c.get("id") == "kalman_inputs"]
    assert chk and chk[0]["status"] == "ok", chk


def test_ventilation_rate_reaches_plan_and_filter():
    """Regression: the ventilation sensor was read as _numv(State) -> always 0 m³/h in the plan inputs."""
    now = time.time()
    data = dict(DATA, ventilation="sensor.ventilation_rate")

    class E(CendeEngine):
        def __init__(self, now):
            EngineCore.__init__(self, effective_config(Entry(data)), location=(52.2, 6.9))
            self.table = _states(now)
            self.table["sensor.ventilation_rate"] = S("sensor.ventilation_rate", "189.1", unit_of_measurement="m³/h")
            self.set_states(self.table)

    eng = E(now)
    eng.run_cycle()
    inp, _grid = eng._forecast_inputs(4)
    assert abs(float(inp["Qv"][0]) - 189.1) < 1e-6
    eng.run_cycle()
    assert eng._act["kalman_in"]["vent"] < 0                 # ventilation takes heat out of the rooms


def test_unmeasured_room_is_not_fed_a_placeholder_temperature():
    rooms = [dict(r) for r in DATA["rooms"]]
    rooms.append({"name": "corridor", "floor": 0, "controlled": False, "neighbours": ["Living room"]})
    data = dict(DATA, rooms=rooms)

    class E(CendeEngine):
        def __init__(self, now):
            EngineCore.__init__(self, effective_config(Entry(data)), location=(52.2, 6.9))
            self.table = _states(now)
            self.set_states(self.table)

    eng = E(time.time())
    out = eng.run_cycle()
    temps, _sps, names = eng._zone_readings()
    t = temps[names.index("corridor")]
    assert t != t                                            # NaN: no measurement for the filter
    assert out.get("measured", {}).get("corridor") is None


def test_ventilation_boost_fades_to_base_in_the_plan():
    eng = CendeEngine(time.time())
    eng._week = {"Qv": np.full(96 * 7, 62.0)}
    grid = time.time() + 900 * np.arange(144)
    q = eng.ventilation_forecast(grid, 189.0)
    assert abs(q[0] - 189.0) < 1e-6 and abs(q[-1] - 62.0) < 0.5 and q[8] < 85 and q[16] < 65
    eng._week = None
    assert (eng.ventilation_forecast(grid, 189.0) == 189.0).all()          # no week: old behaviour


def test_fit_checks_ignore_rooms_without_a_sensor():
    """A room without a sensor has a NaN validation error; the health checks must not average it in."""
    from moprecont import health
    track = {"fitted": True, "fit_val": {"rmse_6h": [0.3, 0.2, 0.5, float("nan")], "score": 1}}
    eng = CendeEngine(time.time())
    out = eng.run_cycle()
    eng._track.update(track)
    out = eng.run_cycle()
    txt = " ".join(c.get("title", "") for c in (out.get("health") or {}).get("checks") or [])
    assert "nan" not in txt.lower(), txt
    assert health._finite(0.3) and not health._finite(float("nan")) and not health._finite(None)


def test_shower_room_on_the_cende_layout():
    """Bathroom = shower room: a fast tank drop with rising humidity reaches the Kalman inputs; the plan
    gets last week's showering profile; the model has the shower gain."""
    now = time.time()
    rooms = [dict(r) for r in DATA["rooms"]]
    for r in rooms:
        if r["name"] == "bathroom":
            r.update(shower=True, humidity="sensor.bath_rh")
    data = dict(DATA, rooms=rooms, dhw_tank="sensor.tank")

    class E(CendeEngine):
        def __init__(self, now):
            EngineCore.__init__(self, effective_config(Entry(data)), location=(52.2, 6.9))
            self.table = _states(now)
            self.table["sensor.tank"] = S("sensor.tank", "55.0", unit_of_measurement="°C")
            self.table["sensor.bath_rh"] = S("sensor.bath_rh", "60", unit_of_measurement="%")
            self.set_states(self.table)

    eng = E(now)
    eng.run_cycle()
    from moprecont.plan import mc
    assert mc.ZONES[mc.SHOWER] == "bathroom"
    t = time.time()
    eng._act["shower_hist"] = [[t - 600, 55.0, 60.0], [t - 300, 52.0, 64.0]]      # readings of the last 10 min
    eng.table["sensor.tank"] = S("sensor.tank", "48.0", unit_of_measurement="°C")   # 7 K in 10 min: a shower
    eng.table["sensor.bath_rh"] = S("sensor.bath_rh", "70", unit_of_measurement="%")
    assert eng._shower_now() > 1000
    assert eng._act["shower_day"]["events"] == 1
    eng._act["shower_hist"] = [[t - 600, 55.0, 60.0], [t - 300, 55.0, 60.0]]
    eng.table["sensor.tank"] = S("sensor.tank", "54.0", unit_of_measurement="°C")   # 1 K step: standing loss
    assert eng._shower_now() == 0
    eng._week = {"grid": now - 900 * np.arange(96 * 2)[::-1], "tank": np.r_[np.full(96 * 2 - 3, 55.0), 53.0, 51.0, 51.0]}
    sh = eng.shower_forecast(now + 900 * np.arange(8))
    assert sh is not None and len(sh) == 8


def test_learning_payload_has_learned_overview_and_shower():
    rooms = [dict(r) for r in DATA["rooms"]]
    for r in rooms:
        if r["name"] == "bathroom":
            r.update(shower=True, humidity="sensor.bath_ah")
    data = dict(DATA, rooms=rooms, dhw_tank="sensor.tank")

    class E(CendeEngine):
        def __init__(self, now):
            EngineCore.__init__(self, effective_config(Entry(data)), location=(52.2, 6.9))
            self.table = _states(now)
            self.table["sensor.tank"] = S("sensor.tank", "52", unit_of_measurement="°C")
            self.table["sensor.bath_ah"] = S("sensor.bath_ah", "10.3", unit_of_measurement="g/m³")
            self.set_states(self.table)

    eng = E(time.time())
    eng.run_cycle()
    out = eng.run_cycle()
    lr = out.get("learning") or {}
    rows = lr.get("learned") or []
    mods = {r["module"] for r in rows}
    assert {"Huismodel", "Thermostaten", "Douche"} <= mods, mods
    assert all({"what", "value", "from", "when", "state"} <= set(r) for r in rows)
    sh = lr.get("shower") or {}
    assert sh.get("room") == "bathroom" and "today" in sh and "q" not in sh["today"]


def test_plant_room_gets_standing_loss_of_tank():
    """A plant room (option plant_room) is flagged, and the tank's excess temperature over 20 °C warms
    exactly that room through kP in the known heat inputs and the forecast."""
    from moprecont.house import build_house
    from moprecont.core import mpc_core as mc
    data = dict(DATA, plant_room="office", dhw_tank="sensor.heat_pump_tank_temperature")
    rooms = build_house(data)["rooms"]
    assert [r["name"] for r in rooms if r.get("plant")] == ["office"]
    assert mc.plant_excess(None) is None
    assert float(mc.plant_excess(55.0, float("nan"), 15.0)) == 35.0
    eng = CendeEngine(time.time(), data=data)
    out = eng.run_cycle()
    assert "error" not in out, out.get("error")
    assert mc.ZONES[mc.PLANT] == "office"
    g = mc.plant_gain(eng._p or {"kP": [2.0]}, 30.0)
    assert g[mc.PLANT] > 0 and np.count_nonzero(g) == 1


def test_outlook_calibration_survives_idle_power_gaps():
    """A heat-pump power sensor only records changes: hours at the same standby watts must not make a
    finished day 'incomplete' for the band calibration (the week keeps P for 6 h, the check needs 18 h)."""
    from datetime import date, datetime, timedelta
    from moprecont import ensemble as E
    from moprecont.series import series_from_rows
    from moprecont import week as W
    st, d0 = {}, date(2026, 12, 1)
    for k in range(5):
        today = d0 + timedelta(days=k)
        daily = [{"date": (today + timedelta(days=L)).isoformat(), "lead": L, "partial": L == 0,
                  "heat_p10": 8, "heat_p50": 10, "heat_p90": 13} for L in range(7)]
        E.log_outlook(st, daily, today.isoformat())
        end = datetime.combine(today, datetime.min.time()).timestamp()
        g = np.arange(end - 8 * 86400, end, 900.0)
        rows = [(t, "1200" if (t // 3600) % 24 in (6, 7, 18) else "50") for t in g[::16]]   # 4-hourly rows
        P = series_from_rows(rows, g, max_age=W.SLOW_MAX_AGE)
        cal = E.update_cal(st, {"grid": g, "P": P, "dhw": np.zeros(len(g))}, today)
    assert cal["history"] and cal["n"].get("1", 0) >= 3 and not cal["waiting"]


def test_emitter_types_pass_through_to_configure():
    """Per-room emitter tickboxes reach mc.configure: rooms/zones carry emitter_types and the
    fs prior is per room (floor -> 0.85, otherwise 0)."""
    from moprecont.house import build_house
    from moprecont.plan import build_model
    from moprecont.core import mpc_core as mc
    data = dict(DATA)
    rooms = [dict(r) for r in data["rooms"]]
    rooms[0]["emitter_types"] = ["floor", "radiator"]
    rooms[1]["emitter_types"] = ["radiator"]
    if len(rooms) > 2:
        rooms[2]["emitter_types"] = ["hvac_split"]
    data["rooms"] = rooms
    h = build_house(data)
    assert h["rooms"][0]["emitter_types"] == ["floor", "radiator"]
    assert h["rooms"][1]["emitter_types"] == ["radiator"]
    assert h["zones"][0].get("emitter_types") == ["floor", "radiator"]
    build_model(h, 2.9, 1.0)
    assert mc.EMITTER_TYPES[0] == ["floor", "radiator"]
    fs = mc.default_params()["fs"]
    assert float(fs[0]) == 0.85 and float(fs[1]) == 0.0
    # unknown types are dropped
    data["rooms"] = [dict(r, emitter_types=["floor", "bogus"]) for r in rooms]
    assert build_house(data)["rooms"][0]["emitter_types"] == ["floor"]


def test_emitter_types_in_house_yaml():
    """emitter_types lands in the huis.yaml room dict so the dashboard can tag the room."""
    from moprecont.house import build_house, to_house_yaml
    data = dict(DATA)
    rooms = [dict(r) for r in data["rooms"]]
    rooms[0]["emitter_types"] = ["floor"]
    data["rooms"] = rooms
    y = to_house_yaml(data)
    kam = next(k for k in y["kamers"] if k["id"] == build_house(data)["rooms"][0]["id"])
    assert kam.get("emitter_types") == ["floor"]


def test_engine_split_units_decision_wired():
    """With extras.split.units configured, the cycle emits a split decision (per-unit on/setpoints
    and electric power) and does not run the hydronic cooling branch."""
    data = dict(DATA)
    data["extras"] = {"split": {"units": [{"zone": "living_room", "cap_w": 3500.0, "eer": 4.0}]},
                      "cooling": {"climate": "climate.heatpump", "enabled": True}}
    eng = CendeEngine(time.time(), data=data)
    out = eng.run_cycle()
    assert "error" not in out, out.get("error")
    ex = out.get("extras") or {}
    sp = ex.get("split")
    assert sp and sp["units"][0]["zone"] == "living_room"
    assert set(sp["on"]) == {"living_room"} and "living_room" in sp["setpoints"]
    assert sp["power_w"] >= 0.0
    # split configured -> hydronic cooling branch stays out of the extras output
    assert "cooling" not in ex


def test_engine_split_power_matches_model_and_state_persists():
    """extras.split.power_w equals split.split_power() for the decided on-state, and the
    running/swaps state is persisted in the actuator state across cycles."""
    from moprecont import split as split_mod
    data = dict(DATA)
    data["extras"] = {"split": {"units": [{"zone": "living_room", "cap_w": 3500.0, "eer": 4.0}]}}
    eng = CendeEngine(time.time(), data=data)
    out1 = eng.run_cycle()
    sp1 = out1["extras"]["split"]
    t_out = sp1["t_out"] if sp1["t_out"] is not None else 20.0
    want = round(split_mod.split_power(split_mod.merge_split(data["extras"]["split"]), sp1["on"], t_out), 1)
    assert sp1["power_w"] == want, (sp1["power_w"], want)
    act = eng._act
    assert act.get("split_running") == sp1["on"]
    assert "split_swaps" in act
    # compressor-protection timestamps are persisted too (min_run/min_idle engage across cycles)
    assert "split_on_t" in act and "split_off_t" in act
    assert isinstance(act["split_on_t"], float) and isinstance(act["split_off_t"], float)
    out2 = eng.run_cycle()
    sp2 = out2["extras"]["split"]
    assert set(sp2["on"]) == set(sp1["on"])          # same decision, state carried over


def test_model_block_exposes_tau_history():
    """The cooldown tau estimate is tracked per accepted fit and visible in mpc.json's model block."""
    eng = CendeEngine(time.time())
    eng._track["tau_hist"] = [{"t": 1700000000, "tau_h": 61.5, "n": 140, "cm_target": 8100000.0},
                              {"t": 1700086400, "tau_h": 58.2, "n": 152, "cm_target": 7600000.0}]
    blk = eng._model_block()
    assert blk["tau_hist"] == eng._track["tau_hist"]
    assert blk["tau_hist"][-1]["tau_h"] == 58.2


def test_week_drops_glitch_rows_and_calibration_uses_detected_tap_water():
    """A one-off -1.8e8 °C outlet row is dropped (the previous value is held), and the band calibration
    takes the tap-water share from the detected fraction, not from the heat pump's unreliable flag."""
    from datetime import datetime
    from moprecont import week as W, ensemble as E
    rows = [(0.0, "30"), (900.0, "-178935000"), (1800.0, "31")]
    kept = W._plausible_rows("outlet", rows, lambda r: float(r[1]))
    assert [r[1] for r in kept] == ["30", "31"]
    assert len(W._plausible_rows("P", [(0.0, "2500")], lambda r: float(r[1]))) == 1
    d = datetime(2026, 12, 9)
    g = np.arange(d.timestamp(), d.timestamp() + 86400, 900.0)
    P = np.full(len(g), 1000.0)                      # 24 kWh electric that day
    frac = np.zeros(len(g)); frac[:20] = 1.0         # 5 h loading the boiler, flag never on
    week = {"grid": g, "P": P, "dhw": np.zeros(len(g)), "dhw_frac": frac}
    assert abs(E.measured_heating_kwh(week, "2026-12-09") - 19.0) < 0.01
    del week["dhw_frac"]
    assert abs(E.measured_heating_kwh(week, "2026-12-09") - 24.0) < 0.01


def test_energy_balance_check_flags_a_model_that_needs_too_little_heat():
    from moprecont import health as H
    tr = {"outlook_state": {"outlook_cal": {"history": [
        {"date": "2026-12-08", "measured": 18.0, "fc": {"1": 9.0}},
        {"date": "2026-12-09", "measured": 17.0, "fc": {"1": 8.0, "2": 6.0}},
        {"date": "2026-12-10", "measured": 15.0, "fc": {"1": 10.0}}]}}}
    pct, n, meas = H.energy_balance(tr)
    assert n == 3 and pct < -40
    assert H.energy_balance({"outlook_state": {"outlook_cal": {"history": tr["outlook_state"]["outlook_cal"]["history"][:2]}}}) is None


def test_holiday_calendar_lowers_setpoints_and_stays_out_of_the_learned_pattern():
    """Optional holiday calendar (#96): an event now = away (setpoints drop by away_k); without the
    option or with no event nothing changes, and holiday quarters are not learned as normal absence."""
    data = dict(DATA, holiday_calendar="calendar.holidays")
    eng = CendeEngine(time.time(), data=data)
    sps = [20.5, 20.5]
    eng.table["calendar.holidays"] = S("calendar.holidays", "off")
    eng.set_states(eng.table)
    assert eng._presence_adjust(list(sps), eng.cfg) == sps or eng._act["presence"]["holiday"]["active"] is False
    eng.table["calendar.holidays"] = S("calendar.holidays", "on", message="Skiing", end_time="2026-12-20 10:00:00")
    eng.set_states(eng.table)
    out = eng._presence_adjust(list(sps), eng.cfg)
    pres = eng._act["presence"]
    assert pres["holiday"]["active"] is True and pres["present"] is False
    assert all(o < s for o, s in zip(out, sps))
    assert eng._act["presence_hist"][-1]["present"] is None


def test_solar_policy_moves_flexible_loads_into_surplus_hours():
    """#97: with PV surplus at noon and a low feed-in value, tap water is planned at noon (auto and
    self_consume); export_first keeps the grid price; the split per day adds up."""
    from datetime import datetime
    from moprecont import ensemble as E
    t0 = datetime(2026, 6, 1).timestamp()
    grid = np.arange(t0, t0 + 86400, 900.0)
    h = (grid - t0) / 3600
    price = np.where((h >= 1) & (h < 5), 0.20, 0.30)          # night is cheapest on the grid
    surplus = np.where((h >= 11) & (h < 15), 2500.0, 0.0)
    for pol, noon in (("auto", True), ("self_consume", True), ("export_first", False)):
        eff = E.solar_price(price, surplus, {"pv_policy": pol, "feed_in_price": 0.02})
        dhw, _, _ = E.dhw_shift(np.full(len(grid), 200.0), eff, grid, 3000.0)
        at_noon = bool(dhw[(h >= 11) & (h < 15)].sum() > 0.9 * dhw.sum())
        assert at_noon is noon, pol
    sp = E.solar_split(surplus, np.where((h >= 11) & (h < 13), 2000.0, 0.0), np.zeros(len(grid)), grid,
                       {"battery_capacity_kwh": 4.0}, soc=50)
    d = sp["days"][0]
    assert d["surplus_kwh"] == 10.0 and d["self_kwh"] == 4.0 and d["battery_kwh"] == 2.0 and d["export_kwh"] == 4.0
