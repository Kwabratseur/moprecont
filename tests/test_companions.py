"""HAEO / HAFO links: heat-pump forecast format, forecast-driven internal gains, config suggestions."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from moprecont import companions as cp  # noqa: E402


class S:
    def __init__(self, eid, state="0", **attrs):
        self.entity_id, self.state, self.attributes = eid, state, attrs


def test_hp_forecast_format():
    now, fc = cp.hp_forecast({"t0": 1800000000, "step_s": 900, "P": [1500, 0, 2000]})
    assert now == 1.5 and len(fc) == 3 and fc[1]["value"] == 0.0
    assert fc[0]["time"].startswith("2027-01-15T08:00:00") and set(fc[0]) == {"time", "value"}
    assert cp.hp_forecast(None) == (None, [])


def test_forecast_series_units_and_fill():
    grid = np.array([0.0, 900.0, 1800.0, 3600.0])
    st = S("sensor.pc_power", "0.5", unit_of_measurement="kW",
           forecast=[{"time": 900.0, "value": 0.2}, {"time": 3600.0, "value": 1.0}])
    s = cp.forecast_series(st, grid)
    assert list(s) == [500.0, 200.0, 200.0, 1000.0]
    assert cp.forecast_series(S("sensor.x", "3"), grid) is None


def test_internal_series_mixes_forecast_and_live():
    grid = np.array([0.0, 900.0])
    states = {"sensor.a_power": S("sensor.a_power", "0.1", unit_of_measurement="kW",
                                  forecast=[{"time": 0.0, "value": 0.1}, {"time": 900.0, "value": 0.3}]),
              "sensor.b": S("sensor.b", "50", unit_of_measurement="W")}
    s = cp.internal_series(states.get, ["sensor.a_power", "sensor.b"], grid, 150)
    assert list(s) == [150.0, 350.0]
    assert cp.internal_series(states.get, ["sensor.b"], grid, 50) is None


def test_suggest_from_haeo_hafo():
    fc = [{"time": 0, "value": 1}]
    states = [S("sensor.meter_switchboard_power_balance_shadow_price", "0.7", forecast=fc),
              S("number.grid_import_price", "0.7", forecast=fc),
              S("sensor.energyzero_today_energy_current_hour_price", "0.3"),
              S("sensor.apollo_desktop_power", "0.5", unit_of_measurement="kW", forecast=fc),
              S("sensor.ev_charger_power", "0", unit_of_measurement="kW", forecast=fc),
              S("sensor.load_power", "1.5", unit_of_measurement="kW", forecast=fc),
              S("sensor.grid_import_power", "1.8", unit_of_measurement="kW", forecast=fc),
              S("sensor.tv_power_forecast", "0.01"), S("person.a"), S("person.b"), S("weather.home")]
    sug = cp.suggest(states)
    assert sug["price"] == "sensor.meter_switchboard_power_balance_shadow_price"
    assert sug["price_fallback"][0] == "number.grid_import_price"
    assert sug["internal_gains"] == ["sensor.apollo_desktop_power"]
    assert sug["presence"] == ["person.a", "person.b"] and sug["weather"] == "weather.home"
    # without HAEO: market price and HAFO forecasts
    sug = cp.suggest([S("sensor.energyzero_today_energy_current_hour_price"), S("sensor.tv_power_forecast")])
    assert sug["price"].startswith("sensor.energyzero") and sug["internal_gains"] == ["sensor.tv_power_forecast"]


def test_hafo_pairs_and_pairing():
    hp = S("sensor.hp_forecast", "1", source_entity="sensor.tuya_heat_pump_machine_power", forecast=[{"time": 0, "value": 1}])
    tv = S("sensor.tv_power_forecast", "1", source_entity="sensor.tv_power", unit_of_measurement="W",
           forecast=[{"time": 0.0, "value": 10.0}, {"time": 900.0, "value": 90.0}])
    ev = S("sensor.ev_fc", "0", source_entity="sensor.192_168_1_205_unit_255_active_power_total", forecast=[{"time": 0, "value": 0}])
    meter = S("sensor.meter_rest_power_forecast", "1", source_entity="sensor.meter_rest_power", forecast=[{"time": 0, "value": 1}])
    pairs = cp.hafo_pairs([hp, tv, ev, meter])
    kinds = {p["source"]: p["kind"] for p in pairs}
    assert kinds == {"sensor.tv_power": "appliance", "sensor.tuya_heat_pump_machine_power": "heat_pump",
                     "sensor.192_168_1_205_unit_255_active_power_total": "ev", "sensor.meter_rest_power": "total"}
    assert pairs[0]["source"] == "sensor.tv_power"
    assert cp.suggest([hp, tv, ev, meter])["internal_gains"] == ["sensor.tv_power"]
    # measured sensor without a forecast of its own follows its HAFO forecast in the plan
    states = {"sensor.tv_power": S("sensor.tv_power", "20", unit_of_measurement="W"), "sensor.tv_power_forecast": tv}
    s = cp.internal_series(states.get, ["sensor.tv_power"], np.array([0.0, 900.0]), 20,
                           pairs=cp.forecast_map([tv]))
    assert list(s) == [10.0, 90.0]
