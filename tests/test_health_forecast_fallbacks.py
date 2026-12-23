"""Fallbacks found by HeatMind's fixture harness (Dec 2026).

- Without forecast points the outdoor series follows the measured temperature, not a fixed 10 °C.
- The health report calls a sensor with a text state 'geen getal' instead of 'ok'.
- A price sensor without a forecast attribute is named as missing for level 4, unless the published
  market prices come from the price model's own entity.
"""
import numpy as np

from moprecont import forecast as fc
from moprecont import health as h

GRID = np.arange(0, 4 * 900, 900, dtype=float) + 1_796_727_600.0


def test_outdoor_series_without_forecast_uses_the_measurement():
    assert list(fc.weather_to_t_out({}, GRID, measured=-4.5)) == [-4.5] * 4
    # the weather entity's own temperature still wins over the measurement
    assert list(fc.weather_to_t_out({"temperature": 3.0}, GRID, measured=-4.5)) == [3.0] * 4
    # nothing known at all: the old default
    assert list(fc.weather_to_t_out({}, GRID)) == [10.0] * 4
    assert list(fc.weather_to_t_out({}, GRID, measured=float("nan"))) == [10.0] * 4


def _gs(states):
    def get_state(e, attribute=None):
        v = states.get(e)
        if v is None:
            return None
        if attribute:
            return (v[1] or {}).get(attribute) if isinstance(v, tuple) else None
        return v[0] if isinstance(v, tuple) else v
    return get_state


ZONE = [{"id": "w", "name": "Woonkamer", "climate": "climate.w"}]


def test_text_state_is_not_ok():
    cfg = {"t_out": "sensor.buiten", "hp_power": "sensor.wp"}
    st = {"sensor.buiten": "E-17 sensor fault", "sensor.wp": "850",
          "climate.w": ("heat", {"hvac_action": "heating"})}
    rows = {e["entity"]: e["status"] for e in h.detect(cfg, ZONE, (), _gs(st))["entities"]}
    assert rows["sensor.buiten"] == "geen getal"
    assert rows["sensor.wp"] == "ok"
    assert rows["climate.w"] == "ok"          # a climate's state is its mode, never a number


def test_price_without_forecast_is_named_for_level_four():
    zones = ZONE + [{"id": "k", "name": "Keuken", "climate": "climate.k"}]
    cfg = {"t_out": "sensor.buiten", "hp_power": "sensor.wp", "hp_capacity_kw": "sensor.th",
           "hp_outlet": "sensor.out", "hp_compressor": "sensor.hz", "supply_setpoint": "number.sup",
           "ventilation": "sensor.v", "solcast_now": "sensor.sol", "internal_gains": "sensor.int",
           "price": "sensor.prijs"}
    st = {e: "1" for e in ("sensor.buiten", "sensor.wp", "sensor.th", "sensor.out", "sensor.hz",
                           "number.sup", "sensor.v", "sensor.sol", "sensor.int", "sensor.prijs")}
    st["climate.w"] = ("heat", {"hvac_action": "heating"})
    st["climate.k"] = ("heat", {"hvac_action": "idle"})
    lv = h.detect(cfg, zones, (), _gs(st))
    assert lv["level"] == 3
    assert lv["next"] == [h.PRICE_FORECAST_MISSING]
    st["sensor.prijs"] = ("0.3", {"forecast": [{"datetime": "2026-12-08T12:00:00+00:00", "value": 0.3}]})
    assert h.detect(cfg, zones, (), _gs(st))["level"] == 4
    # a price of this hour only, with the day's market prices from another entity: the plan knows them
    st["sensor.prijs"] = "0.3"
    st["sensor.markt"] = ("0.18", {"prices": [["2026-12-08T12:00:00+00:00", 0.18],
                                              ["2026-12-08T13:00:00+00:00", 0.17]]})
    cfg["price_model"] = {"market": "sensor.markt"}
    assert h.detect(cfg, zones, (), _gs(st))["level"] == 4
    st["sensor.markt"] = ("0.18", {"prices": []})     # nothing published: back to the current price
    assert h.detect(cfg, zones, (), _gs(st))["level"] == 3
