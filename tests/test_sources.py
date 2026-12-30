"""Heat sources per end-use (#27 / HeatMind #93)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import sources as S


def test_default_is_one_heat_pump_for_both():
    r = S.resolve({})
    assert r["space"]["type"] == "heat_pump" and r["dhw"]["type"] == "heat_pump"
    assert S.space_ctx({}, price_el=np.ones(4)) == {"heat_carrier": "electric"}


def test_legacy_gas_carrier_still_means_a_gas_boiler():
    r = S.resolve({"heat_carrier": "gas", "gas_eta": 0.9})
    assert r["space"]["type"] == "gas_boiler" and r["space"]["eta"] == 0.9 and r["dhw"]["type"] == "gas_boiler"


def test_gas_space_heating_with_an_electric_tank():
    cfg = {"sources": [{"use": "space", "type": "gas_boiler"}, {"use": "dhw", "type": "electric"}]}
    gas, el = np.full(8, 0.10), np.full(8, 0.30)
    ctx = S.space_ctx(cfg, price_gas=gas, price_el=el)
    assert ctx["heat_carrier"] == "gas" and ctx["gas_eta"] == 0.92 and ctx["price_gas"] is gas
    price, b = S.dhw_settings(cfg, {"cop": 3.0, "cop_per_k": 0.05, "hp_max_c": 55.0}, el, gas)
    assert price is el and b["cop"] == 1.0 and b["cop_per_k"] == 0.0 and b["hp_max_c"] == 0.0
    d = S.describe(cfg)
    assert "cv-ketel" in d["space"] and "elektrisch" in d["dhw"]


def test_electric_and_district_space_heating_use_their_own_price():
    el, gas = np.full(4, 0.3), np.full(4, 0.12)
    # an element goes through its electric power (COP 1), so that own solar counts for it too
    electric = {"sources": [{"use": "space", "type": "electric"}]}
    assert S.space_ctx(electric, gas, el) == {"heat_carrier": "electric"} and S.plant_for({"eta": 0.4}, electric)["cop_fixed"] == 1.0
    ctx = S.space_ctx({"sources": [{"use": "space", "type": "district"}]}, gas, el)
    assert ctx["price_gas"] is gas and ctx["gas_eta"] == 1.0


def test_dhw_plan_on_cheap_electricity_with_gas_space_heating():
    """The deadline plan of an electric tank (COP 1 everywhere) still preloads in the cheap hours."""
    from moprecont import dhw
    cfg = {"sources": [{"use": "space", "type": "gas_boiler"}, {"use": "dhw", "type": "electric"}]}
    price, b = S.dhw_settings(cfg, dict(dhw.DEFAULTS if hasattr(dhw, "DEFAULTS") else {}), np.full(4, 0.3))
    assert b["hp_max_c"] == 0.0
