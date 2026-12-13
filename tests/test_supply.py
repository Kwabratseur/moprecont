"""Lowest supply temperature (moprecont.supply): k per room learned from open-valve, at-setpoint
samples; the most demanding active room sets the water; never above the weather curve."""
import os
import sys
import time

import numpy as np

from moprecont import supply as sp

sys.path.insert(0, os.path.dirname(__file__))
from test_battery_engine import Host  # noqa: E402


def _data(k=(0.8, 1.6), n=400, seed=1):
    rng = np.random.default_rng(seed)
    T_o = rng.uniform(-2, 10, n)
    sp_ = np.tile([20.0, 21.0], (n, 1))
    Tz = sp_ + rng.normal(0, 0.15, (n, 2))
    valve = np.ones((n, 2))
    # the water that held each room: room 1 needs more (k 1.6); the measured water is the higher one
    tw = np.max([Tz[:, z] + k[z] * (Tz[:, z] - T_o) for z in range(2)], axis=0)
    # room 0's valve is open only when its own need sets the water (else its thermostat throttles)
    need0 = Tz[:, 0] + k[0] * (Tz[:, 0] - T_o)
    valve[:, 0] = (np.abs(tw - need0) < 0.3).astype(float)
    valve[:50, 0] = 1.0
    tw[:50] = need0[:50]
    return {"Tz": Tz, "sp": sp_, "valve": valve, "T_o": T_o, "Tw_meas": tw}


def test_learns_k_per_room():
    ks, ns = sp.learn_k(_data(), 2)
    assert abs(ks[0] - 0.8) < 0.08 and abs(ks[1] - 1.6) < 0.08
    assert ns[0] >= 16 and ns[1] > 300


def test_too_few_or_dirty_samples_give_none():
    d = _data(n=10)
    assert sp.learn_k(d, 2)[0] == [None, None]
    d = _data()
    d["valve"][:] = 0.0                          # never asked for heat
    assert sp.learn_k(d, 2)[0] == [None, None]


def test_most_demanding_active_room_sets_the_water():
    w = sp.needed_water([20.0, 21.0], [0.0, 10.0], [0.8, 1.6], margin=1.0)
    assert np.allclose(w, [21 + 1.6 * 21 + 1, 21 + 1.6 * 11 + 1])
    w2 = sp.needed_water([20.0, 21.0], [0.0], [0.8, 1.6], active=[True, False], margin=1.0)
    assert np.allclose(w2, [20 + 0.8 * 20 + 1])
    assert sp.needed_water([20.0], [5.0], [None]) is None


def test_inverse_curve_and_the_curve_stays_the_upper_limit():
    plant = {"stooklijn": [5.0, 0.8, -0.2]}
    sup = sp.to_setpoint(np.array([40.0]), plant, np.array([5.0]))
    assert np.allclose(5.0 + 0.8 * sup - 0.2 * 5.0, 40.0)
    assert np.allclose(sp.to_setpoint(np.array([40.0]), {}, np.array([5.0])), 40.0)
    assert np.allclose(sp.baseline(np.array([45.0, 35.0]), np.array([38.0, 38.0])), [38.0, 35.0])
    assert np.allclose(sp.baseline(np.array([45.0]), np.array([10.0])), [sp.LOWEST_C])
    assert sp.baseline(np.array([45.0]), None)[0] == 45.0


def test_engine_demand_baseline_and_curve_mode():
    h = Host({})
    h.house = {"zones": [{"id": "living", "name": "Living"}, {"id": "office", "name": "Office"}]}
    h._plant = {}
    h._track = {"supply_k": {"t": time.time(), "k": [0.8, 1.6], "n": [100, 100]}}
    cfg = {"supply_setpoint": "number.sup"}
    curve = np.full(4, 55.0)
    out = h._demand_baseline(cfg, curve, [20.0, 21.0], {"T_o": np.full(4, 5.0)}, 4)
    need = 21 + 1.6 * 16 + sp.MARGIN_K
    assert np.allclose(out, need) and h._supply_info["lead"] == "office"
    assert h._supply_info["curve_now"] == 55.0 and h._supply_info["base_now"] == round(need, 1)
    assert h._demand_baseline(dict(cfg, supply_mode="curve"), curve, [20.0, 21.0], {"T_o": np.full(4, 5.0)}, 4) is curve
    assert h._demand_baseline({}, curve, [20.0, 21.0], {"T_o": np.full(4, 5.0)}, 4) is curve   # no supply control
    h.states_["switch.mpc_heating_lowest_supply"] = "off"
    assert h._demand_baseline(cfg, curve, [20.0, 21.0], {"T_o": np.full(4, 5.0)}, 4) is curve
    h.states_["switch.mpc_heating_lowest_supply"] = "on"
    # an office that is off (setpoint 5) does not count
    out2 = h._demand_baseline(cfg, curve, [20.0, 5.0], {"T_o": np.full(4, 5.0)}, 4)
    assert np.allclose(out2, 20 + 0.8 * 15 + sp.MARGIN_K) and h._supply_info["lead"] == "living"


def test_baseline_may_go_above_the_curve_when_allowed():
    curve = np.full(3, 46.9)
    need = np.full(3, 49.6)
    assert np.allclose(sp.baseline(curve, need), 46.9)                      # default: never above
    assert np.allclose(sp.baseline(curve, need, above_k=5.0), 49.6)         # allowed: what the room needs
    assert np.allclose(sp.baseline(curve, need, above_k=2.0), 48.9)         # up to the margin
    assert np.allclose(sp.baseline(curve, np.full(3, 40.0), above_k=5.0), 40.0)


def test_engine_above_curve_capped_by_supply_limit():
    h = Host({})
    h.house = {"zones": [{"id": "office", "name": "Office"}]}
    h._plant = {}
    h._track = {"supply_k": {"t": time.time(), "k": [1.6], "n": [100]}}
    cfg = {"supply_setpoint": "number.sup", "supply_above_curve_k": 20.0, "supply_limits": [28.0, 50.0]}
    out = h._demand_baseline(cfg, np.full(4, 40.0), [21.0], {"T_o": np.full(4, 5.0)}, 4)
    assert np.allclose(out, min(50.0, 21 + 1.6 * 16 + sp.MARGIN_K))
