"""Passive radiators in uncontrolled rooms and rooms without a temperature sensor."""
import importlib.util as _ilu
import os
import time

import numpy as np
import pytest

_spec = _ilu.spec_from_file_location("mc_pu", os.path.join(os.path.dirname(__file__), "..", "src", "moprecont",
                                                            "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

mc.configure({"zones": [
    {"id": "living", "floor": 0, "envelope": 14.0, "emitter": 80.0, "neighbours": ["corridor"]},
    {"id": "moira", "floor": 0, "envelope": 9.0, "emitter": 40.0, "neighbours": ["corridor"]},
    {"id": "bathroom", "floor": 0, "envelope": 6.0, "emitter": 30.0, "controlled": False},
    {"id": "corridor", "floor": 0, "envelope": 5.0, "emitter": 25.0, "controlled": False, "measured": False},
], "attic": False})
P = mc.default_params()
SYS = mc.build_system(P)


def test_configure_passive_and_measured():
    assert list(mc.PASSIVE) == [0.0, 0.0, 30.0, 25.0]
    assert list(mc.MEASURED) == [True, True, True, False]
    assert mc.DEFAULT_PLANT["UA_p"] == [30.0, 25.0]


def _inp(n):
    return {"T_o": np.full(n, 2.0), "T_att": np.full(n, 2.0), "S": np.zeros(n), "I": np.full(n, 200.0),
            "Qv": np.full(n, 60.0)}


def test_passive_radiators_heat_while_the_heat_pump_runs():
    n = 16
    plant = dict(mc.DEFAULT_PLANT)
    x0 = np.full(mc.NX, 18.0)
    warm = mc.simulate(SYS, P, plant, x0, np.zeros(mc.NZ), _inp(n), np.full((n, mc.NC), 21.0), np.full(n, 40.0))
    assert warm["Qp"].shape == (n, 2) and (warm["Qp"][:4] > 0).all()
    none = mc.simulate(SYS, P, dict(plant, UA_p=[0.0, 0.0]), x0, np.zeros(mc.NZ), _inp(n),
                       np.full((n, mc.NC), 21.0), np.full(n, 40.0))
    assert warm["T"][-1, 2] > none["T"][-1, 2] + 0.2          # the bathroom gets warmer with its radiator
    assert warm["T"][-1, 3] > none["T"][-1, 3] + 0.2          # and so does the unmeasured corridor
    cold = mc.simulate(SYS, P, plant, np.full(mc.NX, 23.0), np.zeros(mc.NZ), _inp(n),
                       np.full((n, mc.NC), 18.0), np.full(n, 40.0))
    # A hot, circulating circuit heats passive rooms even without a controlled
    # zone heat call.  The physical gate is flow, not thermostat demand.
    assert np.all(cold["Qp"][:2] > 0.0)
    off = mc.simulate(SYS, P, plant, np.full(mc.NX, 23.0), np.zeros(mc.NZ), _inp(n),
                      np.full((n, mc.NC), 18.0), np.full(n, 40.0), actuator=np.zeros(n))
    assert np.allclose(off["Qp"], 0.0)
    half = mc.simulate(SYS, P, plant, np.full(mc.NX, 23.0), np.zeros(mc.NZ), _inp(n),
                       np.full((n, mc.NC), 18.0), np.full(n, 40.0), actuator=np.full(n, 0.5))
    assert half["Qp"][0] == pytest.approx(0.5 * cold["Qp"][0])


def test_measured_emitter_heat_gives_passive_rooms_a_share():
    n = 8
    data = {"dhw": np.zeros(n), "Qhp": np.full(n, 4000.0), "sup_sp": np.full(n, 40.0), "T_o": np.full(n, 2.0),
            "valve": np.ones((n, mc.NC)), "Tz": np.column_stack([np.full(n, 20.0)] * 3 + [np.full(n, np.nan)])}
    q = mc.measured_emitter_heat(dict(mc.DEFAULT_PLANT), data)
    assert q.shape == (n, mc.NZ) and (q[:, 2] > 0).all() and (q[:, 3] > 0).all()


def test_estimator_unmeasured_room_has_no_disturbance():
    est = mc.Estimator(P)
    est.init(np.array([20.0, 20.0, 19.0, np.nan]))
    for _ in range(20):
        est.step(2.0, 2.0, np.zeros(mc.NZ), np.array([20.5, 20.2, 19.4, np.nan]))
    assert np.isfinite(est.T).all() and abs(est.d[3]) < 1e-9
    assert 15.0 < est.T[3] < 22.0                             # estimated from its neighbours


def test_zero_gain_passive_prior_has_finite_log_pack():
    mc.configure({"zones": [
        {"id": "controlled", "floor": 0, "solar": 1.0, "internal": 1.0},
        {"id": "passive", "floor": 0, "controlled": False, "solar": 0.0, "internal": 0.0},
    ], "attic": False})
    p = mc.default_params()
    assert p["g"][-1] == mc.LOG_PRIOR_FLOOR
    assert np.isfinite(mc.pack(p)).all()
    assert np.isfinite(mc.bounds()[0]).all() and np.isfinite(mc.bounds()[1]).all()


def test_controlled_zone_must_be_measured():
    import pytest
    with pytest.raises(ValueError):
        mc.configure({"zones": [{"id": "a", "measured": False}]})
    mc.configure({"zones": [
        {"id": "living", "floor": 0, "envelope": 14.0, "emitter": 80.0, "neighbours": ["corridor"]},
        {"id": "moira", "floor": 0, "envelope": 9.0, "emitter": 40.0, "neighbours": ["corridor"]},
        {"id": "bathroom", "floor": 0, "envelope": 6.0, "emitter": 30.0, "controlled": False},
        {"id": "corridor", "floor": 0, "envelope": 5.0, "emitter": 25.0, "controlled": False, "measured": False},
    ], "attic": False})
