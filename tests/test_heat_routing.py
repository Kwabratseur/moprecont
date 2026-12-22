"""Physical heat-input routing regressions (issue #55).

The tests use an independent module copy because mpc_core keeps the configured
house in module globals.  They check energy conservation and the input matrices,
not a case-specific temperature trajectory.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
_spec = importlib.util.spec_from_file_location(
    "mpc_core_heat_routing_copy", os.path.join(ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def _configure_two_zones():
    mc.configure({"zones": [
        {"id": "floor", "floor": 0, "emitter": 60.0, "emitter_types": ["floor"],
         "internal": 0.6, "solar": 0.6},
        {"id": "radiator", "floor": 1, "emitter": 45.0, "emitter_types": ["radiator"],
         "internal": 0.4, "solar": 0.4},
    ], "attic": True, "floor_envelope": 3.0, "calibration": 1.0})
    return mc.default_params()


def test_split_gains_conserve_energy_and_use_radiant_route():
    p = _configure_two_zones()
    p["r_zone"] = np.array([0.25])
    direct, mass, vent = mc.zone_heat_inputs_split(
        p, 1000.0, 400.0, 60.0, np.array([20.0, 21.0]),
        S_rad=1000.0, S_con=0.0, I_rad=240.0, I_con=160.0, I_lat=40.0)
    direct = np.asarray(direct).reshape(-1)
    mass = np.asarray(mass).reshape(-1)
    radiant = p["g"] * 1000.0 + p["kI"][0] * mc.INT_SHARE * 240.0
    expected_mass = 0.75 * radiant
    expected_direct = (p["kI"][0] * mc.INT_SHARE * (160.0 + 40.0)
                       + p["b"] + 0.25 * radiant)
    assert np.allclose(mass, expected_mass)
    assert np.allclose(direct, expected_direct)
    # Solar + sensible internal + latent internal are conserved; only the
    # route changes.  Ventilation remains a separate zone-air input.
    assert np.allclose(direct + mass,
                       p["g"] * 1000.0 + p["kI"][0] * mc.INT_SHARE * 440.0 + p["b"])
    assert np.allclose(vent, mc.RHO_C * 60.0 / mc.NZ)


def test_emitter_fs_bounds_follow_emitter_type():
    _configure_two_zones()
    lo, hi = mc.bounds()
    offset = 0
    fs_slice = None
    for name, n, *_ in mc.PARAM_SPEC:
        if name == "fs":
            fs_slice = slice(offset, offset + n)
            break
        offset += n
    assert fs_slice is not None
    # floor zone can use the slab route, radiator zone cannot invent one.
    assert lo[fs_slice][0] == 0.0 and hi[fs_slice][0] == 1.0
    assert lo[fs_slice][1] == 0.0 and hi[fs_slice][1] == 0.0


def test_simulate_rejects_ambiguous_multizone_setpoints():
    p = _configure_two_zones()
    plant = dict(mc.DEFAULT_PLANT, q_max=12000.0)
    inp = {"T_o": np.full(1, 5.0), "T_att": np.full(1, 8.0),
           "S": np.zeros(1), "I": np.zeros(1), "Qv": np.full(1, 60.0)}
    args = (mc.build_system(p), p, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp)
    with pytest.raises(ValueError, match="setpoints"):
        mc.simulate(*args, np.full((1, 1), 21.0), np.full(1, 40.0))
    with pytest.raises(ValueError, match="setpoints"):
        mc.optimise(mc.build_system(p), p, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ), inp,
                    np.full((1, 1), 21.0), np.full(1, 40.0), {})
    with pytest.raises(ValueError, match="emitter heat"):
        mc.pad_q(np.zeros((1, 1)))
    res = mc.simulate(*args, np.array([[20.0, 22.0]]), np.full(1, 40.0))
    assert res["Q"].shape == (1, 2)
    assert mc.pad_q(np.zeros((1, 2))).shape == (1, mc.NZ)


def test_closed_loop_heat_score_includes_passive_room_heat(monkeypatch):
    mc.configure({"zones": [
        {"id": "controlled", "floor": 0, "emitter": 50.0, "solar": 1.0, "internal": 1.0},
        {"id": "passive", "floor": 0, "controlled": False, "emitter": 30.0,
         "solar": 0.0, "internal": 0.0},
    ], "attic": False})
    p = mc.default_params()
    n = 2
    data = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0),
            "Qrad": np.array([[0.0, 123.0], [0.0, 123.0]]),
            "Tz": np.full((n, mc.NZ), 20.0),
            "sp": np.full((n, mc.NC), 21.0), "sup_sp": np.full(n, 40.0)}

    def fake_sim(sys, p_arg, plant, x0, d0, inp, sp, sup, *args, **kwargs):
        return {"Q": np.zeros((len(sup), mc.NC)),
                "Qp": np.full((len(sup), mc.NZ - mc.NC), 123.0)}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    score = mc.closed_loop_heat_score(p, dict(mc.DEFAULT_PLANT), data, [0], L=1)
    assert score == pytest.approx(0.0)


def test_estimator_separates_direct_emitter_and_mass_heat():
    mc.configure({"zones": [{"id": "air", "floor": 0, "emitter": 50.0,
                             "emitter_types": ["radiator"]}],
                  "attic": False, "floor_envelope": 3.0, "calibration": 1.0})
    p = mc.default_params()
    est = mc.Estimator(p)
    est.init(np.array([20.0]), Tm=np.array([19.0]))
    x0 = est.x.copy()
    direct = np.array([100.0])
    emitter = np.array([1000.0])
    mass = np.array([500.0])
    est.step(5.0, 8.0, direct, np.array([20.1]), emitter, mass)
    ad, bd = mc.build_system(p)
    b0, b1 = mc.heat_input_matrices(p)
    expected = (ad @ x0[:mc.NX] + bd[:, 0] * 5.0 + bd[:, 1] * 8.0
                + b0 @ direct + b1 @ mass + bd[:, 2:] @ emitter)
    # F also contains the (zero) disturbance state; x0 has zero disturbances.
    assert np.allclose(est.T_predict, expected)
