"""Regression tests for the interval, actuator and causal-core review fixes."""
import importlib.util as _ilu
import os

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_review_fixes", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
mc.configure({"zones": [{"id": "z", "floor": 0, "envelope": 14.0,
                          "emitter": 60.0, "internal": 1.0, "solar": 1.0}],
              "attic": True})


def _inp(n):
    return {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
            "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}


def test_explicit_control_upper_is_a_hard_optimizer_bound():
    p = mc.default_params()
    plant = dict(mc.DEFAULT_PLANT)
    n = 4
    sp = np.full((n, 1), 25.0)  # deliberately above the hard upper band
    sup = np.full(n, 40.0)
    ctx = {"pref": np.full((n, 1), 21.0),
           "lower": np.full((n, 1), 20.0), "upper": np.full((n, 1), 22.0),
           "control_lower": np.full((n, 1), 20.0),
           "control_upper": np.full((n, 1), 22.0),
           "price_eff": np.full(n, 0.3)}
    opt = mc.optimise(mc.build_system(p), p, plant, np.full(mc.NX, 20.0), np.zeros(mc.NZ),
                      _inp(n), sp, sup, ctx, shift_set=(0.0,), zone_offsets=(0.0,),
                      sup_delta=(0,), passes=1, weights={"w_term": 0.0})
    assert np.all(opt["sp"] <= 22.0 + mc.THERMOSTAT_OFFSET + 1e-9)


def test_validation_actuator_policy_never_replays_internal_or_measured_oracle():
    internal = {"actuator_policy": "internal_pi", "actuator_deployable": False,
                "actuator": np.array([1.0]), "actuator_meas": np.array([0.0])}
    assert mc._validation_actuator(internal) is None
    supply = {"actuator_policy": "supply_derived", "actuator_deployable": False,
              "sup_sp": np.array([20.0, 30.0, 40.0]), "actuator_off_supply": 20.0,
              "actuator": np.array([1.0, 1.0, 1.0]),
              "actuator_meas": np.array([0.0, 0.0, 0.0])}
    assert mc._validation_actuator(supply).tolist() == [False, True, True]
    explicit = {"actuator_policy": "explicit_override", "actuator_deployable": True,
                "actuator": np.array([0.25]), "actuator_meas": np.array([1.0])}
    assert mc._validation_actuator(explicit).tolist() == [0.25]
    # Legacy datasets without provenance retain their old replay convention.
    legacy = {"actuator_deployable": True, "actuator": np.array([0.25]),
              "actuator_meas": np.array([1.0])}
    assert mc._validation_actuator(legacy).tolist() == [1.0]


def test_measured_emitter_heat_is_causal_and_preserves_missing_heat():
    plant = dict(mc.DEFAULT_PLANT, UA=[100.0], q_loss=0.0, leak=0.0,
                 stooklijn=[0.0, 1.0, 0.0])
    n = 9
    data = {"dhw": np.zeros(n), "Qhp": np.zeros(n), "sup_sp": np.full(n, 40.0),
            "T_o": np.full(n, 5.0), "Tz": np.full((n, 1), 20.0),
            "valve": np.ones((n, 1))}
    data["Qhp"][6] = 4000.0
    first = mc.measured_emitter_heat(plant, data)
    later = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
    later["Qhp"][7] = 8000.0  # future impulse must not alter rows through 6
    second = mc.measured_emitter_heat(plant, later)
    assert np.allclose(first[:6], second[:6])
    assert first[6] > 0.0
    missing = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
    missing["Qhp"][2] = np.nan
    masked = mc.measured_emitter_heat(plant, missing)
    assert np.isnan(masked[2, 0])


def test_mixed_water_topology_fails_closed_for_storage_simulation():
    plant = dict(mc.DEFAULT_PLANT, storage_c=1000.0,
                 water_topology={"supported_single_tank": False})
    with pytest.raises(ValueError, match="single-tank"):
        mc.simulate(mc.build_system(mc.default_params()), mc.default_params(), plant,
                    np.full(mc.NX, 20.0), np.zeros(mc.NZ), _inp(1),
                    np.full((1, mc.NC), 21.0), np.full(1, 40.0))
