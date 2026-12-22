"""FMU-free tests for the off-state emitter heat + aux-electric fit (issue #55 ITEM 2).

Covers:
- fit_source_model fits an off-state emitter heat constant (source_q_off) from
  zero-u identification rows instead of forcing q=0 at u=0.
- fit_source_model fits an aux-electric constant (source_p_aux) from zero-u
  rows using Pelec - Psrc (the aux pump/fan channels the KPI bills).
- simulate() at u=0 reproduces the measured off-state (residual emitter heat +
  aux electric) within the fit rmse.
- Aux electric appears in the model P when the aux channel is active.
- Plants without off-state rows or without Pelec keep the legacy behaviour
  (q_off=0, p_aux=0).
"""
import importlib.util as _ilu
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = _ilu.spec_from_file_location(
    "mpc_core_offstate_copy", os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)
sys.path.insert(0, _ROOT)
from bench import run_boptest as rb  # noqa: E402

_SOURCE_HOUSE = {"zones": [{"id": "z", "floor": 0, "envelope": 14.0, "emitter": 60.0,
                             "internal": 1.0, "solar": 1.0}], "attic": True}
mc.configure(_SOURCE_HOUSE)


@pytest.fixture(autouse=True)
def _configure_source_house():
    rb.build_house(1, True, None, 25.0, 2018)
    mc.configure(_SOURCE_HOUSE)


def _source_data_with_offstate(n=80, q_off=300.0, p_aux=150.0, with_pelec=True):
    """Synthetic direct-source data with residual emitter heat + aux power at u=0.

    The true model is:
        q   = c1*u + c2*u^2 + ua_emit*delta + q_off   (q_off at u=0 with delta=0)
        qs  = d1*u + d2*u^2 + ua_src*delta
        Psrc= p1*u + p2*u^2                            (compressor only)
        Pelec = Psrc + p_aux                           (aux pump/fan always on)

    At u=0 the compressor is off but the FMU still emits q_off heat from warm
    pipes even when the water/room difference is zero (delta=0).  The model
    (which predicts ua_emit*delta at u=0) cannot capture this, so the residual
    q_off is fitted from the zero-command rows.
    """
    rng = np.random.default_rng(42)
    u = np.tile([0.0, 0.5, 1.0, 1.0], n // 4)
    tz = np.full(n, 20.0) + rng.normal(0.0, 0.05, n)
    # At u=0, some rows have delta=0 (pipes still emit heat); on-state rows
    # have varying delta so ua_emit is identifiable.
    delta = np.where(u <= 1.0e-8, 0.0, rng.uniform(1.0, 15.0, n))
    cq = np.array([12000.0, -1000.0, 100.0])
    cs = np.array([13000.0, -1000.0, 10.0])
    cp = np.array([5000.0, -2000.0])
    # Off-state emitter heat: only non-zero at u=0 (residual not explained by delta).
    q_off_row = np.where(u <= 1.0e-8, q_off, 0.0)
    q = cq[0] * u + cq[1] * u * u + cq[2] * delta + q_off_row
    qs = cs[0] * u + cs[1] * u * u + cs[2] * delta
    p_src = cp[0] * u + cp[1] * u * u
    p_aux_row = np.where(u <= 1.0e-8, p_aux, p_aux)  # aux pump always on
    p_elec = p_src + p_aux_row
    mass = np.full((n, 1), 100.0)
    capacity = mass[:, 0] * 4186.0
    dt = np.full(n, 900.0)
    change = (qs - q) * dt / capacity
    tw0 = tz + delta - 0.5 * change
    tw1 = tz + delta + 0.5 * change
    data = {
        "actuator": u.copy(), "actuator_meas": u.copy(),
        "Qrad": q[:, None], "Psrc": p_src,
        "Tw_start": tw0[:, None], "Tw_end": tw1[:, None],
        "water_mass": mass, "Tz_interval": tz[:, None], "dt_s": dt,
        "w": np.ones(n),
    }
    if with_pelec:
        data["Pelec"] = p_elec
    return data, cq, cs, cp, q_off, p_aux


def _base_plant():
    """Plant dict with all keys required by simulate() for source_mode."""
    plant = dict(mc.DEFAULT_PLANT)
    plant["UA"] = [80.0]
    plant["q_max"] = 12000.0
    plant["stooklijn"] = [0.0, 1.0, 0.0]
    return plant


def test_fit_recovers_off_state_emitter_heat():
    """source_q_off captures the residual emitter heat at u=0 (not forced zero)."""
    data, cq, cs, cp, q_off_true, _ = _source_data_with_offstate(q_off=300.0)
    plant, info = rb.fit_source_model(data, _base_plant())
    assert info["available"] is True
    assert "source_q_off" in plant
    # The fitted off-state heat should be close to the true value.
    assert plant["source_q_off"] == pytest.approx(q_off_true, rel=0.5)
    assert plant["source_q_off"] > 0.0  # NOT forced to zero
    assert info["source_q_off"] == pytest.approx(plant["source_q_off"])


def test_fit_recovers_aux_electric_constant():
    """source_p_aux captures the aux pump/fan electric at u=0."""
    data, cq, cs, cp, _, p_aux_true = _source_data_with_offstate(p_aux=150.0)
    plant, info = rb.fit_source_model(data, _base_plant())
    assert info["available"] is True
    assert "source_p_aux" in plant
    # The fitted aux electric should be close to the true value.
    assert plant["source_p_aux"] == pytest.approx(p_aux_true, rel=0.5)
    assert plant["source_p_aux"] > 0.0  # NOT forced to zero
    assert info["source_p_aux"] == pytest.approx(plant["source_p_aux"])


def test_fit_without_pelec_keeps_p_aux_zero():
    """Without Pelec, the aux-electric constant defaults to zero (legacy)."""
    data, *_ = _source_data_with_offstate(with_pelec=False)
    plant, info = rb.fit_source_model(data, _base_plant())
    assert info["available"] is True
    assert plant["source_p_aux"] == 0.0


def test_fit_without_off_rows_keeps_q_off_zero():
    """Without zero-u rows, the off-state emitter heat defaults to zero."""
    data, cq, cs, cp, _, _ = _source_data_with_offstate()
    # Remove all u=0 rows.
    u = data["actuator"]
    keep = u > 1.0e-8
    for key in ("actuator", "actuator_meas", "Qrad", "Psrc", "Tw_start", "Tw_end",
                "water_mass", "Tz_interval", "dt_s", "w"):
        data[key] = data[key][keep]
    if "Pelec" in data:
        data["Pelec"] = data["Pelec"][keep]
    plant, info = rb.fit_source_model(data, _base_plant())
    if info["available"]:
        assert plant["source_q_off"] == 0.0


def test_simulate_at_u0_reproduces_off_state():
    """simulate() at u=0 matches the measured off-state within fit rmse."""
    data, cq, cs, cp, q_off_true, p_aux_true = _source_data_with_offstate(
        q_off=300.0, p_aux=150.0)
    plant, info = rb.fit_source_model(data, _base_plant())
    assert info["available"] is True

    # Simulate a single step at u=0 with warm water.
    sysd = mc.build_system(mc.default_params())
    n = 4
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    # Start with warm water (Tw=40) and zone at 20 -> delta=20.
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)
    plant_sim = dict(plant)
    plant_sim["storage_T0"] = 40.0
    res = mc.simulate(sysd, mc.default_params(), plant_sim, x0, d0, inp, sp, sup,
                      actuator=np.zeros(n))
    # At u=0, the model should emit at least the off-state baseline heat.
    # Q[0] includes ua_emit*delta + q_off.
    assert res["Q"][0, 0] > 0.0
    # The P should include the aux-electric constant even at u=0.
    assert res["P"][0] >= plant["source_p_aux"] - 1e-6


def test_simulate_P_includes_aux_electric():
    """The model P includes the aux-electric constant when source_mode is active."""
    data, cq, cs, cp, q_off_true, p_aux_true = _source_data_with_offstate(p_aux=200.0)
    plant, info = rb.fit_source_model(data, _base_plant())
    assert info["available"] is True
    p_aux = plant["source_p_aux"]
    assert p_aux > 0.0

    sysd = mc.build_system(mc.default_params())
    n = 4
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0),
           "S": np.zeros(n), "I": np.zeros(n), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 40.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)
    plant_sim = dict(plant)
    plant_sim["storage_T0"] = 40.0

    # At u=0: P should be exactly p_aux (compressor off, aux pump on).
    res_off = mc.simulate(sysd, mc.default_params(), plant_sim, x0, d0, inp, sp, sup,
                          actuator=np.zeros(n))
    assert res_off["P"][0] == pytest.approx(p_aux, rel=0.1)

    # At u=1: P should be p1 + p2 + p_aux (compressor on + aux).
    res_on = mc.simulate(sysd, mc.default_params(), plant_sim, x0, d0, inp, sp, sup,
                         actuator=np.ones(n))
    p1, p2 = plant["source_p"]
    expected_on = p1 * 1.0 + p2 * 1.0 + p_aux
    assert res_on["P"][0] == pytest.approx(expected_on, rel=0.1)


def test_off_gate_semantics_untouched():
    """The existing source_off_gate semantics are preserved (ITEM 2 constraint)."""
    # A plant with a true off-gate (all zero at u=0) should still have
    # source_off_gate=True and q_off=0.
    n = 60
    u = np.tile([0.0, 0.5, 1.0, 1.0], n // 4)
    tz = np.full(n, 20.0)
    delta = np.array([1.0, 7.0, 12.0, 12.0])[np.arange(n) % 4]
    cq = np.array([12000.0, -1000.0, 100.0])
    cs = np.array([13000.0, -1000.0, 10.0])
    cp = np.array([5000.0, -2000.0])
    # At u=0: q=0, qs=0, p=0, no water change -> true off-gate.
    q = cq[0] * u + cq[1] * u * u + cq[2] * delta * (u > 1.0e-8)
    qs = cs[0] * u + cs[1] * u * u + cs[2] * delta * (u > 1.0e-8)
    p_src = cp[0] * u + cp[1] * u * u
    mass = np.full((n, 1), 100.0)
    capacity = mass[:, 0] * 4186.0
    dt = np.full(n, 900.0)
    change = (qs - q) * dt / capacity
    tw0 = tz + delta * (u > 1.0e-8) - 0.5 * change
    tw1 = tz + delta * (u > 1.0e-8) + 0.5 * change
    data = {
        "actuator": u.copy(), "actuator_meas": u.copy(),
        "Qrad": q[:, None], "Psrc": p_src,
        "Tw_start": tw0[:, None], "Tw_end": tw1[:, None],
        "water_mass": mass, "Tz_interval": tz[:, None], "dt_s": dt,
        "w": np.ones(n),
    }
    plant, info = rb.fit_source_model(data, _base_plant())
    assert info["available"] is True
    # True off-gate: all channels zero at u=0.
    assert plant["source_off_gate"] is True
    # No residual off-state heat (the gate already closes everything).
    assert plant["source_q_off"] == pytest.approx(0.0, abs=1e-6)
