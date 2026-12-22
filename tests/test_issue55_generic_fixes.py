"""FMU-free tests for the issue #55 generic fixes (P1-P4, multizone MPC cost).

Covers:
- P3: simulate() emits Qsrc for a generic supply-actuator plant with an
  identified circuit-loss model (both the endogenous pump-PI path and the
  exogenous-actuator path); plan_terms takes the Qsrc branch and, with the
  circuit model active and q_loss_w=0, prices q_th == Qsrc exactly.  Plant
  classes without the circuit model keep Qsrc absent.
- P2: fit_water_emitter/fit_water_stooklijn on synthetic MIXED-topology data
  run when the required channels exist (common_supply + t_sup) and are skipped
  when independent tank temperatures have no common supply.
- P3: fit_circuit_loss recovers known L(Tw, flow) coefficients on synthetic
  data and rejects pure noise through the r2/bounds gates.
- P1: the deployable prior plant carries heat_eta after the carrier fit.
- P4 history: controlled-zone below-preference/warm tracking remains active;
  official per-signal score bands are a separate view and must not be used to
  silently remove those terms or weaken the measured gate.
"""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

import moprecont.core.mpc_core as mc  # noqa: E402  (same module object as rb.mc)
from bench import run_boptest as rb  # noqa: E402

# Two controlled zones + one passive room (NZ = 3, NC = 2).
_HOUSE = {"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
    {"id": "z2", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
    {"id": "passive", "floor": 0, "controlled": False, "envelope": 12.0,
     "emitter": 50.0, "internal": 0.0, "solar": 0.0},
], "attic": True}

mc.configure(_HOUSE)
P = mc.default_params()


@pytest.fixture(autouse=True)
def _configure_house():
    # Other test modules configure the shared core at import time; restore this
    # module's house for every test.
    mc.configure(_HOUSE)


def _circuit_plant(pump_pi=True):
    plant = dict(mc.DEFAULT_PLANT)
    if pump_pi:
        plant["pump_pi"] = {"k": 0.5, "ti": 3600.0, "ni": 0.9, "ymin": 0.0, "ymax": 1.0,
                            "gain": 1.0, "nominal": 1.0, "zone": 0, "setpoint": 21.0}
    plant["circuit_loss"] = [100.0, 5.0, 50.0]
    plant["_circuit_loss_fit"] = True
    plant["stooklijn"] = [0.0, 1.0, 0.0]
    return plant


def _simulate_inputs(n):
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 8.0), "S": np.zeros(n),
           "I": np.full(n, 200.0), "Qv": np.full(n, 90.0)}
    sp = np.full((n, mc.NC), 21.0)
    sup = np.full(n, 45.0)
    return inp, sp, sup


# --------------------------------------------------------------------------- P3 simulate/plan_terms

@pytest.mark.parametrize("pump_pi", [True, False])
def test_simulate_emits_qsrc_for_circuit_plant(pump_pi):
    n = 24
    plant = _circuit_plant(pump_pi=pump_pi)
    sysd = mc.build_system(P)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)
    inp, sp, sup = _simulate_inputs(n)
    actuator = None if pump_pi else np.full(n, 0.8)
    res = mc.simulate(sysd, P, plant, x0, d0, inp, sp, sup, actuator=actuator)

    assert "Qsrc" in res
    assert res["Qsrc"].shape == (n,)
    # Qsrc = emitted heat (controlled + passive) + identified circuit loss,
    # evaluated at each step's water temperature, flow fraction and ambient.
    flow = res["pump_flow"] if pump_pi else res["actuator"]
    amb = res["T"][:, :mc.NZ].mean(axis=1)      # start-of-step zone temperatures
    expected = res["Q"].sum(axis=1) + res["Qp"].sum(axis=1) + np.array([
        mc.circuit_loss_w(plant["circuit_loss"], res["Tw"][k], flow[k], amb[k])
        for k in range(n)])
    assert np.allclose(res["Qsrc"], expected)
    # The loss term is positive here (Tw 45 C vs ~20 C ambient), so Qsrc
    # exceeds the emitted heat.
    assert np.all(res["Qsrc"] > res["Q"].sum(axis=1) + res["Qp"].sum(axis=1))

    # plan_terms takes the Qsrc branch: with the circuit model active and
    # q_loss_w=0 the gas axis prices q_th == Qsrc exactly (no double count).
    ctx = {"pref": np.full((n, mc.NC), 21.0), "lower": np.full((n, mc.NC), 20.0),
           "upper": np.full((n, mc.NC), 24.0), "warm": np.full((n, mc.NC), 24.0),
           "price_eff": np.full(n, 0.30), "heat_carrier": "gas",
           "price_gas": np.full(n, 0.10), "gas_eta": 0.9, "q_loss_w": 0.0}
    terms = mc.plan_terms(res, ctx, mc.DEFAULT_WEIGHTS)
    expected_kwh = float(np.sum(res["Qsrc"] / 0.9) * mc.DT / 3.6e6)
    assert terms["kwh"] == pytest.approx(expected_kwh)
    # The fallback branch (Q + Qp + q_loss) would price something different.
    fallback_kwh = float(np.sum((res["Q"].sum(axis=1) + res["Qp"].sum(axis=1)) / 0.9)
                         * mc.DT / 3.6e6)
    assert abs(terms["kwh"] - fallback_kwh) > 1e-9

    # The bench zeroes q_loss_w exactly when the circuit model is active.
    assert rb._plant_q_loss_w(plant) == 0.0
    plant_plain = dict(plant)
    del plant_plain["circuit_loss"]
    del plant_plain["_circuit_loss_fit"]
    assert rb._plant_q_loss_w(plant_plain) == float(plant_plain["q_loss"])

    # Without the circuit model Qsrc stays ABSENT (fallback branch unchanged).
    res_plain = mc.simulate(sysd, P, plant_plain, x0, d0, inp, sp, sup,
                            actuator=actuator)
    assert "Qsrc" not in res_plain


def test_circuit_qsrc_predicate_excludes_other_plant_classes():
    plant = _circuit_plant()
    assert mc.emits_circuit_qsrc(plant)
    for key, value in (("storage_c", 1.0e6), ("source_q", [1.0, 0.0, 10.0]),
                       ("coil_target", [0.0, 1.0, 0.0]), ("fcu_pi", {"k": 1.0})):
        other = dict(plant)
        other[key] = value
        assert not mc.emits_circuit_qsrc(other), key
        assert not mc.circuit_loss_eligible(other), key


# --------------------------------------------------------------------------- P2 channel gating

def _mixed_fit_data(n=240, common_supply=True, with_t_sup=True):
    t = np.arange(n)
    sup_sp = 35.0 + 8.0 * np.sin(2 * np.pi * t / 96)
    t_out = 5.0 + 4.0 * np.cos(2 * np.pi * t / 96)
    # One common supply temperature, itself a stooklijn of sup_sp and T_o:
    # T_w = 8 + 0.8*sup_sp - 0.2*T_o (unit-bounded slope, no positive
    # outdoor coefficient).
    t_sup = 8.0 + 0.8 * sup_sp - 0.2 * t_out
    tz = np.column_stack([20.0 + 0.8 * np.sin(2 * np.pi * t / 96 + 0.3),
                          21.0 + 0.8 * np.cos(2 * np.pi * t / 96),
                          19.5 + 0.5 * np.sin(2 * np.pi * t / 48)])
    flow = np.clip(0.7 + 0.3 * np.sin(2 * np.pi * t / 48), 0.4, 1.0)
    # Emitter heat Q = UA * flow * (T_water - T_zone) with UA = 40 W/K.
    qrad = 40.0 * flow[:, None] * (t_sup[:, None] - tz)
    data = {"Tz_interval": tz, "Qrad": qrad, "sup_sp": sup_sp, "T_o": t_out,
            "actuator_meas": flow,
            "water_topology": {"supported_single_tank": False, "kind": "mixed",
                               "common_supply": common_supply}}
    if with_t_sup:
        data["t_sup"] = t_sup
    return data


def test_water_fits_run_on_mixed_topology_with_common_supply():
    plant = dict(mc.DEFAULT_PLANT)
    data = _mixed_fit_data(common_supply=True, with_t_sup=True)
    out_e, info_e = rb.fit_water_emitter(data, plant)
    assert info_e["available"] is True
    assert out_e.get("_water_emitter_fit") is True
    # UA = 40 W/K recovered for both controlled zones and the passive room.
    assert np.allclose(out_e["UA"], [40.0, 40.0], atol=1e-6)
    assert np.allclose(out_e["UA_p"], [40.0], atol=1e-6)

    out_s, info_s = rb.fit_water_stooklijn(data, plant)
    assert info_s["available"] is True
    assert np.allclose(out_s["stooklijn"], [8.0, 0.8, -0.2], atol=1e-6)
    assert out_s.get("_water_stooklijn_fit") is True


def test_water_fits_skipped_on_mixed_topology_without_common_supply():
    plant = dict(mc.DEFAULT_PLANT)
    n = 240
    # No common supply and no t_sup: independent tank temperatures must never
    # be averaged or mapped onto zones.
    data = _mixed_fit_data(common_supply=False, with_t_sup=False)
    data["Tw"] = np.column_stack([np.full(n, 40.0), np.full(n, 55.0),
                                  np.full(n, 50.0)])
    out_e, info_e = rb.fit_water_emitter(data, plant)
    assert info_e["available"] is False
    assert "_water_emitter_fit" not in out_e
    out_s, info_s = rb.fit_water_stooklijn(data, plant)
    assert info_s["available"] is False
    assert "_water_stooklijn_fit" not in out_s

    # Same independent tanks, but a single common supply channel with
    # common_supply: the multi-column Tw is rejected under the mixed topology,
    # the t_sup fallback broadcasts, and both fits run.
    data2 = _mixed_fit_data(common_supply=True, with_t_sup=True)
    data2["Tw"] = np.column_stack([np.full(n, 40.0), np.full(n, 55.0),
                                   np.full(n, 50.0)])
    out_e2, info_e2 = rb.fit_water_emitter(data2, plant)
    assert info_e2["available"] is True
    assert np.allclose(out_e2["UA"], [40.0, 40.0], atol=1e-6)
    out_s2, info_s2 = rb.fit_water_stooklijn(data2, plant)
    assert info_s2["available"] is True
    assert np.allclose(out_s2["stooklijn"], [8.0, 0.8, -0.2], atol=1e-6)


# --------------------------------------------------------------------------- P3 circuit-loss fit

def _circuit_fit_data(n=300, noise=False, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    tz = np.column_stack([20.0 + 0.5 * np.sin(2 * np.pi * t / 96),
                          21.0 + 0.5 * np.cos(2 * np.pi * t / 96),
                          19.5 + 0.3 * np.sin(2 * np.pi * t / 48)])
    t_amb = tz.mean(axis=1)
    tw = 35.0 + 8.0 * np.sin(2 * np.pi * t / 96 + 0.7)
    flow = np.clip(0.6 + 0.4 * np.sin(2 * np.pi * t / 48), 0.1, 1.0)
    d_t = np.maximum(tw - t_amb, 0.0)
    if noise:
        loss = rng.normal(300.0, 150.0, n)          # pure noise: no signal
    else:
        loss = 120.0 + 6.0 * d_t + 80.0 * flow      # known L(Tw, flow)
    q_emit = 1500.0 + 500.0 * np.sin(2 * np.pi * t / 96 + 2.0)
    qsrc = q_emit + loss
    shares = np.array([0.5, 0.3, 0.2])
    qrad = q_emit[:, None] * shares[None, :]
    return {"Qsrc": qsrc, "Qrad": qrad, "Tz_interval": tz, "t_sup": tw,
            "actuator_meas": flow, "w": np.ones(n)}


def test_fit_circuit_loss_recovers_known_coefficients():
    plant = dict(mc.DEFAULT_PLANT)
    data = _circuit_fit_data()
    out, info = rb.fit_circuit_loss(data, plant)
    assert info["available"] is True
    assert np.allclose(out["circuit_loss"], [120.0, 6.0, 80.0], atol=1e-6)
    assert out.get("_circuit_loss_fit") is True
    assert info["r2"] > 0.99
    # The input plant object is not mutated.
    assert "circuit_loss" not in plant


def test_fit_circuit_loss_rejects_pure_noise():
    plant = dict(mc.DEFAULT_PLANT)
    data = _circuit_fit_data(noise=True)
    out, info = rb.fit_circuit_loss(data, plant)
    assert info["available"] is False
    assert "circuit_loss" not in out


def test_fit_circuit_loss_fail_closed_on_bad_channels():
    plant = dict(mc.DEFAULT_PLANT)
    data = _circuit_fit_data()
    # Emitter heat channel covers only the controlled zones (NC < NZ): the
    # loss would absorb unmeasured passive emission.
    bad = dict(data)
    bad["Qrad"] = data["Qrad"][:, :mc.NC]
    out, info = rb.fit_circuit_loss(bad, plant)
    assert info["available"] is False
    # Emitter heat channel duplicating the source heat carries no loss signal.
    dup = dict(data)
    dup["Qrad"] = np.repeat(data["Qsrc"][:, None], mc.NZ, axis=1)
    out, info = rb.fit_circuit_loss(dup, plant)
    assert info["available"] is False
    # Plants that already emit their own Qsrc keep their established path.
    storage = dict(plant, storage_c=1.0e6)
    out, info = rb.fit_circuit_loss(data, storage)
    assert info["available"] is False
    assert "circuit_loss" not in out


# --------------------------------------------------------------------------- P1 prior heat_eta

def _carrier_dataset(days=3.0, eta=0.9, seed=5):
    rng = np.random.default_rng(seed)
    n = int(days * 96)
    qsrc = 1000.0 + 200.0 * np.sin(2 * np.pi * np.arange(n) / 96)
    d = {"T_o": 6.0 + 4.0 * np.sin(2 * np.pi * np.arange(n) / 96) + rng.normal(0, 0.3, n),
         "S": np.zeros(n), "I": np.full(n, 250.0), "Qv": np.full(n, 90.0),
         "Qrad": np.full((n, mc.NC), 500.0), "Tz": np.full((n, mc.NZ), 20.0),
         "sp": np.full((n, mc.NC), 21.0), "sup_sp": np.full(n, 40.0),
         "Qsrc": qsrc, "Qenergy": qsrc / eta}
    d["T_att"] = d["T_o"] + 3.0
    d["w"] = np.ones(n)
    return d


def test_prior_plant_carries_heat_eta_after_carrier_fit(monkeypatch):
    # Issue #55 P1: when the gate deploys the prior, the deployed plant must
    # carry the train-split-identified heat_eta (otherwise ctx gas_eta defaults
    # to 1.0 while the KPI gas axis is Qsrc/0.9).
    d = _carrier_dataset(eta=0.9)
    original_plant = dict(mc.DEFAULT_PLANT)
    monkeypatch.setattr(mc, "fit_building",
                        lambda *a, **k: (dict(P, _name="candidate"),
                                         {"rmse_all": 1.0, "unc": {}}))
    monkeypatch.setattr(mc, "calibrate_emitters", lambda p, plant, train: (plant, {}))
    monkeypatch.setattr(mc, "score",
                        lambda p, *a, **k: {"rmse_all": 3.0 if p.get("_name") == "candidate" else 2.0})
    monkeypatch.setattr(mc, "closed_loop_score",
                        lambda p, *a, **k: 2.0 if p.get("_name") == "candidate" else 1.0)
    monkeypatch.setattr(mc, "closed_loop_score_sim",
                        lambda p, plant, *a, **k: 10.0 if p.get("_name") == "candidate" else 5.0)

    _p, plant_fit, info = rb.fit_with_gate(
        d, P, original_plant, tau_s=None, allow_source=False, allow_coil=False,
        identify_heat_carrier=True)
    assert info["accepted"] == "prior", info
    assert info["heat_carrier"]["available"] is True
    assert info["heat_carrier"]["eta"] == pytest.approx(0.9)
    # The deployed prior carries the identified efficiency...
    assert plant_fit.get("heat_eta") == pytest.approx(0.9)
    # ...without mutating the caller's plant object.
    assert "heat_eta" not in original_plant

    # Without the carrier fit the prior keeps no heat_eta (gas_eta defaults to 1).
    _p2, plant2, _info2 = rb.fit_with_gate(
        d, P, original_plant, tau_s=None, allow_source=False, allow_coil=False,
        identify_heat_carrier=False)
    assert "heat_eta" not in plant2

