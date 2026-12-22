"""FMU-free tests for the gas-boiler objective/accounting fixes (issue #55).

Covers:
- plan_terms gas branch includes passive-zone heat (Qp) when Qsrc is absent.
- plan_terms gas branch does NOT double-count Qp when Qsrc is present
  (source heat already covers passive zones and losses).
- qloss from ctx is included exactly once in the Qsrc-None branch.
- run_boptest thermal ctx uses plant['q_loss'] instead of forcing 0.0.
- Legacy plants without q_loss keep 0.
- Electric (non-gas) branch and split_fcu cooling sign behavior are unchanged.
"""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "mpc_core_gas_accounting_copy",
    os.path.join(_ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

from bench import run_boptest as rb  # noqa: E402

# Configure a multi-zone house: 2 controlled zones + 1 passive zone.
mc.configure({"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
    {"id": "z2", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
    {"id": "passive", "floor": 0, "controlled": False, "envelope": 12.0,
     "emitter": 50.0, "internal": 0.0, "solar": 0.0},
], "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)
PLANT = dict(mc.DEFAULT_PLANT)

N = 8
DT = mc.DT


def _make_res(q_controlled, q_passive, q_src=None, split_fcu=False):
    """Build a minimal simulation result dict for plan_terms testing.

    q_controlled: (N, NC) array of controlled-zone heat
    q_passive:    (N, NZ-NC) array of passive-zone heat (Qp)
    q_src:        optional (N,) source heat (Qsrc)
    split_fcu:    if True, include Qheat/Qcool/Pcool keys
    """
    NC = mc.NC
    NZ = mc.NZ
    res = {
        "T": np.full((N + 1, NZ), 20.0),
        "P": np.zeros(N),
        "Q": q_controlled,
        "Qp": q_passive,
    }
    if q_src is not None:
        res["Qsrc"] = q_src
    if split_fcu:
        res["Qheat"] = np.maximum(q_controlled, 0.0)
        res["Qcool"] = np.zeros_like(q_controlled)
        res["Pcool"] = np.zeros(N)
    return res


def _make_ctx(price_gas=0.10, q_loss_w=250.0, heat_carrier="gas"):
    sp = np.full((N, mc.NC), 21.0)
    return {
        "pref": sp,
        "lower": sp - 1.0,
        "upper": sp + 3.0,
        "warm": sp + 3.0,
        "price_eff": np.full(N, 0.30),
        "price_gas": np.full(N, price_gas),
        "heat_carrier": heat_carrier,
        "gas_eta": 0.95,
        "q_loss_w": q_loss_w,
    }


# ---------------------------------------------------------------------------
# plan_terms gas branch: Qp inclusion when Qsrc is None
# ---------------------------------------------------------------------------

def test_plan_terms_gas_includes_passive_heat_when_qsrc_none():
    """When Qsrc is None, q_th must include passive-zone heat Qp."""
    q_ctrl = np.full((N, mc.NC), 500.0)   # 500 W per controlled zone
    q_pass = np.full((N, mc.NZ - mc.NC), 200.0)  # 200 W passive zone
    res = _make_res(q_ctrl, q_pass, q_src=None)
    ctx = _make_ctx(price_gas=0.10, q_loss_w=250.0)

    terms_with_qp = mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS))

    # Same res but with Qp = 0
    res_no_qp = _make_res(q_ctrl, np.zeros_like(q_pass), q_src=None)
    terms_no_qp = mc.plan_terms(res_no_qp, ctx, dict(mc.DEFAULT_WEIGHTS))

    # q_th with Qp = controlled + passive + qloss
    # q_th without Qp = controlled + qloss
    # The difference in kwh should reflect the passive heat / eta
    eta = 0.95
    qp_total = float(np.sum(q_pass) * DT / 3.6e6)  # kWh_thermal of passive heat
    expected_kwh_diff = qp_total / eta
    actual_kwh_diff = terms_with_qp["kwh"] - terms_no_qp["kwh"]
    assert abs(actual_kwh_diff - expected_kwh_diff) < 1e-9, (
        actual_kwh_diff, expected_kwh_diff)

    # Energy difference should also reflect the passive heat at gas price
    price = 0.10
    expected_energy_diff = price * qp_total / eta
    actual_energy_diff = terms_with_qp["energie"] - terms_no_qp["energie"]
    assert abs(actual_energy_diff - expected_energy_diff) < 1e-9, (
        actual_energy_diff, expected_energy_diff)


def test_plan_terms_gas_excludes_passive_heat_when_qsrc_present():
    """When Qsrc is present, Qp must NOT be added again (source heat covers it)."""
    q_ctrl = np.full((N, mc.NC), 500.0)
    q_pass = np.full((N, mc.NZ - mc.NC), 200.0)
    q_src = np.full(N, 2000.0)  # source heat that already includes passive
    res = _make_res(q_ctrl, q_pass, q_src=q_src)
    ctx = _make_ctx(price_gas=0.10, q_loss_w=250.0)

    terms = mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS))

    # q_th should be q_src + qloss (where q_src > 1), NOT q_src + qp + qloss
    eta = 0.95
    qloss = 250.0
    expected_q_th = q_src + np.where(q_src > 1.0, qloss, 0.0)
    expected_kwh = float(np.sum(expected_q_th / eta) * DT / 3.6e6)
    assert abs(terms["kwh"] - expected_kwh) < 1e-9, (terms["kwh"], expected_kwh)

    # Verify that adding Qp would give a different (wrong) result
    wrong_q_th = expected_q_th + q_pass.sum(axis=1)
    wrong_kwh = float(np.sum(wrong_q_th / eta) * DT / 3.6e6)
    assert abs(terms["kwh"] - wrong_kwh) > 1e-6, "Qp should NOT be added when Qsrc is present"


def test_plan_terms_gas_qloss_included_exactly_once_qsrc_none():
    """qloss from ctx is included exactly once in the Qsrc-None branch."""
    q_ctrl = np.full((N, mc.NC), 500.0)
    q_pass = np.full((N, mc.NZ - mc.NC), 200.0)
    res = _make_res(q_ctrl, q_pass, q_src=None)
    qloss = 250.0
    ctx = _make_ctx(price_gas=0.10, q_loss_w=qloss)

    terms = mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS))

    # Expected q_th = controlled + passive + qloss
    eta = 0.95
    expected_q_th = q_ctrl.sum(axis=1) + q_pass.sum(axis=1) + qloss
    expected_kwh = float(np.sum(expected_q_th / eta) * DT / 3.6e6)
    assert abs(terms["kwh"] - expected_kwh) < 1e-9, (terms["kwh"], expected_kwh)

    # Verify it's NOT double-counted: qloss added twice would give a different result
    double_q_th = q_ctrl.sum(axis=1) + q_pass.sum(axis=1) + 2 * qloss
    double_kwh = float(np.sum(double_q_th / eta) * DT / 3.6e6)
    assert abs(terms["kwh"] - double_kwh) > 1e-6, "qloss should NOT be double-counted"


def test_plan_terms_gas_qloss_not_double_counted_in_qsrc_branch():
    """qloss is not double-counted in the Qsrc branch (it's part of Qsrc already)."""
    q_ctrl = np.full((N, mc.NC), 500.0)
    q_pass = np.full((N, mc.NZ - mc.NC), 200.0)
    q_src = np.full(N, 2000.0)
    res = _make_res(q_ctrl, q_pass, q_src=q_src)
    qloss = 250.0
    ctx = _make_ctx(price_gas=0.10, q_loss_w=qloss)

    terms = mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS))

    # In the Qsrc branch: q_th = q_src + where(q_src > 1, qloss, 0)
    # qloss is added once (conditionally), not on top of Qp
    eta = 0.95
    expected_q_th = q_src + np.where(q_src > 1.0, qloss, 0.0)
    expected_kwh = float(np.sum(expected_q_th / eta) * DT / 3.6e6)
    assert abs(terms["kwh"] - expected_kwh) < 1e-9


# ---------------------------------------------------------------------------
# split_fcu cooling sign behavior
# ---------------------------------------------------------------------------

def test_plan_terms_gas_split_fcu_cooling_sign_unchanged():
    """split_fcu cooling sign handling: only positive heat consumes gas."""
    # Controlled zones with mixed heating and cooling
    q_ctrl = np.array([[500.0, -300.0]] * N)  # zone 0 heating, zone 1 cooling
    q_pass = np.full((N, mc.NZ - mc.NC), 100.0)
    res = _make_res(q_ctrl, q_pass, q_src=None, split_fcu=True)
    ctx = _make_ctx(price_gas=0.10, q_loss_w=250.0)

    terms = mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS))

    # In split_fcu mode, Qheat = max(Q, 0), so cooling (negative) is excluded
    # from the gas bill. q_th = Qheat.sum + Qp.sum + qloss
    eta = 0.95
    qheat = np.maximum(q_ctrl, 0.0)
    expected_q_th = qheat.sum(axis=1) + q_pass.sum(axis=1) + 250.0
    expected_kwh = float(np.sum(expected_q_th / eta) * DT / 3.6e6)
    assert abs(terms["kwh"] - expected_kwh) < 1e-9, (terms["kwh"], expected_kwh)

    # Verify cooling is NOT subtracted (would give lower kwh)
    wrong_q_th = q_ctrl.sum(axis=1) + q_pass.sum(axis=1) + 250.0  # includes negative cooling
    wrong_kwh = float(np.sum(wrong_q_th / eta) * DT / 3.6e6)
    assert abs(terms["kwh"] - wrong_kwh) > 1e-6, "Cooling should not reduce the gas bill"


# ---------------------------------------------------------------------------
# Electric (non-gas) branch unchanged
# ---------------------------------------------------------------------------

def test_plan_terms_electric_branch_unchanged():
    """Electric (non-gas) branch must be bit-identical to before the fix."""
    q_ctrl = np.full((N, mc.NC), 500.0)
    q_pass = np.full((N, mc.NZ - mc.NC), 200.0)
    res = _make_res(q_ctrl, q_pass, q_src=None)
    # Add some electric power
    res["P"] = np.full(N, 1000.0)

    ctx = {
        "pref": np.full((N, mc.NC), 21.0),
        "lower": np.full((N, mc.NC), 20.0),
        "upper": np.full((N, mc.NC), 24.0),
        "warm": np.full((N, mc.NC), 24.0),
        "price_eff": np.full(N, 0.30),
        # No heat_carrier="gas", no price_gas
    }

    terms = mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS))

    # Electric branch: kwh = sum(P) * DT / 3.6e6, energy = sum(price_eff * P) * DT / 3.6e6
    expected_kwh = float(np.sum(res["P"]) * DT / 3.6e6)
    expected_energy = float(np.sum(ctx["price_eff"] * res["P"]) * DT / 3.6e6)
    assert abs(terms["kwh"] - expected_kwh) < 1e-9
    assert abs(terms["energie"] - expected_energy) < 1e-9


# ---------------------------------------------------------------------------
# run_boptest thermal ctx uses plant['q_loss']
# ---------------------------------------------------------------------------

def _synthetic_forecast_context(n_weather=400, n_schedule=400):
    """Synthetic full forecast context for FMU-free policy validation tests."""
    weather = [{"t_out": 5.0 + 0.01 * i, "solar": 100.0 * max(0, i % 96 - 36) / 60.0,
                "internal": [200.0], "Qv": 60.0, "t_set_cool": 24.0,
                "t_set_cool_raw": 24.0} for i in range(n_weather)]
    schedule = np.full((n_schedule, mc.NC), 21.0)

    class _FakePriceEnv:
        def price_average(self, t, dt_s):
            return 0.20 + 0.01 * (int(t // 3600) % 24)

    return {
        "weather": weather,
        "schedule": schedule,
        "env": _FakePriceEnv(),
        "start_ident": 0.0,
        "n_h": 8,
        "tail_n": 4,
        "control_substeps": 1,
        "supply_limits": (20.0, 50.0),
        "sp_model": schedule,
        "apply_all": False,
        "actuator_spec": None,
        "off_supply": None,
        "explicit_actuator": False,
        "thermal_plan": False,
        "plant": PLANT,
    }


def test_make_mpc_forecast_uses_plant_q_loss():
    """make_mpc_forecast thermal ctx uses plant['q_loss'], not forced 0.0."""
    fc = _synthetic_forecast_context()
    plant = dict(PLANT, q_loss=350.0, heat_eta=0.9)
    forecast_fn = rb.make_mpc_forecast(
        fc["env"], fc["weather"], fc["schedule"], 0.0,
        fc["supply_limits"], fc["sp_model"], fc["n_h"], fc["tail_n"],
        fc["control_substeps"], thermal_plan=True, plant=plant,
        fan_only=False)
    forecast = forecast_fn(0, {"plant": plant}, None)
    assert forecast["q_loss_w"] == pytest.approx(350.0), (
        forecast["q_loss_w"], 350.0)
    assert forecast["gas_eta"] == pytest.approx(0.9)


def test_make_mpc_forecast_legacy_plant_without_q_loss_keeps_zero():
    """Legacy plants without q_loss key keep q_loss_w=0."""
    fc = _synthetic_forecast_context()
    # Plant without q_loss key
    plant = {k: v for k, v in PLANT.items() if k != "q_loss"}
    forecast_fn = rb.make_mpc_forecast(
        fc["env"], fc["weather"], fc["schedule"], 0.0,
        fc["supply_limits"], fc["sp_model"], fc["n_h"], fc["tail_n"],
        fc["control_substeps"], thermal_plan=True, plant=plant,
        fan_only=False)
    forecast = forecast_fn(0, {"plant": plant}, None)
    assert forecast["q_loss_w"] == 0.0


def test_make_mpc_forecast_state_plant_takes_precedence():
    """state['plant'] takes precedence over the default plant for q_loss."""
    fc = _synthetic_forecast_context()
    default_plant = dict(PLANT, q_loss=100.0)
    state_plant = dict(PLANT, q_loss=400.0)
    forecast_fn = rb.make_mpc_forecast(
        fc["env"], fc["weather"], fc["schedule"], 0.0,
        fc["supply_limits"], fc["sp_model"], fc["n_h"], fc["tail_n"],
        fc["control_substeps"], thermal_plan=True, plant=default_plant,
        fan_only=False)
    forecast = forecast_fn(0, {"plant": state_plant}, None)
    assert forecast["q_loss_w"] == pytest.approx(400.0)


def test_policy_validation_callback_uses_plant_q_loss():
    """make_policy_validation_callback forecast also uses plant['q_loss']."""
    fc = _synthetic_forecast_context()
    plant = dict(PLANT, q_loss=350.0, heat_eta=0.9)
    fc.update(thermal_plan=True, fan_only=False, plant=plant)
    captured = {}

    def fake_rollout(p, plant_arg, data, starts, forecast_fn, action_fn, **kwargs):
        captured.update(forecast_fn(0, {"plant": plant}, None))
        return {"valid": True, "errors": {}, "records": [], "validity_reasons": []}

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(rb.mc, "candidate_policy_rollout", fake_rollout)
        pv = rb.make_policy_validation_callback(fc)
        pv(P, PLANT, {"val": {}, "starts": [0], "val_start": 0})
    finally:
        monkeypatch.undo()
    assert captured["q_loss_w"] == pytest.approx(350.0), (
        captured.get("q_loss_w"), 350.0)
