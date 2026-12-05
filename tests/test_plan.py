"""Fase 3 tests: the vendored core (moprecont/core/) must work standalone,
and plan.run_shadow_plan must produce a real MPC plan (estimator + optimiser) from a plain
house dict + live readings — no Home Assistant involved.

Run:  python3 tests/test_hacs_plan.py   (needs numpy)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORE = os.path.join(ROOT, "custom_components", "mpc_heating", "core")


import numpy as np

from moprecont.core import mpc_core as mc  # noqa: E402
from moprecont.core import mpc_learn  # noqa: E402,F401
from moprecont.core import mpc_trust  # noqa: E402,F401

from moprecont import plan as plan  # noqa: E402

HOUSE = {
    "rooms": [
        {"id": "living", "name": "Woonkamer", "floor": 0, "controlled": True,
         "climate": "climate.living", "envelope": 14.8, "solar": 0.3, "internal": 0.3,
         "emitter": 80.0, "neighbours": ["kitchen"]},
        {"id": "kitchen", "name": "Keuken", "floor": 0, "controlled": True,
         "climate": "climate.kitchen", "envelope": 11.6, "solar": 0.25, "internal": 0.3,
         "emitter": 60.0, "neighbours": ["living"]},
    ],
    "zones": [
        {"id": "living", "name": "Woonkamer", "climate": "climate.living", "floor": 0,
         "envelope": 14.8, "solar": 0.3, "internal": 0.3, "emitter": 80.0},
        {"id": "kitchen", "name": "Keuken", "climate": "climate.kitchen", "floor": 0,
         "envelope": 11.6, "solar": 0.25, "internal": 0.3, "emitter": 60.0},
    ],
    "uncontrolled": [],
    "attic_sensors": [],
    "notes": [],
}


def test_vendored_core_configures():
    p, plant = plan.build_model(HOUSE, floor_envelope=2.9, calibration=1.0)
    assert mc.NC == 2 and mc.NZ == 2
    assert p is not None and "UA" in plant


def test_make_inputs_and_ctx_shapes():
    n = 8
    inp = plan.make_inputs(n, t_out=5.0, t_att=10.0)
    assert inp["T_o"].shape == (n,) and inp["Iz"].shape == (n, mc.NZ)
    ctx = plan.build_ctx(n, [21.0, 20.0], band=1.0, price=0.25)
    for k in ("pref", "lower", "upper", "warm"):
        assert ctx[k].shape == (n, mc.NC)
    assert ctx["price_eff"].shape == (n,)


def test_shadow_plan_runs_optimiser():
    out = plan.run_shadow_plan(HOUSE, 2.9, 1.0, zone_temps=[20.5, 19.8], zone_setpoints=[21.0, 20.5],
                               t_out=5.0, t_att=10.0, price=0.25, horizon_h=6)
    p = out["plan"]
    assert out["n"] == 6 * mc.STEPS_PER_H
    assert p.get("optimised") is True, "optimiser moet draaien, geen baseline-fallback"
    res = p["res"]
    assert res["T"].shape[0] == out["n"] + 1 and res["T"].shape[1] >= mc.NZ
    assert np.all(np.isfinite(res["T"]))
    assert p["sp"].shape == (out["n"], mc.NC)
    terms = p["terms"]
    assert np.isfinite(terms["kwh"]) and np.isfinite(terms["energie"])


def test_estimator_persists_between_cycles():
    out1 = plan.run_shadow_plan(HOUSE, 2.9, 1.0, [20.5, 19.8], [21.0, 20.5], 5.0, 10.0, est=None)
    est1 = out1["est"]
    assert est1.x is not None
    out2 = plan.run_shadow_plan(HOUSE, 2.9, 1.0, [20.6, 19.9], [21.0, 20.5], 5.0, 10.0,
                                est=est1, p=out1["p"], plant=out1["plant"])
    assert out2["est"] is est1, "estimator wordt hergebruikt tussen cycli"
    assert np.all(np.isfinite(out2["est"].T))


def test_plan_summary_shape():
    out = plan.run_shadow_plan(HOUSE, 2.9, 1.0, [20.5, 19.8], [21.0, 20.5], 5.0, 10.0, horizon_h=4)
    s = plan.plan_summary(out, ["Woonkamer", "Keuken"])
    assert s["optimised"] is True and s["steps"] == out["n"]
    assert set(s["zones"]) == {"Woonkamer", "Keuken"}
    assert s["zones"]["Woonkamer"]["sp_now"] is not None


def test_vendored_extend_inputs_keeps_2d_zone_shape():
    # same regression as tests/test_mpc_core.py: scalar reps in np.tile broke 2-D Iz
    inp = {"T_o": np.full(96, 5.0), "Iz": np.ones((96, mc.NZ))}
    e = mc.extend_inputs(inp, 96 * 7)
    assert e["Iz"].shape == (96 * 7, mc.NZ), e["Iz"].shape
    assert e["T_o"].shape == (96 * 7,)


def test_shadow_plan_runs_on_a_cold_snap_horizon():
    # cold snap: 72 h horizon and a raised terminal value (ctx term_scale) must still optimise
    n = 72 * mc.STEPS_PER_H
    ctx = plan.build_ctx(n, [21.0, 20.5], price=0.25)
    ctx["term_scale"] = 2.0
    out = plan.run_shadow_plan(HOUSE, 2.9, 1.0, [20.5, 19.8], [21.0, 20.5], 5.0, 10.0, price=0.25,
                               horizon_h=72, ctx=ctx)
    assert out["n"] == 72 * mc.STEPS_PER_H and out["plan"].get("optimised") is True
    assert np.all(np.isfinite(out["plan"]["res"]["T"]))

if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn()
        print(f"  ok {name}")
    print("test_hacs_plan: alle tests geslaagd")


