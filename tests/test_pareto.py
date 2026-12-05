"""Tests for the profile trade-off (pareto.py): re-optimise the horizon once per optimiser profile
and collect the measures per profile, with the active profile reusing the active plan's terms.

Run:  python3 tests/test_hacs_pareto.py   (needs numpy)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORE = os.path.join(ROOT, "custom_components", "mpc_heating", "core")


from moprecont.core import mpc_core as mc  # noqa: E402

from moprecont import pareto as par  # noqa: E402

from moprecont import plan as plan  # noqa: E402

HOUSE = {
    "rooms": [{"id": "living", "name": "Woonkamer", "floor": 0, "controlled": True,
               "climate": "climate.living", "envelope": 14.8, "solar": 0.3, "internal": 0.3,
               "emitter": 80.0, "neighbours": []}],
    "zones": [{"id": "living", "name": "Woonkamer", "climate": "climate.living", "floor": 0,
               "envelope": 14.8, "solar": 0.3, "internal": 0.3, "emitter": 80.0}],
    "uncontrolled": [], "attic_sensors": [], "notes": [],
}


def _plan_pieces():
    out = plan.run_shadow_plan(HOUSE, 2.9, 1.0, zone_temps=[20.5], zone_setpoints=[21.0],
                               t_out=5.0, t_att=10.0, price=0.25, horizon_h=12)
    est, p, plant = out["est"], out["p"], out["plant"]
    n = out["n"]
    inp = plan.make_inputs(n, 5.0, 10.0)
    inp["price"] = np.full(n, 0.25)
    sp_base = np.tile(np.array([21.0]), (n, 1))
    sup_base = np.full(n, 32.0)
    ctx = plan.build_ctx(n, [21.0], price=0.25)
    return (est.Ad, est.Bd), p, plant, est.T, est.d, inp, sp_base, sup_base, ctx, out["plan"].get("terms") or {}


def test_pareto_rows_per_profile():
    sysd, p, plant, x0, d0, inp, sp_base, sup_base, ctx, terms = _plan_pieces()
    r = par.compute_pareto_rows(sysd, p, plant, x0, d0, inp, sp_base, sup_base, ctx,
                                active_profile="Balans", active_terms=terms, now=1767200000.0)
    assert r["t"] == 1767200000 and r["seconds"] >= 0
    names = [row["profile"] for row in r["rows"]]
    assert names == list(mc.PROFILES), names
    active = [row for row in r["rows"] if row["active"]]
    assert len(active) == 1 and active[0]["profile"] == "Balans"
    for row in r["rows"]:
        assert row["kwh"] is not None and row["energie"] is not None, row


def test_pareto_eigen_profile_included_when_active():
    sysd, p, plant, x0, d0, inp, sp_base, sup_base, ctx, terms = _plan_pieces()
    r = par.compute_pareto_rows(sysd, p, plant, x0, d0, inp, sp_base, sup_base, ctx,
                                active_profile="Eigen", active_terms=terms)
    assert "Eigen" in [row["profile"] for row in r["rows"]]


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn()
        print(f"  ok {name}")
