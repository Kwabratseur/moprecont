"""1.9.1: the plan keeps clear of the safety net and learning may not make the plan colder or restless;
the outlook reuses the profile comparison and the battery trade-off for a few hours.

Run:  python3 tests/test_comfort_margin.py
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from moprecont import criteria as crit  # noqa: E402
from moprecont import learn  # noqa: E402
from moprecont import pareto as par  # noqa: E402
from moprecont.core import mpc_core as mc  # noqa: E402


def test_track_weight_follows_profiles_and_comfort_slider():
    assert abs(crit.track_weight(0.6, 6.0) - mc.PROFILES["Balans"]["w_track"]) < 1e-9
    assert abs(crit.track_weight(1.0, 6.0) - mc.PROFILES["Zuinig"]["w_track"]) < 1e-9
    assert crit.track_weight(1.0, 8.5) > crit.track_weight(1.0, 6.0)        # comfort slider counts now
    assert crit.track_weight(1.0, 0.0) == 0.002


def test_own_weights_use_track_weight():
    ents = {"profile": "p", "w_comfort": "c", "band": "b"}
    vals = {"c": 8.5, "b": 1.0}
    cr = crit.criteria(mc, lambda e: "Eigen" if e == "p" else None, lambda e: vals.get(e), ents)
    assert cr["w"]["w_track"] == crit.track_weight(1.0, 8.5)


def test_safe_band_keeps_room_for_prediction_error():
    assert crit.safe_band(1.0, [None, 0.1, 0.4, 0.9]) == [0.75, 0.75, 0.6, 0.1]
    assert crit.safe_band(0.5, [0.3]) == [0.5]                               # narrow band untouched


def test_build_ctx_band_per_zone():
    n = 8
    grid = np.arange(n) * 900.0 + datetime(2026, 12, 13, 12).timestamp()
    cr = {"w": dict(mc.DEFAULT_WEIGHTS, **mc.PROFILES["Zuinig"]), "cls": "II", "night": False,
          "night_start": "23:00:00", "night_end": "06:30:00", "night_min": 17.0, "co2_target": 1000, "co2_max": 1400}
    inp = {"S": np.zeros(n)}
    sp = np.tile([21.0, 21.0], (n, 1))
    ctx = crit.build_ctx(mc, grid, sp, inp, np.full(n, 0.25), cr, np.full(n, 5.0), band_zone=[0.75, 1.0])
    gap = ctx["pref"][0] - ctx["lower"][0]
    assert abs(gap[0] - 0.75) < 1e-9 and gap[1] <= 1.0 + 1e-9, gap


def test_pareto_rows_reused_with_fresh_active_row():
    prev = {"t": 1000, "rows": [{"profile": "Comfort", "active": False, "kwh": 20.0},
                                {"profile": "Eigen", "active": True, "kwh": 18.0}]}
    r = par.reuse_rows(prev, "Eigen", {"kwh": 17.5}, now=1000 + 3600)
    assert r["reused"] and r["rows"][1]["kwh"] == 17.5 and r["rows"][0]["kwh"] == 20.0
    assert par.reuse_rows(prev, "Comfort", {}, now=2000) is None              # profile changed
    assert par.reuse_rows(prev, "Eigen", {}, now=2000, horizon_h=72.0) is None    # the plan got longer
    assert par.reuse_rows({**prev, "horizon_h": 72.0}, "Eigen", {}, now=2000, horizon_h=72.0)["horizon_h"] == 72.0
    assert par.reuse_rows(prev, "Eigen", {}, now=1000 + 5 * 3600) is None     # too old
    assert par.reuse_rows({"error": "x"}, "Eigen", {}, now=1000) is None


class _MC:
    """Just enough core for learn.apply: every excitation makes the plan start often."""
    NC = 1
    THERMOSTAT_OFFSET = 0.15

    def __init__(self, terms):
        self.terms = terms

    def evaluate_plan(self, sysd, p, plant, x0, d0, inp, sp, sup, ctx):
        n = len(sup)
        return {"T": np.full((n + 1, 1), 20.0), "P": np.full(n, 500.0)}, dict(self.terms)


def _apply(terms_new):
    n = 16
    grid = np.arange(n) * 900.0 + datetime(2026, 12, 13, 13).timestamp()
    opt = {"sp": np.full((n, 1), 21.0), "sup": np.full(n, 35.0),
           "res": {"T": np.full((n + 1, 1), 20.5), "P": np.full(n, 500.0)},
           "terms": {"kh_onder": 0.0, "kh_warm": 0.0, "kh_voorkeur": 2.0, "starts": 1}, "optimised": True}
    ctx = {"pref": np.full((n, 1), 20.85), "lower": np.full((n, 1), 19.85), "upper": np.full((n, 1), 25.0),
           "sp_cap": np.full((n, 1), 21.5)}
    track = {}
    return learn.apply(_MC(terms_new), opt, ctx, grid, {}, np.zeros(1, bool), np.full(n, 0.25),
                       sysd=None, p=None, plant={}, x0=None, d0=None, track=track,
                       auto_cfg={"on": True, "scale": 0.4, "budget": 1.1}, active=True,
                       master_gate=None, has_master=False, supply_control=True, sup_limits=(25.0, 50.0),
                       now=grid[0])


def test_learning_may_not_add_starts_or_cold():
    ok = {"kh_onder": 0.0, "kh_warm": 0.0, "kh_voorkeur": 2.5, "starts": 2}
    _new, info, _m = _apply(ok)
    assert info["result"] in ("ok", "half", "nosup"), info
    _new, info, _m = _apply(dict(ok, starts=12))
    assert info["result"] == "drop", info
    _new, info, _m = _apply(dict(ok, kh_voorkeur=30.0))
    assert info["result"] == "drop", info


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)


def test_a_home_with_cooling_has_a_fixed_upper_limit():
    """The limit that rises with the weather is meant for homes without cooling: with it the cooling waited until 28 C."""
    n = 8
    grid, sp, inp = 900.0 * np.arange(n), np.full((n, 2), 20.5), {"S": np.zeros(n)}

    def upper(trm, cls="II", cooled=True):
        cr = crit.criteria(mc, lambda e: {"class": cls}.get(e), lambda e: None, {"comfort_class": "class"})
        return float(crit.build_ctx(mc, grid, sp, inp, np.full(n, 0.25), cr, np.full(n, float(trm)), cooled=cooled)["upper"][0, 0])
    assert upper(21, cooled=False) == pytest.approx(28.73) and [upper(21, c) for c in ("I", "II", "III")] == [25.5, 26.0, 27.0]
    assert upper(5) == upper(5, cooled=False) == pytest.approx(25.1)                                  # nothing changes in winter
