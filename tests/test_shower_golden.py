"""Golden test for the shower detector and the shower gain, on a SYNTHETIC week built from the
characteristics measured on a real installation (no recorder data in the repo):

- tank sensor resolves 1 K; standing loss shows up as single 1 K steps every few hours;
- a shower takes the sensor from ~52 °C to ~27 °C within two quarters (stratified tank, sensor low),
  after which the heat pump reheats it to ~50 °C within ~30 min;
- bathroom absolute humidity rises 3-5 g/m³ per quarter during a shower and decays over ~1 h;
- a kitchen tap: a 3-4 K drop without any humidity rise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import fitdata

Q = 96


def _week(days=7, seed=3):
    rng = np.random.default_rng(seed)
    n = days * Q
    tank = np.full(n, 52.0)
    ah = np.full(n, 10.3) + rng.normal(0, 0.05, n)
    reheat = np.zeros(n)
    showers, taps = [], []
    for d in range(days):
        for hh in ((7.0, 20.0) if d % 2 == 0 else (7.25, 19.75, 21.25)):    # 2-3 showers a day
            showers.append(d * Q + int(hh * 4))
        taps.append(d * Q + 12 * 4)                                          # a kitchen tap at noon
    level = 52.0
    for k in range(n):
        if k in showers:
            level = 33.0
        elif k - 1 in showers:
            level = 27.0
        elif k - 2 in showers or k - 3 in showers:
            level = min(52.0, level + 12.0)
            reheat[k] = 1
        elif k in taps:
            level -= 4.0
        elif k - 1 in taps:
            level = 52.0
            reheat[k] = 1
        elif k % 16 == 0:
            level -= 1.0                                                     # standing loss, 1 K steps
        elif k % 16 == 8:
            level = 52.0
            reheat[k] = 1
        tank[k] = round(level)
        for s in showers:
            if 0 <= k - s < 6:
                ah[k] += (4.0, 8.0, 7.0, 5.0, 3.0, 1.5)[k - s]
    return tank, ah, reheat, showers, taps


def test_detects_every_shower_and_nothing_else():
    tank, ah, reheat, showers, taps = _week()
    sh = fitdata.shower_power(tank, rh=ah, reheat=reheat)
    found = {k for k in np.flatnonzero(sh > 0)}
    starts = {k for k in found if k - 1 not in found}
    assert starts == set(showers), (sorted(starts - set(showers)), sorted(set(showers) - starts))
    assert not any(t in found for t in taps)                 # the kitchen tap has no humidity rise
    # energy per shower in a plausible range for this tank (the sensor sits low: an over-estimate
    # that the learned share kS absorbs)
    per = [sh[s] + sh[s + 1] for s in showers]
    assert all(3000 < p * 900 / 3.6e6 * 1000 < 8000 for p in per)            # Wh per shower


def test_without_humidity_no_false_showers_from_quantisation():
    tank, ah, reheat, showers, taps = _week()
    sh = fitdata.shower_power(tank, reheat=reheat)
    found = set(np.flatnonzero(sh > 0))
    starts = {k for k in found if k - 1 not in found}
    assert set(showers) <= starts                            # every shower still found
    assert starts - set(showers) <= set(taps)                # only the (big) taps extra, no 1 K steps


def test_shower_input_explains_the_bathroom():
    """The fit residual of a bathroom that receives shower heat is smaller with the shower input."""
    import importlib.util as u
    import os
    sp = u.spec_from_file_location("mc_gold", os.path.join(os.path.dirname(__file__), "..", "src", "moprecont",
                                                            "core", "mpc_core.py"))
    mc = u.module_from_spec(sp)
    sp.loader.exec_module(mc)
    mc.configure({"zones": [{"id": "living", "floor": 0, "envelope": 12.0, "emitter": 60.0, "neighbours": ["bath"]},
                            {"id": "bath", "floor": 0, "envelope": 5.0, "controlled": False, "shower": True}],
                  "attic": False})
    P = mc.default_params()
    SYS = mc.build_system(P)
    tank, ah, reheat, showers, taps = _week(days=3)
    n = len(tank)
    sh = fitdata.shower_power(tank, rh=ah, reheat=reheat)
    d = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 5.0), "S": np.zeros(n), "I": np.full(n, 300.0),
         "Qv": np.full(n, 60.0), "Qrad": np.column_stack([np.full(n, 900.0), np.zeros(n)]), "Sh": sh}
    d["Tz"] = np.full((n, mc.NZ), 20.0)
    d["Tz"][1:] = mc.segment_sim(SYS, P, d, np.array([0]), n - 1)[0]       # truth includes the shower heat
    th = mc.pack(P)
    starts = np.arange(0, n - 96, 24)
    r_with = mc.residuals(th, d, starts, 24, th, mc.prior_sigma(), 0.0)
    r_without = mc.residuals(th, {k: v for k, v in d.items() if k != "Sh"}, starts, 24, th, mc.prior_sigma(), 0.0)
    assert np.abs(r_with).sum() < 0.4 * np.abs(r_without).sum()     # ~4.5x smaller
