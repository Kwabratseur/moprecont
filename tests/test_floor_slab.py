"""Floor-heating emitter split (issue #24): a fitted share `fs` of emitter heat goes into the
floor slab mass node instead of the room air, modelling the slab delay of floor heating.

Tests: with floor_heating=True the fit recovers a known slab share from synthetic data, and a
unit step of emitter heat warms the air later and less than with fs=0 (radiator behaviour).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
# a private copy: other tests configure the shared mpc_core module for their own house
_spec = _ilu.spec_from_file_location(
    "mpc_core_slab_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

HOUSE = {"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6,
     "neighbours": ["z2"], "emitter_types": ["floor", "radiator"]},   # mixed emitters in one room
    {"id": "z2", "floor": 1, "envelope": 10.0, "emitter": 45.0, "internal": 0.4, "solar": 0.4,
     "emitter_types": ["radiator"]},
], "attic": True, "floor_envelope": 2.9, "calibration": 1.47}

mc.configure(HOUSE)
assert mc.PARAM_SPEC[-1][0] == "fs" and mc.PARAM_SPEC[-1][1] == mc.NZ
assert mc.EMITTER_TYPES[0] == ["floor", "radiator"] and mc.EMITTER_TYPES[1] == ["radiator"]
# per-room prior: floor room gets the slab prior, radiator room 0
assert float(mc.default_params()["fs"][0]) == 0.85 and float(mc.default_params()["fs"][1]) == 0.0
P_TRUE = mc.default_params()
P_TRUE["fs"] = np.array([0.8, 0.0])     # z1 floor-heated, z2 radiator
P_TRUE["k_env"] = P_TRUE["k_env"] * 1.3
SYS_TRUE = mc.build_system(P_TRUE)


def _dataset(days=6, seed=11, noise=0.03):
    rng = np.random.default_rng(seed)
    n = days * 96
    t = np.arange(n)
    T_o = 6.0 + 4.0 * np.sin(2 * np.pi * t / 96) + rng.normal(0, 0.4, n)
    d = {"T_o": T_o, "T_att": T_o.copy(), "S": np.clip(500.0 * np.sin(2 * np.pi * (t - 36) / 96), 0, None),
         "I": 250.0 + 150.0 * np.sin(2 * np.pi * t / 192 + 1.0), "Qv": 60.0 + 25.0 * np.sin(2 * np.pi * t / 48),
         "Qrad": np.zeros((n, mc.NC))}
    for z in range(mc.NC):
        d["Qrad"][:, z] = 500 + 350 * np.sign(np.sin(2 * np.pi * t / (36 + 12 * z))) + 120 * np.sin(2 * np.pi * t / 60 + z)
    # generate segment-by-segment, each from the same start_state the fit will use on the data
    # generated so far (self-consistent: the mass-node initialisation must not dominate)
    d["Tz"] = np.full((n, mc.NZ), 20.0)
    starts = mc.make_segments(n - 1, 96, 48, np.ones(n, bool))
    for s in starts:
        seg = mc.segment_sim(SYS_TRUE, P_TRUE, d, np.array([s]), 96)[0]
        d["Tz"][s + 1:s + 97] = seg
    d["Tz"] = d["Tz"] + rng.normal(0, noise, d["Tz"].shape)
    return d


def test_fit_recovers_slab_share():
    d = _dataset()
    p_fit, sc = mc.fit_building(d, iters=25)
    assert sc["rmse_all"] < 0.30, sc
    # the per-room slab share is identifiable: floor room near the truth, radiator room near 0
    assert abs(float(p_fit["fs"][0]) - 0.8) < 0.15, p_fit["fs"]
    assert float(p_fit["fs"][1]) < 0.2, p_fit["fs"]
    assert sc["unc"]["fs"] < 0.8, sc["unc"]


def test_slab_share_delays_and_damps_air_response():
    # same constant emitter heat: with fs=0.8 the air warms slower and peaks lower than fs=0
    n = 96
    inp = {"T_o": np.full(n, 10.0), "T_att": np.full(n, 10.0), "S": np.zeros(n),
           "I": np.zeros(n), "Qv": np.full(n, 60.0)}
    sp = np.full((n, mc.NC), 30.0)          # thermostat calls for heat constantly
    sup = np.full(n, 45.0)
    x0 = np.full(mc.NX, 20.0)
    out = {}
    for fs in (0.0, 0.8):
        p = mc.default_params()
        p["fs"] = np.array([fs, 0.0])
        res = mc.simulate(mc.build_system(p), p, mc.DEFAULT_PLANT, x0, np.zeros(mc.NZ), inp, sp, sup)
        out[fs] = res["T"][1:, 0]
    # radiator (fs=0) heats the air faster at first, the slab path lags behind throughout 24 h
    assert out[0.0][4] > out[0.8][4] + 0.05
    assert out[0.0][-1] > out[0.8][-1]


