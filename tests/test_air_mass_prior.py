"""Mass-prior gating on emitter types: direct-air houses (hvac_split / hvac_water, no floor
emitter anywhere) start from a light, wide Cm prior; every other house keeps the heavy-slab
prior bit-identical. Plus a parameter-recovery test on an air-heated house.

Run: python3 -m pytest tests/test_air_mass_prior.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
# private copy: configure() mutates module globals and other tests configure their own house
_spec = _ilu.spec_from_file_location(
    "mpc_core_airprior_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def _house(emitter_types, n=2):
    return {"zones": [{"id": f"z{i}", "floor": 0, "envelope": 12.0, "emitter": 50.0,
                       "internal": 1.0 / n, "solar": 1.0 / n, "emitter_types": emitter_types}
                      for i in range(n)],
            "attic": True, "floor_envelope": 4.0, "calibration": 1.0}


def _cm_spec():
    return next(e for e in mc.PARAM_SPEC if e[0] == "Cm")


def test_floor_house_keeps_heavy_mass_prior_unchanged():
    info = mc.configure(_house(["floor"]))
    assert info["light_mass"] is False
    _, n, prior, _, sig = _cm_spec()
    assert n == 1 and abs(prior - 2.5e7 * 2 / 1) < 1e-6 and sig == 0.8


def test_radiator_only_house_keeps_heavy_mass_prior():
    info = mc.configure(_house(["radiator"]))
    assert info["light_mass"] is False
    _, _, prior, _, sig = _cm_spec()
    assert abs(prior - 2.5e7 * 2) < 1e-6 and sig == 0.8


def test_mixed_floor_plus_split_keeps_heavy_prior():
    info = mc.configure(_house(["floor", "hvac_split"]))
    assert info["light_mass"] is False          # any floor emitter anywhere -> unchanged behaviour
    _, _, prior, _, _ = _cm_spec()
    assert abs(prior - 2.5e7 * 2) < 1e-6


def test_direct_air_house_gets_light_wide_mass_prior():
    for ets in (["hvac_split"], ["hvac_water"], ["hvac_split", "radiator"]):
        info = mc.configure(_house(ets))
        assert info["light_mass"] is True, ets
        _, n, prior, _, sig = _cm_spec()
        assert abs(prior - 2.5e6 * 2 / n) < 1e-6 and sig == 1.2, (ets, prior, sig)


# --- recovery on an air-heated house: truth has a light mass, the fit must find it ----------
mc.configure(_house(["hvac_water"]))
P_TRUE = mc.default_params()
P_TRUE["Cm"] = P_TRUE["Cm"] * 1.3            # true mass close to the light prior (still within bounds)
P_TRUE["Hm"] = P_TRUE["Hm"] * 0.8
P_TRUE["k_env"] = P_TRUE["k_env"] * 1.3
SYS_TRUE = mc.build_system(P_TRUE)


def _dataset(days=6, seed=11, noise=0.03):
    rng = np.random.default_rng(seed)
    n = days * 96
    t = np.arange(n)
    T_o = 6.0 + 4.0 * np.sin(2 * np.pi * t / 96) + rng.normal(0, 0.4, n)
    S = np.clip(500.0 * np.sin(2 * np.pi * (t - 36) / 96), 0, None)
    I = 250.0 + 150.0 * np.sin(2 * np.pi * t / 192 + 1.0) + rng.normal(0, 20, n)
    Qv = np.full(n, 60.0)
    Qrad = np.zeros((n, mc.NC))
    for z in range(mc.NC):
        Qrad[:, z] = 500 + 350 * np.sign(np.sin(2 * np.pi * t / (36 + 12 * z))) + 120 * np.sin(2 * np.pi * t / 60 + z)
    d = {"T_o": T_o, "T_att": T_o.copy(), "S": S, "I": I, "Qv": Qv, "Qrad": Qrad}
    d["Tz"] = np.full((n, mc.NZ), 20.0)
    sim = mc.segment_sim(SYS_TRUE, P_TRUE, d, np.array([0]), n - 1)[0]
    d["Tz"][1:] = sim + rng.normal(0, noise, sim.shape)
    return d


def test_fit_recovers_light_mass_on_air_house():
    d = _dataset()
    p_fit, sc = mc.fit_building(d, iters=25)
    assert sc["rmse_all"] < 0.25, sc
    rel = np.abs(p_fit["Cm"] - P_TRUE["Cm"]) / P_TRUE["Cm"]
    assert np.all(rel < 0.5), (p_fit["Cm"], P_TRUE["Cm"])
    # and the fit reports that it actually learned the mass (not prior-dominated like before)
    assert sc["unc"]["Cm"] < 0.9, sc["unc"]
