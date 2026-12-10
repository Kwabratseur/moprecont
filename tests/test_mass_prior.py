"""Typology / construction-era thermal-mass prior (item D).

mass_prior_cm() builds the per-floor Cm prior from floor areas, construction era (NL bouwbesluit
heuristic) and typology. Without areas it falls back to the classic flat slab prior, so existing
houses without room areas are bit-identical. The measured cooldown tau corrects the prior in the fit
via cm_target (tested in test_tau.py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "mpc_core_mass_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def test_era_table_older_is_heavier():
    vals = [v for _, v in mc.MASS_PER_M2]
    assert all(a <= b for a, b in zip(vals, vals[1:])), vals     # newest->oldest, mass rising
    assert mc.MASS_PER_M2[0][0] >= 2021 and mc.MASS_PER_M2[-1][0] == 0


def test_mass_prior_cm_era_and_typology():
    b = {"construction_year": 1970, "typology": "vrijstaand"}
    areas = [60.0, 40.0]          # two zones, one floor
    cm = mc.mass_prior_cm(b, areas, [0, 0], 1)
    assert len(cm) == 1
    assert abs(cm[0] - 100.0 * 550.0 * 1.2 * 1e3) < 1e-6, cm      # area x era(550) x typology(1.2)
    # apartment is lighter than detached for the same era and area
    cm_ap = mc.mass_prior_cm({"construction_year": 1970, "typology": "appartement"}, areas, [0, 0], 1)
    assert cm_ap[0] < cm[0]
    # newer era is lighter
    cm_new = mc.mass_prior_cm({"construction_year": 2024}, areas, [0, 0], 1)
    assert cm_new[0] < cm_ap[0] or cm_new[0] == 100.0 * 300.0 * 1e3
    assert abs(cm_new[0] - 100.0 * 300.0 * 1e3) < 1e-6


def test_mass_prior_cm_floor_split_by_area():
    b = {"construction_year": 1995}
    areas = [30.0, 30.0, 40.0]
    cm = mc.mass_prior_cm(b, areas, [0, 0, 1], 2)
    total = 100.0 * 450.0 * 1e3
    assert abs(cm.sum() - total) < 1e-6
    assert abs(cm[0] - total * 0.6) < 1e-6 and abs(cm[1] - total * 0.4) < 1e-6


def test_mass_prior_cm_fallback_without_areas():
    cm = mc.mass_prior_cm({}, [0.0, 0.0], [0, 1], 2)
    assert np.allclose(cm, [2.5e7, 2.5e7])          # classic slab prior, equal split
    cm1 = mc.mass_prior_cm({"construction_year": 1950}, [], [], 1)
    assert np.allclose(cm1, [5.0e7])
    # unknown year -> default era factor
    cm = mc.mass_prior_cm({}, [50.0], [0], 1)
    assert abs(cm[0] - 50.0 * mc.MASS_PER_M2_DEFAULT * 1e3) < 1e-6


def test_configure_uses_fabric_prior():
    mc.configure({"zones": [
        {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "oppervlak_m2": 50.0},
        {"id": "z2", "floor": 1, "envelope": 10.0, "emitter": 40.0, "oppervlak_m2": 30.0},
    ], "attic": True, "construction_year": 1985, "typology": "tussenwoning"})
    spec = {row[0]: row[2] for row in mc.PARAM_SPEC}
    cm_prior = spec["Cm"]
    total = 80.0 * 500.0 * 1.0 * 1e3          # 1985 -> 500 kJ/m2K, tussenwoning x1.0
    assert abs(float(np.sum(cm_prior)) - total) < 1e-6
    assert abs(cm_prior[0] - total * 50.0 / 80.0) < 1e-6
    # and default_params carries it
    p = mc.default_params()
    assert np.allclose(p["Cm"], cm_prior)


def test_configure_without_areas_keeps_legacy_prior():
    mc.configure({"zones": [
        {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0},
        {"id": "z2", "floor": 1, "envelope": 10.0, "emitter": 40.0},
    ], "attic": True})
    spec = {row[0]: row[2] for row in mc.PARAM_SPEC}
    assert np.allclose(spec["Cm"], [2.5e7, 2.5e7])     # unchanged for houses without areas
