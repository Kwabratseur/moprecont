"""Thermal-mass prior from building fabric: floor area x construction-era factor, split per
floor by area share; without room areas the classic 5e7 J/K equal-split prior is kept unchanged.

Run: python3 -m pytest tests/test_mass_prior_fabric.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "mpc_core_fabric_copy",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def _house(areas, year=None, floors=(0, 1)):
    zones = [{"id": f"z{i}", "floor": floors[i % len(floors)], "envelope": 12.0, "emitter": 50.0,
              "internal": 0.5, "solar": 0.5, "oppervlak_m2": a} for i, a in enumerate(areas)]
    b = {"zones": zones, "attic": True, "floor_envelope": 4.0, "calibration": 1.0}
    if year is not None:
        b["construction_year"] = year
    return b


def _cm_prior():
    return np.array([e[2] for e in mc.PARAM_SPEC if e[0] == "Cm"][0], float)


def test_no_areas_keeps_classic_prior_unchanged():
    mc.configure({"zones": [{"id": "a", "floor": 0, "envelope": 12.0, "emitter": 50.0},
                            {"id": "b", "floor": 1, "envelope": 12.0, "emitter": 50.0}],
                  "attic": True, "floor_envelope": 4.0, "calibration": 1.0})
    cm = _cm_prior()
    assert len(cm) == 2 and np.allclose(cm, 2.5e7)     # 5e7 / NF per floor, as before


def test_area_scales_mass_default_era():
    mc.configure(_house([60.0, 40.0]))                  # 100 m², no year -> 500 kJ/m²K
    cm = _cm_prior()
    assert abs(cm.sum() - 100.0 * 500e3) < 1e-3
    assert abs(cm[0] - 0.6 * cm.sum()) < 1e-3          # split by floor-area share
    assert abs(cm[1] - 0.4 * cm.sum()) < 1e-3


def test_construction_year_scales_mass():
    mc.configure(_house([100.0, 0.0], year=2021))       # BENG era -> 300 kJ/m²K
    assert abs(_cm_prior().sum() - 100.0 * 300e3) < 1e-3
    mc.configure(_house([100.0, 0.0], year=1970))       # pre-1983 masonry -> 550
    assert abs(_cm_prior().sum() - 100.0 * 550e3) < 1e-3


def test_areas_without_year_use_default_factor():
    mc.configure(_house([50.0, 50.0], year=None))
    assert abs(_cm_prior().sum() - 100.0 * mc.MASS_PER_M2_DEFAULT * 1e3) < 1e-3
