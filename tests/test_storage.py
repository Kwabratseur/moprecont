import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from moprecont import storage
from moprecont.core import mpc_core as mc


def _setup(n=48):
    p = mc.default_params() if hasattr(mc, "default_params") else None
    return p


def test_plant_params_and_collector():
    assert storage.plant_params({}) == {}
    pp = storage.plant_params({"storage": {"volume_l": 200}}, t_now=None, t_supply=35.0)
    assert abs(pp["storage_c"] - 200 * 4186) < 1 and pp["storage_T0"] == 35.0 and pp["storage_ua"] == 2.0
    q = storage.collector_heat({"storage": {"volume_l": 200, "collector_m2": 4}}, [0, 2000, 4000], pv_peak_w=4000)
    assert q[0] == 0 and abs(q[2] - 4 * 0.5 * 1000) < 1e-6
    assert "200 l system water" in storage.describe({"storage": {"volume_l": 200}})


def test_retention_heavy_vs_light():
    assert mc.term_retention(100) > 0.85 and mc.term_retention(5) < 0.1


def test_storage_shifts_production():
    """With stored water, raising the supply now costs energy now and the emitters keep heating after
    the source stops; without storage the water follows the curve at once."""
    from moprecont import plan
    from moprecont.house import build_house
    cfg = {"rooms": [{"name": "Living", "floor": 0, "controlled": True, "climate": "climate.l"}]}
    p, plant = plan.build_model(build_house(cfg), 3.0, 1.0)
    sysd = mc.build_system(p)
    N = 32
    inp = plan.make_inputs(N, 5.0, 10.0)
    x0 = np.full(mc.NX, 20.0)
    sp = np.full((N, mc.NC), 20.0)
    sup = np.r_[np.full(8, 45.0), np.full(N - 8, 25.0)]
    r0 = mc.simulate(sysd, p, plant, x0, np.zeros(mc.NZ), inp, sp, sup)
    st = dict(plant, storage_c=300 * 4186.0, storage_ua=3.0, storage_T0=30.0)
    r1 = mc.simulate(sysd, p, st, x0, np.zeros(mc.NZ), inp, sp, sup)
    assert "Tw_end" in r1 and "Tw_end" not in r0
    # charging: more source heat in the first two hours than the emitters take
    assert r1["Qsrc"][:8].sum() > r1["Q"][:8].sum()
    # after the drop the water cools gradually instead of jumping to the curve
    assert r1["Tw"][9] > mc.water_temp(plant, sup, inp["T_o"][:N])[9]
