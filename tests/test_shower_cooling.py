"""Shower room gain and the cooling-entity health check."""
import numpy as np

from moprecont import fitdata, health


def test_shower_power_from_tank_drop():
    tank = [55.0, 55.0, 52.5, 51.0, 51.0, 50.97]          # a shower in quarters 2-3, then standing loss
    sh = fitdata.shower_power(tank, tank_l=200)
    assert sh[0] == 0 and sh[5] == 0                        # 0.03 K/quarter is standing loss
    assert abs(sh[2] - 2.5 * 200 * 4186 / 900) < 1          # ≈ 2.3 kW drawn
    assert sh[3] > 0
    assert (fitdata.shower_power(tank, reheat=[0, 0, 1, 1, 0, 0]) [2:4] == 0).all()   # reheating: not a draw
    rh = [60, 60, 60, 60, 60, 60]                           # no humidity rise: a kitchen tap, not a shower
    assert (fitdata.shower_power(tank, rh=rh) == 0).all()
    rh = [60, 60, 70, 75, 74, 73]
    assert fitdata.shower_power(tank, rh=rh)[2] > 0


def _mc():
    import importlib.util as u, os
    sp = u.spec_from_file_location("mc_sh", os.path.join(os.path.dirname(__file__), "..", "src", "moprecont",
                                                          "core", "mpc_core.py"))
    m = u.module_from_spec(sp)
    sp.loader.exec_module(m)
    m.configure({"zones": [{"id": "living", "floor": 0, "envelope": 12.0, "emitter": 60.0, "neighbours": ["bath"]},
                           {"id": "bath", "floor": 0, "envelope": 5.0, "controlled": False, "shower": True}],
                 "attic": False})
    return m


def test_shower_gain_goes_to_the_shower_room_and_wider_prior():
    mc = _mc()
    p = mc.default_params()
    assert mc.SHOWER == 1 and "kS" in p
    g = mc.shower_gain(p, 2000.0)
    assert g[0] == 0 and abs(g[1] - 0.15 * 2000) < 1e-6
    names = [n for n, k, *_ in mc.PARAM_SPEC for _ in range(k)]
    sig = mc.prior_sigma()
    b_idx = [i for i, n in enumerate(names) if n == "b"]
    assert sig[b_idx[1]] == mc.SHOWER_B_SIGMA and sig[b_idx[0]] == 200.0
    known, _ = mc.zone_heat_inputs(p, 0.0, 0.0, 60.0, np.array([20.0, 20.0]), Sh=1000.0)
    known0, _ = mc.zone_heat_inputs(p, 0.0, 0.0, 60.0, np.array([20.0, 20.0]))
    assert abs((known - known0)[1] - 150.0) < 1e-6 and (known - known0)[0] == 0


def test_cooling_check_winter_warn_summer_fail():
    cfg = {"extras": {"cooling": {"enabled": True, "climate": "climate.hp"}}}
    gs = lambda e: "unavailable"
    act = {}
    out = []
    health.cooling_check(out, cfg, gs, act, now=0)
    assert not [c for c in out if c["status"] != "ok" and c["id"] == "cooling_entities"]   # just went away
    out = []
    health.cooling_check(out, cfg, gs, act, now=7 * 3600)
    assert out[-1]["status"] == "warn"
    act["cool_summer"] = True
    out = []
    health.cooling_check(out, cfg, gs, act, now=7 * 3600)
    assert out[-1]["status"] == "fail"
    out = []
    health.cooling_check(out, cfg, lambda e: "cool", act, now=8 * 3600)
    assert out[-1]["status"] == "ok" and "climate.hp" not in act["unavail_since"]
    out = []
    health.cooling_check(out, {}, gs, {}, now=0)
    assert out == []                                        # no cooling configured: no check
