"""Tests voor de fase-3 uitbreiding van mpc_core: per-zone warmtegift (Iz) en DC-gain."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core"))
import importlib.util as _ilu  # noqa: E402
# a private copy: other tests configure the shared mpc_core module for their own house
_spec = _ilu.spec_from_file_location("mpc_core_test_copy", os.path.join(sys.path[0], "mpc_core.py"))
mc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(mc)

mc.configure({"zones": [
    {"id": "z1", "floor": 0, "envelope": 14.0, "emitter": 60.0, "internal": 0.6, "solar": 0.6},
    {"id": "z2", "floor": 1, "envelope": 10.0, "emitter": 40.0, "internal": 0.4, "solar": 0.4},
], "attic": True})
P = mc.default_params()
SYS = mc.build_system(P)


def test_zone_dc_gain_finite_positive():
    dc = mc.zone_dc_gain(SYS)
    assert len(dc) == mc.NZ, dc
    assert all(np.isfinite(dc)) and all(dc > 0), dc
    assert all(dc < 0.5), dc            # K per W: max enkele tienden, geen onzin-waarden


def test_zone_heat_inputs_adds_iz():
    Tz = np.full(mc.NZ, 20.0)
    k0, _ = mc.zone_heat_inputs(P, 100.0, 200.0, 60.0, Tz)
    iz = np.array([50.0, -30.0])
    k1, _ = mc.zone_heat_inputs(P, 100.0, 200.0, 60.0, Tz, Iz=iz)
    assert np.allclose(k1 - k0, iz), (k1 - k0)


def test_simulate_iz_cools_zone_and_costs_heat():
    N = 672                                   # 7 dagen: de massa's zijn traag, steady state duurt
    inp = {"T_o": np.full(N, 5.0), "T_att": np.full(N, 5.0), "S": np.zeros(N),
           "I": np.zeros(N), "Qv": np.full(N, 60.0)}
    sp = np.full((N, mc.NC), 21.0)
    sup = np.full(N, 45.0)
    x0 = np.full(mc.NX, 20.0)
    d0 = np.zeros(mc.NZ)
    res0 = mc.simulate(SYS, P, mc.DEFAULT_PLANT, x0, d0, inp, sp, sup)
    inp["Iz"] = np.tile(np.array([0.0, -500.0]), (N, 1))
    res1 = mc.simulate(SYS, P, mc.DEFAULT_PLANT, x0, d0, inp, sp, sup)
    # bij steady state compenseert de thermostaat de 500 W koellast volledig bij z2
    q_more = res1["Q"][-24:, 1].mean() - res0["Q"][-24:, 1].mean()
    assert 350.0 < q_more < 650.0, q_more
    # z1 (zonder koppeling) verandert nauwelijks
    assert abs(res1["T"][-1, 0] - res0["T"][-1, 0]) < 0.15
    # en de omrekening via de DC-gain is consistent met het model: -1/dc W vraagt bij steady
    # state exact 1/dc W extra emitterwarmte (de engine rekent delta_k / dc)
    dc = mc.zone_dc_gain(SYS)
    inp["Iz"] = np.tile(np.array([0.0, -1.0 / dc[1]]), (N, 1))
    sp_off = np.full((N, mc.NC), 15.0)          # lager dan de eindtemperatuur: thermostaat aan
    r0 = mc.simulate(SYS, P, mc.DEFAULT_PLANT, x0, d0, inp, sp_off, sup)
    inp["Iz"] = np.zeros((N, mc.NZ))
    r1 = mc.simulate(SYS, P, mc.DEFAULT_PLANT, x0, d0, inp, sp_off, sup)
    q_extra = r0["Q"][-24:, 1].mean() - r1["Q"][-24:, 1].mean()
    assert abs(q_extra - 1.0 / dc[1]) < 0.1 * (1.0 / dc[1]), (q_extra, 1.0 / dc[1])


def test_extend_inputs_keeps_2d_zone_shape():
    # live bug: np.tile with a scalar reps tiled the columns of 2-D Iz (96,7) -> (96,28),
    # breaking mc.autonomy every cycle ("autonomy failed: ... size 7 ... size 28")
    inp = {"T_o": np.full(96, 5.0), "Iz": np.ones((96, mc.NZ))}
    e = mc.extend_inputs(inp, 96 * 7)
    assert e["T_o"].shape == (96 * 7,), e["T_o"].shape
    assert e["Iz"].shape == (96 * 7, mc.NZ), e["Iz"].shape
    assert np.allclose(e["Iz"], 1.0)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"{name}: ok")
            except AssertionError as err:
                fails += 1
                print(f"{name}: FAIL {err!r}")
    sys.exit(1 if fails else 0)


def _synthetic(days=4, seed=1, w=None):
    """Data simulated from the prior model with varying heat input (open loop, one long segment)."""
    rng = np.random.default_rng(seed)
    n = days * 96
    t = np.arange(n)
    T_o = 5 + 3 * np.sin(2 * np.pi * t / 96)
    Qrad = np.zeros((n, mc.NC))
    for z in range(mc.NC):
        Qrad[:, z] = 800 + 600 * np.sign(np.sin(2 * np.pi * t / (8 + 4 * z)))     # rich excitation
    d = {"T_o": T_o, "T_att": T_o.copy(), "S": np.clip(400 * np.sin(2 * np.pi * (t - 30) / 96), 0, None),
         "I": np.full(n, 300.0), "Qv": np.full(n, 60.0), "Qrad": Qrad}
    d["Tz"] = np.full((n, mc.NZ), 20.0)
    sim = mc.segment_sim(SYS, P, d, np.array([0]), n - 1)[0]
    d["Tz"][1:] = sim + rng.normal(0, 0.03, sim.shape)
    if w is not None:
        d["w"] = w
    return d


def test_fit_reports_learned_ratio_per_group():
    d = _synthetic()
    p, sc = mc.fit_building(d, iters=3)
    unc = sc.get("unc")
    assert unc and set(unc) == {s[0] for s in mc.PARAM_SPEC}
    assert all(0.0 <= v <= 1.0 for v in unc.values())
    assert unc["Cz"] < 0.9                      # air capacity is excited by the heat input


def test_trust_weight_zero_ignores_corrupted_stretch():
    d = _synthetic()
    bad = d["Tz"].copy()
    bad[150:220] += 3.0                         # a stretch where the inputs were wrong
    w = np.ones(len(bad))
    w[150:220] = 0.0
    r_w = mc.residuals(mc.pack(P), dict(d, Tz=bad, w=w), np.array([100]), 96, mc.pack(P),
                       mc.prior_sigma(), 0.0)
    r_clean = mc.residuals(mc.pack(P), dict(d, w=w), np.array([100]), 96, mc.pack(P), mc.prior_sigma(), 0.0)
    r_n = mc.residuals(mc.pack(P), dict(d, Tz=bad), np.array([100]), 96, mc.pack(P), mc.prior_sigma(), 0.0)
    assert np.allclose(r_w, r_clean)            # the corrupted stretch has no influence at weight 0
    assert not np.allclose(r_n, r_w)
