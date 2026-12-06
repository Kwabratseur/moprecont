"""Learning additions: trust weights in the fit data, price-aware amplitude, night probes in auto."""
import time

import numpy as np

from moprecont import fitdata, learn


def test_trust_weights_downweight_clipped_internal_gains():
    I = np.array([500.0] * 10 + [4000.0] + [500.0] * 20)
    w = fitdata.trust_weights(I, 2000.0, len(I))
    assert w[9] == 1.0 and w[10] == fitdata.SUSPECT_W
    assert (w[10:10 + fitdata.SUSPECT_TAIL + 1] == fitdata.SUSPECT_W).all()
    assert w[10 + fitdata.SUSPECT_TAIL + 1] == 1.0
    assert (fitdata.trust_weights(None, 2000.0, 5) == 1).all()


def test_price_factor_cheap_learns_more():
    f = learn.price_factor([0.20, 0.30, 0.40, 0.50, -0.01])
    assert f[4] == 1.6                                        # negative price: full
    assert f[0] > f[1] > f[2] > f[3]                          # cheap -> expensive
    assert abs(f[3] - 0.2) < 1e-9
    assert (learn.price_factor([0.3, 0.3, 0.3]) == 1).all()  # flat price: neutral
    assert (learn.price_factor([]) == 1).all()


def test_auto_probes_run_at_night_only():
    # 8 h grid starting at local midnight, two zones, zone 1 needs a probe
    t0 = time.mktime(time.strptime("2026-12-06 00:00", "%Y-%m-%d %H:%M"))
    grid = t0 + 900 * np.arange(32)
    N, nc = len(grid), 2
    sp = np.full((N, nc), 20.0)
    sup = np.full(N, 35.0)
    ctx = {"lower": np.full((N, nc), 19.0), "upper": np.full((N, nc), 22.0)}
    T_pred = np.full((N + 1, nc), 20.5)
    held = {}
    sp2, _ = learn.excitation(grid, sp, sup, ctx, [False, False], nc=nc, th_offset=[0.3, 0.3],
                              default_offset=0.3, scale=0.0, T_pred=T_pred, session=None,
                              probe={1}, held=held)
    night = learn.night(grid)
    assert held, "auto mode now keeps probe setpoints"
    assert np.allclose(sp2[~night, 1], 20.0)                  # no probe outside 1-6 h (scale 0)
    assert not np.allclose(sp2[night, 1], 20.0)               # probe setpoint at night
    assert np.allclose(sp2[:, 0], 20.0)                       # zone 0 not probed


def test_channel_weights_follow_uncertainty():
    w = learn.channel_weights(None)
    assert w == {"supply": 1.0, "setpoint": 1.0, "slow": 1.0}
    unc = {"Hm": 0.05, "Cm": 0.06, "H_slab": 0.05, "k_env": 0.04,       # mass/heat path well known
           "Cz": 0.9, "K": 0.7, "Kv": 0.8, "b": 0.3, "H_floor": 0.1}
    w = learn.channel_weights(unc)
    assert w["supply"] == learn.W_MIN and w["setpoint"] == 0.9 and w["slow"] == learn.W_MIN


def test_slow_channel_holds_per_day():
    t0 = time.mktime(time.strptime("2026-12-06 12:00", "%Y-%m-%d %H:%M"))
    grid = t0 + 900 * np.arange(96)
    N, nc = len(grid), 1
    sp = np.full((N, nc), 20.0)
    ctx = {"lower": np.full((N, nc), 18.0), "upper": np.full((N, nc), 23.0)}
    sp2, _ = learn.excitation(grid, sp, np.full(N, 35.0), ctx, [False], nc=nc, th_offset=[0.3],
                              default_offset=0.3, scale=1.0, session=None,
                              weights={"supply": 1.0, "setpoint": 0.0, "slow": 1.0})
    d = sp2[:, 0] - 20.0
    day = (grid // 86400).astype(int)
    for dd in set(day):
        assert np.ptp(d[day == dd]) < 1e-9                    # one level per day
    assert set(np.round(d, 3)) <= {-0.3, 0.0, 0.3}


def test_learned_ratio_bounds():
    from moprecont.core import mpc_core as mc
    import moprecont.core.mpc_core as core
    n = sum(s[1] for s in core.PARAM_SPEC) if core.PARAM_SPEC else 0
    if not n:
        return
    sig = mc.prior_sigma()
    w = 10.0
    prior_only = np.diag((w / sig) ** 2)
    r = mc.learned_ratio(prior_only, sig, w)
    assert all(abs(v - 1.0) < 1e-6 for v in r.values())        # no data: fully prior-dominated
    r2 = mc.learned_ratio(prior_only + np.eye(n) * 1e6, sig, w)
    assert all(v < 0.5 for v in r2.values())
