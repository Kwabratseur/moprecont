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
