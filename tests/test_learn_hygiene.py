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


def test_no_probe_asks_for_heat_in_a_house_that_is_too_warm():
    """A probe holds a thermostat on the temperature of its room: in a warm night that would ask for heat at 24 degrees."""
    grid = time.mktime(time.strptime("2026-07-06 00:00", "%Y-%m-%d %H:%M")) + 900 * np.arange(64)
    N, sp = len(grid), np.full((64, 1), 18.0)
    sp[28:] = 20.0                                            # from 7:00 on the day temperature
    ctx = {"lower": sp - 1, "upper": np.full((N, 1), 28.0), "sp_cap": sp + 0.5}

    def night(room):
        held = {}
        out, _ = learn.excitation(grid, sp, np.full(N, 35.0), ctx, [False], nc=1, th_offset=[0.3], default_offset=0.3,
                                  scale=0.0, T_pred=np.full((N + 1, 1), room), session=None, probe={0}, held=held)
        return out[learn.night(grid), 0], held
    warm, held = night(24.0)
    assert np.allclose(warm, 18.0) and not held
    cool, held = night(19.8)                                  # a house that cools down from the day is still probed
    assert (cool > 19.5).all() and held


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


def test_log_realised_and_boost():
    track = {}
    now = 1_800_000_000
    opt = {"sp": np.full((4, 2), 20.0), "sup": np.full(4, 35.0)}
    new = {"sp": opt["sp"] + 0.01, "sup": opt["sup"]}
    for k in range(3 * 96):                                   # three days of almost-zero variation
        learn.log_step(track, now - (3 * 96 - k) * 900, {"state": "auto", "result": "ok",
                                                         "price_factor": 1.0}, opt, new)
    r = learn.realised(track, now, 2)
    assert r["applied"] == r["quarters"] == 192 and r["dz_mean"] == 0.01
    assert learn.boost_factor(track, now) == learn.BOOST
    new2 = {"sp": opt["sp"] + 0.3, "sup": opt["sup"] + 4}
    for k in range(96):
        learn.log_step(track, now + k * 900, {"state": "auto", "result": "ok"}, opt, new2)
    assert learn.boost_factor(track, now + 96 * 900) == 1.0
    # old entries fall off after 7 days
    learn.log_step(track, now + 8 * 86400, {"state": "auto", "result": "drop"}, opt, opt)
    assert all(r["t"] >= now + 86400 for r in track["learn_log"])


def test_status_groups_and_thermostats():
    st = learn.status({"Cz": 0.2, "g": 0.5, "Cm": 0.9}, [40, 5, 30])
    by = {s["key"]: s["state"] for s in st}
    assert by == {"Cz": "geleerd", "g": "leert", "Cm": "onbekend", "th0": "geleerd", "th1": "onbekend", "th2": "leert"}


def test_heat_that_is_only_put_off_is_no_saving():
    """Learning that skips a quarter of heating "saved" that whole quarter, 16 euro a week in a real house, so the budget
    of the day never ran out. What it costs is making the same heat at another price."""
    from moprecont import house as house_mod, plan
    mc = plan.mc
    rooms = [{"name": n, "floor": i, "controlled": True, "climate": f"climate.{i}"} for i, n in enumerate(("Living", "Bedroom"))]
    p, plant = plan.build_model(house_mod.build_house({"rooms": rooms}))
    now, n = 1_796_000_400, 144
    grid = np.arange(now, now + n * 900, 900.0)

    def cost(price):
        inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 5.0), "S": np.zeros(n), "I": np.full(n, 300.0), "Qv": np.full(n, 60.0),
               "Iz": np.zeros((n, mc.NZ)), "price": price}
        est = mc.Estimator(p)
        est.init(np.array([18.5, 17.5]))                                        # cold: the heat pump runs
        ctx = plan.build_ctx(n, [20.0, 19.0], band=1.5, price=price)
        sp, sup = np.tile([20.0, 19.0], (n, 1)), np.full(n, 35.0)
        res, terms = mc.evaluate_plan((est.Ad, est.Bd), p, plant, est.T, est.d, inp, sp, sup, ctx)
        track = {"learn": learn.start_session(3, now)}
        new, info, _m = learn.apply(mc, {"sp": sp, "sup": sup, "res": res, "terms": terms}, ctx, grid, inp, np.array([False, False]), price,
                                    sysd=(est.Ad, est.Bd), p=p, plant=plant, x0=est.T, d0=est.d, track=track, auto_cfg={"on": False},
                                    active=True, now=now + 3600)
        return track["learn"]["cost_eur"], track["learn"]["kwh"], info["cost_step"]
    flat = cost(np.full(n, .25))
    assert abs(flat[1]) > .02 and abs(flat[0]) < 1e-9 and flat[2] == 0                 # it does change the heating, for nothing
    dear = np.full(n, .25)
    dear[:4] = .45
    eur, kwh, _step = cost(dear)
    later = dear[:96].mean()
    assert abs(kwh) > .02 and abs(eur - kwh * (.45 - later)) < 1e-3                       # the price now against that of the day
