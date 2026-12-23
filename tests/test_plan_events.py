"""Core tests for what the planner and the fit gained for schedules and dear hours:

- blocks that start at price jumps and schedule changes (ctx["align"]), optimal start with a pause while the
  price is up (ctx["lead_set"]), and a comfort yardstick from outside (ctx["comfort_ref"]); all off by default;
- the mass temperature at the start of a fit window comes from the measured history (mass_history);
- the measured thermostat offset, passive radiators on gas, a zero share and stored water after a restart.

Run: python3 -m pytest tests/test_plan_events.py
"""
import importlib.util
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "moprecont", "core", "mpc_core.py")
_spec = importlib.util.spec_from_file_location("mpc_core_events_copy", _PATH)
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

N = 24 * 4


@pytest.fixture(autouse=True)
def house():
    mc.configure({"zones": [{"id": "a", "floor": 0, "envelope": 60.0, "emitter": 150.0, "internal": 0.5, "solar": 0.5},
                            {"id": "b", "floor": 0, "envelope": 40.0, "emitter": 120.0, "internal": 0.5, "solar": 0.5,
                             "neighbours": ["a"]}], "attic": False})


def _case(rise=12, low=16.0, high=20.0, dear=(9, 14)):
    """From 0:00: limit ``low``, from hour ``rise`` on ``high``; the price is four times as high in hours ``dear``."""
    p, plant = mc.default_params(), dict(mc.DEFAULT_PLANT)
    h = np.arange(N) / 4.0
    lower = np.repeat(np.where(h >= rise, high, low)[:, None], mc.NC, axis=1)
    price = np.where((h >= dear[0]) & (h < dear[1]), 0.80, 0.20)
    inp = {"T_o": np.full(N, 3.0), "T_att": np.full(N, 6.0), "S": np.zeros(N), "I": np.zeros(N), "Qv": np.zeros(N)}
    ctx = {"pref": lower, "lower": lower, "upper": lower + 6.0, "price_eff": price}
    x0 = np.full(mc.NX, 17.0)
    return p, plant, x0, inp, lower + mc.THERMOSTAT_OFFSET, np.full(N, 45.0), ctx


def _plan(case, ctx_extra=None, **kw):
    p, plant, x0, inp, sp, sup, ctx = case
    return mc.optimise(mc.build_system(p), p, plant, x0, np.zeros(mc.NZ), inp, sp, sup, dict(ctx, **(ctx_extra or {})), **kw)


# ------------------------------------------------------------------ blocks and events
def test_blocks_without_events_are_the_fixed_grid():
    assert mc.block_starts(20, 8).tolist() == [0, 8, 16]
    assert mc.block_starts(20, 8, [0, 20, 25]).tolist() == [0, 8, 16]


def test_a_block_starts_at_every_event_and_none_is_too_long():
    b = mc.block_starts(40, 8, [5, 5, 22])
    assert {0, 5, 22} <= set(b.tolist())
    assert np.diff(np.append(b, 40)).max() <= 8 and np.diff(b).min() >= 1


def test_price_steps_sees_jumps_and_not_ripples():
    price = np.r_[np.full(8, 0.20), np.full(8, 0.22), np.full(8, 0.60), np.full(8, 0.15)]
    steps, dearer = mc.price_steps(price)
    assert steps.tolist() == [16, 24] and dearer.tolist() == [16]
    assert mc.price_steps(np.full(8, 0.3))[0].size == 0
    assert len(mc.price_steps(np.tile([0.1, 0.5], 40))[0]) == 8


# ------------------------------------------------------------------ optimal start
def _insulated():
    mc.configure({"zones": [{"id": "a", "floor": 0, "envelope": 24.0, "emitter": 150.0, "internal": 0.5, "solar": 0.5},
                            {"id": "b", "floor": 0, "envelope": 16.0, "emitter": 120.0, "internal": 0.5, "solar": 0.5,
                             "neighbours": ["a"]}], "attic": False})


LEADS = (0, 2, 4, 8, 12, 16, 20)


def test_optimal_start_heats_before_the_dear_hour():
    """A well insulated house, dear in the hour before the limit rises: the heat is there before that hour."""
    _insulated()
    case = _case(dear=(11, 12))
    ref = {"comfort_ref": case[6]["lower"]}                 # be warm on time
    plan, fixed = _plan(case, {**ref, "lead_set": LEADS, "align": True}), _plan(case, ref)
    rise = 12 * 4
    d = plan["decisions"]
    assert {11 * 4, 12 * 4} <= {int(b) for b in d["starts"]} and d["edges"] == [rise]
    assert d["lead"][0] > 4                                 # starts before the price goes up
    assert plan["res"]["T"][11 * 4, 0] > 19.0 > fixed["res"]["T"][11 * 4, 0]
    assert plan["cost"] < 0.8 * fixed["cost"]
    assert (plan["res"]["T"][rise + 4, :mc.NC] > 20.0 - 0.3).all()


def test_a_pause_lets_the_rooms_coast_through_the_dear_hours():
    """passes=0 plays a given decision: early from two hours before the rise, back to normal from one hour before."""
    case = _case(dear=(11, 12))
    ex = {"comfort_ref": case[6]["lower"], "lead_set": LEADS, "align": True}
    given = _plan(case, ex)["decisions"]
    given = dict(given, age=0, shift=[0.0] * len(given["shift"]), zoff=[0.0] * mc.NC, lead=[8.0], pause=[4.0])
    sp = _plan(case, ex, passes=0, init=given)["sp"][:, 0] - mc.THERMOSTAT_OFFSET
    assert np.allclose(sp[36:40], 16.0) and np.allclose(sp[40:44], 20.0)
    assert np.allclose(sp[44:48], 16.0) and np.allclose(sp[48:52], 20.0)


@pytest.mark.parametrize("low,dear", [(16.0, (11, 12)), (16.0, (10, 12)), (18.0, (11, 14))])
def test_the_search_finds_the_best_start_whatever_it_starts_from(low, dear):
    """Coordinate descent used to settle on another level for the whole day first and miss up to 30 %."""
    case = _case(low=low, dear=dear)
    ex = {"comfort_ref": case[6]["lower"], "lead_set": LEADS, "align": True}
    plan = _plan(case, ex)
    d = plan["decisions"]
    n = len(d["shift"])
    known = [_plan(case, ex, passes=1, init=dict(d, age=0, shift=[sh] * n, sup=[su] * n, zoff=[0.0] * mc.NC,
                                                 lead=[float(L)], pause=[0.0]))["cost"]
             for L in (4, 12) for sh in (0.0, 0.5) for su in (35.0,)]
    assert plan["cost"] <= 1.02 * min(known)


def test_optimal_start_never_costs_more_than_the_plan_without_it():
    for low, dear in ((16.0, (9, 14)), (18.0, (12, 15)), (16.0, (0, 1))):
        case = _case(low=low, dear=dear)
        assert _plan(case, {"lead_set": (0, 2, 4, 8, 12)})["cost"] <= _plan(case)["cost"] + 1e-6


def test_without_the_options_the_decisions_are_what_they_were():
    d = _plan(_case())["decisions"]
    assert set(d) == {"shift", "sup", "zoff"} and len(d["shift"]) == 12


def test_an_aligned_plan_is_picked_up_a_quarter_later():
    case = _case()
    extra = {"lead_set": (0, 4, 8, 12, 16), "align": True, "comfort_ref": case[6]["lower"]}
    first = _plan(case, extra)
    p, plant, x0, inp, sp, sup, ctx = case
    age = 3
    roll = lambda a: np.concatenate([a[age:], np.repeat(a[-1:], age, axis=0)])
    ctx2 = {k: roll(v) for k, v in dict(ctx, comfort_ref=ctx["lower"]).items()}
    ctx2.update(lead_set=extra["lead_set"], align=True)
    again = mc.optimise(mc.build_system(p), p, plant, first["res"]["T"][age], np.zeros(mc.NZ),
                        {k: roll(v) for k, v in inp.items()}, roll(sp), sup, ctx2, passes=0,
                        init=dict(first["decisions"], age=age))
    # passes=0: nothing is searched, so this is the old plan seen from three quarters later
    assert np.allclose(again["sp"][:N - 5 * 4], first["sp"][age:N - 5 * 4 + age])


# ------------------------------------------------------------------ comfort yardstick
def test_comfort_ref_stops_a_plan_from_excusing_itself_with_a_cold_house():
    case = _case(rise=2, dear=(2, 8))
    free = _plan(case)
    strict = _plan(case, {"comfort_ref": case[6]["lower"], "lead_set": (0, 2, 4, 8)})
    short = lambda r: np.maximum(case[6]["lower"] - r["res"]["T"][1:, :mc.NC], 0.0)[2 * 4:].sum()
    assert short(strict) < short(free)


def test_a_yardstick_equal_to_normal_control_changes_nothing():
    case = _case()
    free = _plan(case)
    same = _plan(case, {"comfort_ref": free["base_res"]["T"][1:, :mc.NC] - 0.05})
    assert np.array_equal(free["sp"], same["sp"]) and free["cost"] == same["cost"]


# ------------------------------------------------------------------ mass temperature from the history
def _history(n=6 * 96, seed=1):
    """A house with the heat in the floor, on for four hours and off for eight, simulated by the model itself."""
    mc.configure({"zones": [{"id": "a", "floor": 0, "envelope": 90.0, "emitter": 200.0, "internal": 1.0, "solar": 1.0,
                             "emitter_types": ["floor"]}], "attic": False})
    p = mc.default_params()
    rng = np.random.default_rng(seed)
    Ad, Bd = mc.build_system(p)
    d = {"T_o": 4.0 + 3.0 * np.sin(np.arange(n) * 2 * np.pi / 96), "S": np.zeros(n), "I": np.zeros(n), "Qv": np.zeros(n),
         "Qrad": np.where((np.arange(n) // 16) % 3 == 0, 7000.0, 0.0)[:, None]}
    d["T_att"] = d["T_o"] + 3.0
    x = np.empty((n, mc.NX))
    x[0] = 20.0
    for k in range(n - 1):
        x[k + 1] = Ad @ x[k] + Bd[:, 0] * d["T_o"][k] + Bd[:, 1] * d["T_att"][k] + Bd[:, 2:] @ d["Qrad"][k]
    d["Tz"] = x[:, :mc.NZ] + rng.normal(0.0, 0.02, (n, mc.NZ))
    return p, d, x


def test_mass_history_finds_a_warm_floor():
    p, d, x = _history()
    mass = mc.mass_history(mc.build_system(p), p, d)
    settled = slice(3 * 96, None)
    guess = np.array([mc.start_state(d["Tz"], s)[mc.NZ:] for s in range(len(mass))])
    error = lambda m: float(np.sqrt(np.mean((m[settled] - x[settled, mc.NZ:]) ** 2)))
    assert np.ptp(x[settled, mc.NZ]) > 2.0                    # there is something to find
    assert error(mass) < 0.3 and error(mass) < 0.25 * error(guess)


def test_mass_history_survives_gaps_and_a_blind_room():
    p, d, x = _history()
    d["Tz"][300:340] = np.nan
    mass = mc.mass_history(mc.build_system(p), p, d)
    assert np.isfinite(mass).all() and abs(mass[-1, 0] - x[-1, mc.NZ]) < 0.5
    d["T_o"][200:204], d["Qrad"][420] = np.nan, np.nan           # weather and heat meter out for a while
    mass = mc.mass_history(mc.build_system(p), p, d)
    assert np.isfinite(mass).all() and abs(mass[-1, 0] - x[-1, mc.NZ]) < 0.5
    d["Tz"][:] = np.nan
    d["Tz"][0] = 20.0
    assert np.isfinite(mc.mass_history(mc.build_system(p), p, d)).all()


def test_a_heavier_mass_is_not_corrected_with_more_heat():
    p, d, _ = _history()
    bumped = dict(d, Tz=d["Tz"].copy())
    bumped["Tz"][300] += 1.0                                     # one surprise of a degree in the room

    def heat(factor):
        q = dict(p, Cm=p["Cm"] * factor)
        s = mc.build_system(q)
        return float((mc.mass_history(s, q, bumped) - mc.mass_history(s, q, d))[300, 0] * q["Cm"][0])
    assert heat(1.0) > 0.0
    assert abs(heat(10.0) / heat(1.0) - 1.0) < 0.05 and abs(heat(100.0) / heat(1.0) - 1.0) < 0.05
    assert abs(heat(0.5) / heat(1.0) - 0.5) < 0.05               # a lighter one keeps the share in degrees


@pytest.mark.parametrize("factor, extra", [(2.5, 0.0), (1.6, 1500.0)])
def test_a_fit_does_not_escape_to_an_endless_mass_when_the_heat_does_not_add_up(factor, extra):
    p, d, _ = _history()
    d["Qrad"] = d["Qrad"] * factor + extra                       # the heat meter reads far too much
    found, _ = mc.fit_building(d, iters=12)
    assert float(np.sum(found["Cm"])) < 3.0 * float(np.sum(p["Cm"]))          # was 5.3 and 4.3 times
    assert mc.model_h(found) > 2.0 * mc.model_h(p)               # it ends up in the losses, where it belongs


def test_a_fit_does_not_get_stuck_on_the_limit_of_a_parameter():
    p, d, _ = _history()
    Ad, Bd = mc.build_system(p)
    x = np.full(mc.NX, 20.0)
    for k in range(len(d["T_o"])):                               # 3 kW the model may not explain: b stops at 600 W
        d["Tz"][k] = x[:mc.NZ]
        x = Ad @ x + Bd[:, 0] * d["T_o"][k] + Bd[:, 1] * d["T_att"][k] + Bd[:, 2:] @ (d["Qrad"][k] + 3000.0)
    limit = mc.unpack(mc.bounds()[1])["b"]
    found = [mc.fit_building(d, p_init=dict(p, b=limit, Cm=p["Cm"] * times), iters=15) for times in (2.0, 0.5)]
    (one, sc_one), (two, sc_two) = found
    assert one["b"] > 0.95 * limit and two["b"] > 0.95 * limit
    assert sc_one["rmse_all"] == pytest.approx(sc_two["rmse_all"], rel=0.02)  # was .140 and .165, now .124 twice
    assert float(np.sum(one["Cm"])) == pytest.approx(float(np.sum(two["Cm"])), rel=0.02)


def test_a_log_that_starts_without_any_reading_can_still_be_judged():
    p, d, x = _history()
    last = np.array([len(x) - 1 - 2 * 96, len(x) - 1 - 96])
    clean = mc.score(p, d, last)["rmse_all"]
    d["Tz"][:3] = np.nan                                         # just after a restart no sensor has reported yet
    mass = mc.mass_history(mc.build_system(p), p, d)
    assert np.isfinite(mass).all() and np.isfinite(mc.score(p, d)["rmse_all"])
    # the first guess is off by more than two degrees here (the room drops fast) and has faded by the end
    assert abs(mass[0, 0] - x[0, mc.NZ]) > 2.0 and abs(mass[-1, 0] - x[-1, mc.NZ]) < 0.2
    assert mc.score(p, d, last)["rmse_all"] < clean + 0.1


def test_the_fit_finds_the_mass_of_a_heated_floor():
    p, d, _ = _history()
    truth = dict(p, Cm=np.asarray(p["Cm"]) * 1.0)
    found, sc = mc.fit_building(d, p_init=dict(p, Cm=np.asarray(p["Cm"]) * 2.5), iters=15)
    assert sc["rmse_all"] < 0.15
    assert 0.6 < float(found["Cm"][0] / truth["Cm"][0]) < 1.6


def test_a_held_out_stretch_is_judged_with_a_run_up():
    """The true model is right about the last day once it knows the days before it; from nothing it is not."""
    p, d, _ = _history()
    plant = dict(mc.DEFAULT_PLANT)
    last = len(d["T_o"]) - 97
    day = {k: v[last:] for k, v in d.items()}
    assert mc.score(p, d, np.array([last]))["rmse_all"] < 0.15
    assert mc.score(p, day, np.array([0]))["rmse_all"] > 2 * mc.score(p, d, np.array([last]))["rmse_all"]
    d["sp"], d["sup_sp"] = np.full((len(d["T_o"]), mc.NC), 10.0), np.full(len(d["T_o"]), 30.0)
    x0 = mc.start_state(d["Tz"], last)
    x0[mc.NZ:] = mc.mass_history(mc.build_system(p), p, d)[last]
    inp = {k: d[k][last:last + 96] for k in ("T_o", "T_att", "S", "I", "Qv")}
    res = mc.simulate(mc.build_system(p), p, plant, x0, np.zeros(mc.NZ), inp, d["sp"][last:last + 96], d["sup_sp"][last:last + 96])
    want = np.sqrt(np.mean((res["T"][1:, :mc.NZ] - d["Tz"][last + 1:last + 97]) ** 2))
    assert mc.closed_loop_score(p, plant, d, np.array([last])) == pytest.approx(want)


# ------------------------------------------------------------------ sunlight on floors and walls
def _sunny(share):
    mc.configure({"zones": [{"id": "a", "floor": 0, "envelope": 90.0, "emitter": 200.0, "internal": 1.0, "solar": 1.0}],
                  "attic": False, "sun_to_mass": share})
    p = dict(mc.default_params(), g=np.array([1.0]), fs=np.array([0.0]))
    n = 96
    inp = {"T_o": np.full(n, 5.0), "T_att": np.full(n, 5.0), "S": np.where((np.arange(n) >= 32) & (np.arange(n) < 48), 2500.0, 0.0),
           "I": np.zeros(n), "Qv": np.zeros(n)}
    sysd = mc.build_system(p)
    return p, sysd, inp, mc.simulate(sysd, p, mc.DEFAULT_PLANT, np.full(mc.NX, 18.0), np.zeros(1), inp, np.full((n, 1), 5.0), np.full(n, 30.0))


def test_sun_on_the_mass_gives_a_lower_peak_and_lasts_longer():
    air, mass = _sunny(0.0)[3]["T"][:, 0], _sunny(0.6)[3]["T"][:, 0]
    assert mass[33:49].max() < air[33:49].max() - 0.5
    assert mass[90] > air[90] + 0.05                                # and the heat is still there next morning
    assert _sunny(0.0)[1].sun is None                               # off: exactly the model of before


def test_the_sun_share_moves_heat_and_does_not_make_any():
    """All parts of the model add the same correction: the free run, the fit, the mass history and the filter."""
    p, sysd, inp, res = _sunny(0.6)
    cap = np.concatenate([p["Cz"], p["Cm"]])
    assert abs(cap @ sysd.sun[:, 0]) < 0.05 * mc.DT                 # J per W: only a little more or less loss meanwhile
    d = dict(inp, Tz=res["T"][:-1, :1], Qrad=res["Q"])
    pred = mc.segment_sim(sysd, p, dict(d, Tz=np.full((96, 1), 18.0)), np.array([0]), 95)
    x0 = mc.start_state(np.full((96, 1), 18.0), 0)
    free = mc.simulate(sysd, p, mc.DEFAULT_PLANT, x0, np.zeros(1), inp, np.full((96, 1), 5.0), np.full(96, 30.0))["T"]
    assert np.allclose(pred[0, :, 0], free[1:96, 0])
    miss = lambda P, R: (mc.mass_history(mc.build_system(P[0]), P[0], dict(P[2], Tz=R["T"][:-1, :1], Qrad=R["Q"]))
                         - R["T"][:96, 1:])[31:49, 0]
    sunny = miss(_sunny(0.6), res)                                  # last: leaves the house of this test configured
    assert np.ptp(sunny) < 0.03                                     # the 0.3 K sunlight adds is followed, not missed
    est = mc.Estimator(p)
    est.init([18.0], Tm=[18.0])
    for k in range(48):
        known, _ = mc.zone_heat_inputs(p, inp["S"][k], 0.0, 0.0, est.T[:1])
        est.step(5.0, 5.0, known, res["T"][k + 1, :1], sun=p["g"] * inp["S"][k])
    assert abs(est.T[1] - res["T"][48, 1]) < 0.05 and abs(est.d[0]) < 5.0


# ------------------------------------------------------------------ cooling that runs by itself
def test_a_house_with_cooling_stays_cool_and_pays_for_it():
    p, sysd, inp, _ = _sunny(0.0)
    inp = dict(inp, S=inp["S"] * 4)
    sim = lambda i, eer=3.0: mc.simulate(sysd, p, dict(mc.DEFAULT_PLANT, eer=eer), np.full(mc.NX, 18.0), np.zeros(1), i,
                                         np.full((96, 1), 5.0), np.full(96, 30.0))
    free, cooled = sim(inp), sim(dict(inp, T_cool=np.full((96, 1), 22.0)))
    assert free["T"][:, 0].max() > 24 and "Pcool" not in free
    assert cooled["T"][:, 0].max() < 22 + 1e-6
    assert (cooled["Pcool"][:32] == 0).all() and cooled["Pcool"].max() > 100
    assert np.allclose(sim(dict(inp, T_cool=np.full((96, 1), 22.0)), eer=6.0)["Pcool"] * 2, cooled["Pcool"])
    ctx = {"lower": np.full((96, 1), 5.0), "upper": np.full((96, 1), 22.0), "pref": np.full((96, 1), 5.0), "price_eff": np.full(96, 0.4)}
    for gas in ({}, {"heat_carrier": "gas", "price_gas": np.full(96, 0.1)}):       # cooling always costs electricity
        with_c, without = (mc.plan_terms(r, dict(ctx, **gas), mc.DEFAULT_WEIGHTS)
                           for r in (cooled, {k: v for k, v in cooled.items() if k != "Pcool"}))
        assert abs(with_c["energie"] - without["energie"] - 0.4 * cooled["Pcool"].sum() / 4000) < 1e-9


# ------------------------------------------------------------------ the circulation pump
def test_pump_electricity_follows_the_flow_that_is_needed():
    p, sysd, inp, _ = _sunny(0.0)
    sim = lambda pump, sup: mc.simulate(sysd, p, dict(mc.DEFAULT_PLANT, UA=[200.0], stooklijn=[0.0, 1.0, 0.0], pump_w=pump), np.full(mc.NX, 18.0),
                                        np.zeros(1), inp, np.full((96, 1), 19.0), np.full(96, sup))
    cool, hot = sim(100.0, 40.0), sim(100.0, 55.0)
    assert "Ppump" not in sim(0.0, 40.0)
    assert 0 < cool["Ppump"].max() <= 100.0 + 1e-9 and (cool["Ppump"][cool["Q"].sum(axis=1) == 0] == 0).all()
    assert hot["Ppump"].sum() < 0.75 * cool["Ppump"].sum()          # hotter water carries the same heat with less flow
    assert np.allclose(hot["Q"][40:], cool["Q"][40:])


def test_a_gas_house_with_a_pump_plans_hotter_water():
    """The boiler does not care how hot the water is, the pump does. Without pump_w the plan cannot know."""
    p, plant, x0, inp, sp, sup, ctx = _case()
    ctx = dict(ctx, heat_carrier="gas", price_gas=ctx["price_eff"] * 0.5, gas_eta=0.9)
    run = lambda pump: _plan((p, dict(plant, pump_w=pump), x0, inp, sp, sup, ctx), sup_limits=(35.0, 60.0))
    without, with_pump = run(0.0), run(400.0)
    on = without["res"]["Q"].sum(axis=1) > 0
    assert with_pump["sup"][on].mean() > without["sup"][on].mean() + 1.0


# ------------------------------------------------------------------ smaller corrections
def test_a_share_of_zero_keeps_the_fit_vector_finite():
    p = mc.default_params()
    p["g"] = np.array([0.5, 0.0])
    assert np.isfinite(mc.pack(p)).all()
    back = mc.unpack(mc.pack(p))["g"]
    assert back[0] == pytest.approx(0.5) and 0.0 < back[1] < 0.2      # the fit starts at its lower bound


def test_setpoint_limits_use_the_measured_offset():
    case = _case(rise=0)
    p, plant, x0, inp, sp, sup, ctx = case
    plant["th_offset"] = [0.5, -0.1]
    plan = mc.optimise(mc.build_system(p), p, plant, x0, np.zeros(mc.NZ), inp, ctx["lower"] + np.array([0.5, -0.1]), sup, ctx)
    assert (plan["sp"] >= ctx["lower"] + np.array([0.5, -0.1]) - 1e-9).all()


def test_gas_pays_for_the_passive_radiators_too():
    ctx = {"heat_carrier": "gas", "price_gas": np.full(4, 0.1), "price_eff": np.full(4, 0.3), "gas_eta": 1.0,
           "pref": np.full((4, 2), 20.0), "lower": np.full((4, 2), 16.0), "upper": np.full((4, 2), 25.0)}
    res = {"T": np.full((5, mc.NX), 20.0), "Q": np.full((4, 2), 1000.0), "P": np.zeros(4), "Tw": np.full(4, 40.0)}
    without = mc.plan_terms(res, ctx, mc.DEFAULT_WEIGHTS)
    with_hall = mc.plan_terms(dict(res, Qp=np.full((4, 1), 500.0)), ctx, mc.DEFAULT_WEIGHTS)
    assert abs(without["energie"] - 0.2) < 1e-9 and abs(with_hall["energie"] - 0.25) < 1e-9


def test_a_room_that_is_never_held_has_no_thermostat_offset():
    n = 200
    rng = np.random.default_rng(0)
    d = {"sp": np.full((n, 2), 20.0), "valve": np.full((n, 2), 0.5), "dhw": np.zeros(n),
         "Tz": 20.0 - np.column_stack([rng.normal(0.2, 0.05, n), np.linspace(-0.6, 1.4, n)])}
    off, count = mc.thermostat_offsets(d)
    assert off[0] == pytest.approx(0.2, abs=0.03) and off[1] is not None and min(count) >= 190
    held, _ = mc.thermostat_offsets(d, max_spread=0.5)
    assert held[0] == off[0] and held[1] is None
