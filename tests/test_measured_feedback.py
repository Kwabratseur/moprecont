import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import run_boptest as rb  # noqa: E402


def _band_ctx():
    pref = np.full((2, 2), 21.0)
    control_pref = np.full((2, 2), 20.0)
    tail_pref = np.full((1, 2), 22.0)
    return {
        "pref": pref,
        "lower": pref - 1.0,
        "control_lower": control_pref - 1.0,
        "tail_pref": tail_pref,
        "tail_lower": tail_pref - 1.0,
    }, control_pref


def test_safe_band_waits_for_samples_and_uses_separate_control_and_tail_preferences():
    # Restored safe-band policy: the measured/fallback error allowance narrows
    # both the scored penalty bands (lower/tail_lower) and the setpoint command
    # bound (control_lower), one-sided so an already stricter band is kept.
    ctx, control_pref = _band_ctx()
    # Seven large errors are not enough to activate the measured RMSE.
    rmse = rb._apply_measured_safe_band(ctx, np.full((7, 2), 4.0), min_samples=8,
                                        control_pref=control_pref)
    assert rmse == [None, None]
    assert np.allclose(ctx["lower"], ctx["pref"] - 0.75)          # fallback band 0.75 K
    assert np.allclose(ctx["control_lower"], control_pref - 0.75)  # fallback band 0.75 K
    assert np.allclose(ctx["tail_lower"], ctx["tail_pref"] - 0.75)  # fallback band 0.75 K

    ctx, control_pref = _band_ctx()
    rmse = rb._apply_measured_safe_band(ctx, np.full((8, 2), 0.16), min_samples=8,
                                        control_pref=control_pref)
    assert rmse == pytest.approx([0.4, 0.4])
    assert np.allclose(ctx["lower"], ctx["pref"] - 0.6)          # measured band 0.6 K
    assert np.allclose(ctx["control_lower"], control_pref - 0.6)   # measured band 0.6 K
    assert np.allclose(ctx["tail_lower"], ctx["tail_pref"] - 0.6)  # measured band 0.6 K


def test_safe_band_never_widens_and_only_uses_trailing_history():
    ctx, control_pref = _band_ctx()
    ctx["lower"] = ctx["pref"] - 0.2
    ctx["control_lower"] = control_pref - 0.2
    ctx["tail_lower"] = ctx["tail_pref"] - 0.2
    before = {k: ctx[k].copy() for k in ("lower", "control_lower", "tail_lower")}
    rb._apply_measured_safe_band(ctx, np.full((8, 2), 0.16), min_samples=8,
                                 control_pref=control_pref)
    for key in before:
        assert np.array_equal(ctx[key], before[key])

    ctx, _ = _band_ctx()
    errors = np.array([[4.0, 4.0], [0.16, 0.16]])
    rmse = rb._apply_measured_safe_band(ctx, errors, min_samples=1, max_samples=1)
    assert rmse == pytest.approx([0.4, 0.4])


def test_endpoint_errors_use_the_applied_interval_endpoint_and_lumped_mean():
    rb.build_house(2, False, None, 25.0, 1995)
    try:
        opt = {"res": {"T": np.zeros((5, rb.mc.NX))}}
        opt["res"]["T"][4, :2] = [22.0, 23.0]
        obs = {"temp": np.array([21.0, 24.0])}
        assert rb._measured_endpoint_squared_errors(opt, obs, 4).tolist() == [1.0, 1.0]
        # The lumped target is the mean of all FMU zones and the prediction is
        # the mean of the same model zones, not just the first predicted zone.
        obs = {"temp": np.array([20.0, 22.0])}
        assert rb._measured_endpoint_squared_errors(
            opt, obs, 4, apply_all=True).tolist() == [2.25]
        obs = {"temp": np.array([np.nan, 24.0])}
        errors = rb._measured_endpoint_squared_errors(opt, obs, 4)
        assert np.isnan(errors[0]) and errors[1] == 1.0
    finally:
        rb.build_house(1, False, None, 25.0, 1995)


def test_run_mpc_uses_first_block_and_only_prior_endpoint_errors(monkeypatch):
    p, plant = rb.build_house(1, False, None, 25.0, 1995)
    weather = [{"t_out": 5.0, "solar": 0.0, "internal": [0.0], "Qv": 60.0,
                "t_set_cool": 24.0, "t_set_cool_raw": 24.0} for _ in range(100)]
    schedule = np.full((100, 1), 21.0)

    class Env:
        spec = {"zones": ["z"], "inputs": {"setpoints": ["sp"], "supply": "sup"}}

        def __init__(self):
            self.actions = []
            self.last_samples = []

        def reset(self, start_time, period_s):
            self.t = float(start_time)
            self.end = self.t + float(period_s)
            self.last_samples = []

        def _obs(self):
            return {"time": self.t, "temp": np.array([22.0]), "t_sup": 38.0,
                    "actuator": 1.0, "water": np.array([]), "water_mass": np.array([]),
                    "qrad": np.array([0.0]), "q_energy": 0.0, "t_set": np.array([21.0])}

        def supply_limits(self):
            return (20.0, 50.0)

        def price_average(self, t, dt):
            return 0.3

        def price_at(self, t):
            return 0.3

        def step(self, action):
            self.actions.append(action)
            self.t += 3600.0
            self.last_samples = []
            obs = self._obs()
            obs["interval"] = {"p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0,
                               "q_energy": 0.0, "q_heat": np.array([0.0]),
                               "q_cool": np.array([0.0]), "p_heat": 0.0,
                               "p_cool": 0.0, "price": 0.3}
            return obs, 0.0, self.t >= self.end, False, {}

        def kpis(self):
            return {}

        def close(self):
            pass

    captured = []

    def fake_optimise(sys, p_arg, plant_arg, x0, d0, inp, sp, sup, ctx, *args, **kwargs):
        captured.append({key: np.asarray(ctx[key]).copy()
                         for key in ("lower", "control_lower", "tail_lower")})
        n_h = len(sup)
        res = {"T": np.full((n_h + 1, rb.mc.NX), 20.0),
               "Q": np.zeros((n_h, rb.mc.NC)), "P": np.zeros(n_h),
               "Tw": np.full(n_h, 20.0)}
        return {"decisions": {"zoff": np.zeros(rb.mc.NC)},
                "shift_blocks": np.array([0.5, -1.0]),
                "sup": np.full(n_h, 38.0), "actuator": np.ones(n_h),
                "res": res, "base_res": res, "terminal": 0.0}

    monkeypatch.setattr(rb.mc, "optimise", fake_optimise)
    monkeypatch.setattr(rb, "advance_bench_estimator", lambda *args, **kwargs: None)
    env = Env()
    rb.run_mpc(env, weather, schedule, p, plant, 0.0, 9.0 / 24.0, 3600.0,
               horizon_h=4.0, tail_h=1.0)

    assert len(captured) == 9
    # At t=2 h the old absolute-time index selected -1.0; a receding horizon
    # must apply the new plan's first block (+0.5) instead.
    assert env.actions[2]["setpoints"][0] == pytest.approx(21.5)
    # Restored safe-band policy: the scored penalty bands and the command bound
    # are all narrowed by the same error allowance (one-sided).
    # The first eight plans have fewer than eight prior endpoint errors (fallback
    # band 0.75 K).  The ninth plan is the first one allowed to use the measured
    # RMSE of 2 K (band 0.1 K).
    for i, cap in enumerate(captured):
        expected = 20.9 if i == 8 else 20.25
        assert cap["lower"][0, 0] == pytest.approx(expected)
        assert cap["tail_lower"][0, 0] == pytest.approx(expected)
        assert cap["control_lower"][0, 0] == pytest.approx(expected)
