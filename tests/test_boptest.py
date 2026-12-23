"""Smoke test for the BOPTEST gym-style environment (bench/boptest_env.py).

Skipped unless fmpy is installed and MOPRECONT_BOPTEST=1 is set (the FMU is downloaded from
the BOPTEST repo on first use and needs libgfortran.so.4 preloaded, see bench/boptest_env.py),
so CI runs the suite without the benchmark.
"""
import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MOPRECONT_BOPTEST") != "1",
                                reason="set MOPRECONT_BOPTEST=1 to run the BOPTEST smoke test")

fmpy = pytest.importorskip("fmpy")

import sys  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.boptest_env import TESTCASES, BoptestEnv  # noqa: E402

DAY = 86400.0


def test_boptest_env_baseline_and_override():
    env = BoptestEnv("bestest_hydronic_heat_pump", step_s=3600)
    try:
        obs, _ = env.reset(start_time=355 * DAY, period_s=24 * 3600.0)
        assert obs["temp"].shape == (1,)
        for _ in range(24):
            obs, reward, terminated, truncated, _ = env.step(None)
            assert reward <= 0.0
        kpi = env.kpis()
        assert kpi["energy_kwh"] > 0.0          # it was cold: the heat pump ran
        assert 15.0 < obs["temp"][0] < 30.0      # sane room temperature
        assert terminated
    finally:
        env.close()


def test_boptest_env_setpoint_override_heats_up():
    env = BoptestEnv("bestest_hydronic_heat_pump", step_s=3600)
    try:
        env.reset(start_time=355 * DAY, period_s=12 * 3600.0)
        env.step(None)
        t_low = env._obs()["temp"][0]
        env.reset(start_time=355 * DAY, period_s=12 * 3600.0)
        for _ in range(12):
            obs, _, terminated, _, _ = env.step({"setpoints": [24.0], "supply": None})
            if terminated:
                break
        t_high = obs["temp"][0]
        assert t_high > t_low + 0.5              # the override actually heated the zone
    finally:
        env.close()


@pytest.mark.parametrize("case", TESTCASES)
def test_every_setpoint_arrives_at_once(case):
    """The simulator takes over what is written within one step, follows a change and gives the thermostat back."""
    if TESTCASES[case].get("spawn") and not shutil.which("spawn"):
        pytest.skip("needs the spawn program of BOPTEST on PATH")
    env = BoptestEnv(case, step_s=60.0)
    bases = env.spec["inputs"]["setpoints"]

    def now():
        return [v - 273.15 for v in env.fmu.getReal([env.vr[b + "_y"] for b in bases])]
    try:
        env.reset(start_time=341 * DAY, period_s=3600.0)
        env.step(None)
        own = now()
        for asked in (22.4, 18.2):
            for base in bases:
                env._overwrite(base, asked + 273.15)
            env.step(None)
            assert now() == pytest.approx([asked] * len(bases), abs=1e-6)
        for base in bases:
            env._release(base)
        env.step(None)
        assert now() == pytest.approx(own, abs=0.2)
    finally:
        env.close()
