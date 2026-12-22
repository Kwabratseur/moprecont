"""FMU-free unit tests for the BOPTEST bench KPI logic (bench/boptest_env.py, PRs #33/#36/#37):
price bands, time-varying thermal pricing (thermal_factor), schedule-based comfort KPIs vs the
active-setpoint variant, and KPI accumulation. The env is stubbed (no FMU needed).

Run: python3 -m pytest tests/test_boptest_kpi.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.boptest_env import BoptestEnv  # noqa: E402


def _env(**kw):
    """BoptestEnv without an FMU: only the attributes _step_cost / price_at touch."""
    e = object.__new__(BoptestEnv)
    e.step_s = kw.get("step_s", 3600.0)
    e.price_day, e.price_night, e.price_peak = 0.30, 0.15, 0.60
    e.peak_hours = (17, 20)
    e.thermal_price = kw.get("thermal_price", None)
    e.thermal_factor = kw.get("thermal_factor", 0.5)
    e.comfort_schedule = kw.get("comfort_schedule")
    e.t = kw.get("t", 0.0)
    e.n_steps = 0
    e._kpi = {"energy_kwh": 0.0, "cost_eur": 0.0, "kh_under": 0.0, "kh_over": 0.0, "kwh": 0.0,
              "kh_under_active": 0.0, "kh_over_active": 0.0}
    return e


def _obs(temp=20.0, t_set=21.0, p_hp=0.0, p_pump=100.0, q=0.0):
    return {"time": 0.0, "temp": np.array([temp]), "t_out": 5.0, "solar": 0.0,
            "p_hp": p_hp, "p_pump": p_pump, "p_ele": 0.0, "q_energy": q, "qrad": np.zeros(1),
            "internal": np.zeros(1), "t_set": np.array([t_set]), "t_sup": 40.0}


def test_price_bands():
    e = _env()
    e.t = 3 * 3600.0          # 03:00 -> night
    assert e.price_at(e.t) == 0.15
    e.t = 12 * 3600.0         # 12:00 -> day
    assert e.price_at(e.t) == 0.30
    e.t = 18 * 3600.0         # 18:00 -> peak
    assert e.price_at(e.t) == 0.60
    e.t = 21 * 3600.0         # 21:00 -> day
    assert e.price_at(e.t) == 0.30


def test_thermal_price_follows_time_varying_signal():
    e = _env(thermal_factor=0.5)
    e.t = 18 * 3600.0                       # peak: elec 0.60, thermal 0.30
    obs = _obs(q=1000.0, p_pump=100.0)      # 1 kW_th + 0.1 kW elec for 1 h
    cost = -e._step_cost(obs) + 0.0         # reward = -(cost + comfort); comfort 0 here? no:
    # call directly for the cost part:
    e2 = _env(thermal_factor=0.5)
    e2.t = 18 * 3600.0
    e2._step_cost(obs)
    assert abs(e2._kpi["cost_eur"] - (0.1 * 0.60 + 1.0 * 0.30)) < 1e-9
    e3 = _env(thermal_factor=0.5)
    e3.t = 3 * 3600.0                       # night: elec 0.15, thermal 0.075
    e3._step_cost(obs)
    assert abs(e3._kpi["cost_eur"] - (0.1 * 0.15 + 1.0 * 0.075)) < 1e-9
    # legacy flat thermal price still supported
    e4 = _env(thermal_price=0.08)
    e4.t = 18 * 3600.0
    e4._step_cost(obs)
    assert abs(e4._kpi["cost_eur"] - (0.1 * 0.60 + 1.0 * 0.08)) < 1e-9


def test_comfort_kpi_uses_schedule_when_attached():
    # schedule setpoint 21, active (override) setpoint 20, room 24.0:
    # vs schedule: over = 24 - 24 = 0 ; vs active: over = 24 - 23 = 1 Kh
    sched = np.array([[21.0]] * 10)
    e = _env(comfort_schedule=sched)
    e.t = 12 * 3600.0
    e._step_cost(_obs(temp=24.0, t_set=20.0))
    assert abs(e._kpi["kh_over"] - 0.0) < 1e-9
    assert abs(e._kpi["kh_over_active"] - 1.0) < 1e-9
    # under: schedule 21 -> under = max(20 - 24, 0) = 0 ; active 20 -> max(19-24,0)=0
    e2 = _env(comfort_schedule=sched)
    e2.t = 12 * 3600.0
    e2._step_cost(_obs(temp=18.0, t_set=20.0))
    # vs schedule: under = 20 - 18 = 2 Kh ; vs active: 19 - 18 = 1 Kh
    assert abs(e2._kpi["kh_under"] - 2.0) < 1e-9
    assert abs(e2._kpi["kh_under_active"] - 1.0) < 1e-9


def test_comfort_schedule_index_follows_900s_grid():
    # eval step 3600 s, schedule recorded at 900 s: step 2 -> schedule row 8
    sched = np.array([[10.0 + i] for i in range(20)])
    e = _env(step_s=3600.0, comfort_schedule=sched)
    e.t = 12 * 3600.0
    e.n_steps = 2
    e._step_cost(_obs(temp=5.0, t_set=5.0))     # way below any schedule value -> under counts
    assert abs(e._kpi["kh_under"] - ((10.0 + 8) - 1.0 - 5.0)) < 1e-9


def test_kpi_accumulates_energy_and_kwh():
    e = _env()
    e.t = 12 * 3600.0
    e._step_cost(_obs(q=2000.0, p_pump=200.0))   # 2 kWh_th + 0.2 kWh elec in 1 h
    e.n_steps += 1
    e.t = 13 * 3600.0
    e._step_cost(_obs(q=2000.0, p_pump=200.0))
    assert abs(e._kpi["energy_kwh"] - 2 * (2.0 + 0.2)) < 1e-9
    assert abs(e._kpi["kwh"] - 2 * 0.2) < 1e-9


def test_price_average_crosses_hour_boundary():
    e = _env()
    e.price_profile = np.array([0.15] * 7 + [0.30] * 16 + [0.15])
    # 06:30 -> 07:30: half night, half day; never the price at the end only.
    assert abs(e.price_average(6.5 * 3600.0, 3600.0) - 0.225) < 1e-12


def test_interval_observation_uses_trapezoidal_power():
    e = _env()
    e.price_profile = np.full(24, 0.30)
    before = {"time": 0.0, "p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0,
              "q_energy": 1000.0, "temp": np.array([20.0]), "qrad": np.array([0.0])}
    after = {"time": 900.0, "p_hp": 0.0, "p_pump": 1000.0, "p_ele": 0.0,
             "q_energy": 3000.0, "temp": np.array([22.0]), "qrad": np.array([2.0])}
    interval = e._interval_observation(before, after, 900.0)
    assert interval["p_pump"] == 500.0
    assert interval["q_energy"] == 2000.0
    assert interval["temp"][0] == 21.0
    assert interval["qrad"][0] == 1.0
    assert interval["price"] == 0.30


def test_step_cost_uses_interval_price_and_integrated_power():
    e = _env()
    e.price_profile = np.array([0.15] * 7 + [0.30] * 16 + [0.15])
    e.t = 7.5 * 3600.0  # end of the interval; must not select the end price
    interval = {"p_hp": 0.0, "p_pump": 1000.0, "p_ele": 0.0,
                "q_energy": 2000.0, "temp": np.array([20.0])}
    e._step_cost(_obs(temp=20.0, t_set=21.0, p_pump=999.0, q=999.0),
                 interval=interval, dt_s=3600.0, interval_start=6.5 * 3600.0,
                 schedule_index=0)
    # 1 kWh electric + 2 kWh thermal, both at the 06:30 -> 07:30 mean price.
    assert abs(e._kpi["energy_kwh"] - 3.0) < 1e-12
    assert abs(e._kpi["cost_eur"] - (0.225 + 2.0 * 0.1125)) < 1e-12


def test_legacy_direct_cost_keeps_endpoint_price():
    e = _env()
    e.price_profile = np.array([0.15] * 7 + [0.30] * 16 + [0.15])
    e.t = 6.5 * 3600.0
    e._step_cost(_obs(p_pump=1000.0))
    # Direct legacy calls price at the observation endpoint (06:30 -> night),
    # not at the average of the following hour.
    assert abs(e._kpi["cost_eur"] - 0.15) < 1e-12
