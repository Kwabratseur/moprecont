"""FMU-free tests of the controller side of the BOPTEST benchmark (bench/boptest_mpc.py).

Run: python3 -m pytest tests/test_boptest_mpc.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import moprecont.core.mpc_core as mc  # noqa: E402
from bench import boptest_mpc as bm  # noqa: E402
from bench.boptest_env import TESTCASES  # noqa: E402

DAY = 86400.0


@pytest.fixture(autouse=True)
def keep_house():
    """The core keeps one house at module level: give the next test file back the one it configured."""
    before = {k: v for k, v in vars(mc).items() if k.isupper()}
    yield
    vars(mc).update(before)


class Bands:
    """Comfort limit 16 degC, 20 degC from 18:00 to 22:00."""

    def band(self, zones, t0, n, dt=900.0):
        h = ((t0 + dt * np.arange(n)) / 3600.0) % 24
        lo = np.where((h >= 18) & (h < 22), 20.0, 16.0)
        return np.repeat(lo[:, None], len(zones), axis=1), np.full((n, len(zones)), 24.0)


class House:
    """Stands in for the simulator: a room that is warm two hours after every rise of the limit."""

    def __init__(self):
        self.spec = {"zones": ["a", "b"], "comfort": ["A", "B", "Hall"]}
        self.res, self.step_s, self.starts = Bands(), 900.0, []

    def reset(self, start_time, period_s):
        self.t, self.end = start_time, start_time + period_s
        self.starts.append((start_time, period_s))

    def step(self, action):
        assert action is None                                  # only watching
        self.t += self.step_s
        h = (self.t / 3600.0) % 24
        T = 18.0 + min(max(h - 18.0, 0.0), 2.0)
        return {"fine": [{"temp_end": np.array([T, 20.0, 5.0])}]}, 0.0, self.t >= self.end, False, {}

    def close(self):
        pass


def test_usual_shortage_is_what_the_existing_control_left_after_a_rise():
    env = House()
    usual = bm.usual_shortage(env, 30 * DAY)
    assert list(usual) == [18 * 4]                                      # dated by the clock
    short = usual[18 * 4]
    assert short.shape == (96, 2)                                       # until the next rise
    assert np.allclose(short[:8, 0], 2.0 - 0.25 * np.arange(1, 9))      # 18.25 after a quarter, 20 after two hours
    assert short[8:].max() == 0.0 and short[:, 1].max() == 0.0
    # two evenings, not two weeks; the last one is left out because its day is not over yet
    assert env.starts == [(27 * DAY, 2.75 * DAY)]


def test_usual_shortage_without_a_rise_is_none():
    env = House()
    env.res.band = lambda zones, t0, n, dt=900.0: (np.full((n, len(zones)), 20.0), None)
    assert bm.usual_shortage(env, 30 * DAY) is None and env.starts == []


def test_usual_shortage_never_starts_before_the_year():
    for day in (0, 0.5, 2, 3):                                          # the simulator hangs on a negative time
        env = House()
        bm.usual_shortage(env, day * DAY)
        assert all(start >= 0.0 for start, _ in env.starts), (day, env.starts)
    assert bm.usual_shortage(House(), 0.0) is None                      # nothing was seen


def test_after_rise_lays_the_shortage_behind_every_rise():
    env, short = House(), np.outer(np.arange(32, 0, -1), [0.1, 0.2])
    usual = {18 * 4: short}
    out = bm.after_rise(env, usual, 17.0 * 3600, 28 * 4)                # 17:00, over the rises of today and tomorrow
    assert out[:4].max() == 0.0
    assert np.allclose(out[4:36], short) and out[36:100].max() == 0.0
    assert np.allclose(out[100:], short[:12])
    # starting half an hour after the rise continues where the shortage is by then
    assert np.allclose(bm.after_rise(env, usual, 18.5 * 3600, 8), short[2:10])
    assert bm.after_rise(env, None, 17 * 3600.0, 8).max() == 0.0


def test_every_rise_takes_the_shortage_of_its_own_time_of_day():
    env = House()

    def band(zones, t0, n, dt=900.0):
        h = ((t0 + dt * np.arange(n)) / 3600.0) % 24
        lo = np.where(h >= 18, 20.0, np.where(h >= 7, 18.0, 16.0))
        return np.repeat(lo[:, None], len(zones), axis=1), None

    env.res.band = band
    usual = {6 * 4: np.full((44, 2), 0.3), 18 * 4: np.full((52, 2), 1.5)}    # the morning rise was seen at 06:00
    out = bm.after_rise(env, usual, 5 * 3600.0, 96)
    assert out[:8].max() == 1.5 and np.allclose(out[8:52], 0.3) and np.allclose(out[52:], 1.5)


def test_heat_balance_and_priors_scale_with_the_house():
    n = 96
    d = {"Tz": np.full((n, 1), 20.0), "T_o": np.zeros(n), "Qrad": np.full((n, 1), 3000.0),
         "S": np.full(n, 600.0), "I": np.full(n, 400.0)}
    assert abs(bm.heat_balance(d) - 200.0) < 1e-9
    # a week in summer says nothing about the loss; heat that does not add up in winter is a wrong signal
    assert bm.heat_balance(dict(d, T_o=np.full(n, 24.0))) is None
    assert bm.heat_balance(dict(d, T_o=np.full(n, 16.0))) is None
    with pytest.raises(ValueError, match="does not add up"):
        bm.heat_balance(dict(d, Qrad=np.full((n, 1), -3000.0)))
    for case, spec in TESTCASES.items():
        # without a measurement the loss follows the floor area
        plain, _ = bm.build_house(spec)
        usual = mc.model_h(plain)
        for loss in (0.8 * usual, 1.5 * usual):
            p, _ = bm.build_house(spec, loss)
            assert abs(mc.model_h(p) - loss) < 1.0, case
        plain, _ = bm.build_house(spec)
        ground = bm.GROUND_SHARE * bm.LOSS_PER_M2 * sum(bm.zone_areas(spec))
        assert abs(float(plain["H_floor"][0]) - ground) < 1e-6, case


def test_a_large_building_is_planned_as_a_slice_the_size_of_a_house():
    house = {"zone_areas": [100.0, 80.0], "passive": [{"id": "hal", "oppervlak_m2": 20.0}]}
    assert bm.slices(house) == 1.0 and bm.zone_areas(house) == [100.0, 80.0, 20.0]
    office = {"zone_areas": [2500.0, 2500.0]}
    assert bm.slices(office) == 20.0 and bm.zone_areas(office) == [125.0, 125.0]
    assert max(sum(bm.zone_areas(spec)) for spec in TESTCASES.values()) <= bm.HOUSE_M2 + 1e-6


def test_a_plan_equal_to_the_own_programme_leaves_the_thermostat_alone():
    only = {"inputs": {"supply": None}}
    assert bm.leave_alone(only, np.array([21.0, 19.5]), np.array([21.0, 21.0])) == [None, 19.5]
    for more in ({"supply": "sup"}, {"supply": None, "heat_gate": {"base": "x"}}):
        assert bm.leave_alone({"inputs": more}, np.array([21.0]), np.array([21.0])) == [21.0]


def test_the_loop_knows_no_case_by_name():
    source = open(bm.__file__).read()
    assert not [case for case in TESTCASES if case in source]


class LooseThermostat:
    """A one-room house at -2 degC whose thermostat holds the room 0.4 K below what was asked."""

    def __init__(self):
        self.spec = {"zones": ["a"], "zone_areas": [100.0], "comfort": ["A"], "year": 2000, "floor": False,
                     "inputs": {"setpoints": ["a"], "supply": None}}
        self.asked, self.step_s = [], 900.0
        flat = lambda v: (lambda zone, t: np.full(np.shape(t), v))  # noqa: E731
        self.res = type("Res", (), {"heat": ["gas"], "lower": staticmethod(flat(20.0)), "upper": staticmethod(flat(24.0)),
                                    "band": lambda s, zones, t0, n, dt=900.0: (np.full((n, 1), 20.0), np.full((n, 1), 24.0)),
                                    "forecast": lambda s, t0, n, dt=900.0: {"T_o": np.full(n, -2.0), "S": np.zeros(n), "I": np.zeros(n)}})()

    def price_mean(self, t, dt):
        return 0.3

    def heat_price(self, t, dt):
        return 0.1

    def _obs(self):
        one = {"temp": np.array([self.T]), "qrad": np.array([3000.0]), "t_sup": 50.0, "p_ele": 50.0, "q_energy": 3300.0}
        return {**one, "time": self.t, "t_set": np.array([20.0]), "mean": one, "price": 0.3,
                "fine": [{**one, "temp_end": one["temp"], "dt": 900.0}]}

    def reset(self, start_time, period_s, warmup_s=0.0):
        self.t, self.end, self.T = start_time, start_time + period_s, 19.6

    def step(self, action):
        self.asked.append(action["setpoints"][0] if action["setpoints"][0] is not None else 20.0)
        self.t, self.T = self.t + 900.0, self.asked[-1] - 0.4
        return self._obs(), 0.0, self.t >= self.end, False, {}

    def kpis(self):
        return {}

    def close(self):
        pass


def test_the_thermostats_are_measured_again_every_night():
    env = LooseThermostat()
    p, plant = bm.build_house(env.spec, 140.0)
    plant.update(th_offset=[0.0], UA=[200.0], UA_p=[])
    _, log, _ = bm.run_mpc(env, p, plant, 0.9, 40 * DAY + 19 * 3600.0, 5.75 / 24)
    before, after = [r for r in log if r["t"] <= 41 * DAY], [r for r in log if r["t"] > 41 * DAY]
    assert {r["held"][0] for r in before} == {0.0} and {r["held"][0] for r in after} == {0.4}
    assert before[-1]["T"][0] < 19.7 and after[-1]["T"][0] > 19.9            # the limit is 20 degC
    assert plant["th_offset"] == [0.0]                                       # the caller keeps its own
