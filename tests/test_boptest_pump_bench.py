"""FMU-free checks for the bench-side endogenous circulation-pump PI plumbing (issue #55).

Covers the bench half of the multizone pump-PI model: the identification
recorder channels, the dataset-based ``_pump_plant_from_data`` plant builder
(zone inference over the whole identification dataset), the refresh-only
``_apply_pump_dynamics`` helper, and the suppression of the binary
supply-derived flow proxy wherever the endogenous pump model is active.
The core-side LimPID simulation itself is tested separately
(tests/test_pump_pi.py).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import run_boptest as rb  # noqa: E402
from bench.run_boptest import run_identification  # noqa: E402

mc = rb.mc

# Mirrors bench/boptest_env.py TESTCASES["multizone_residential_hydronic"]["pump_pi"].
PUMP_SPEC = {
    "error": "m.error", "setpoint": "m.setpoint", "measurement": "m.measurement",
    "integral": "m.integral", "output": "m.output", "input": "m.input",
    "actual": "m.actual", "nominal": "m.nominal", "gain": "m.gain",
    "k": "m.k", "ti": "m.ti", "ni": "m.ni", "ymin": "m.ymin", "ymax": "m.ymax",
    "rise_time": "m.rise_time", "power": "m.power", "emission_power": "m.emission",
}

# Dataset keys the identification recorder must produce: start/end/mean per
# channel plus mean-only parameter/power series.
PUMP_DATASET_BASES = ("pump_integral", "pump_setpoint", "pump_measurement",
                      "pump_output", "pump_error", "pump_flow_actual", "pump_pi_input")
PUMP_DATASET_KEYS = tuple(
    base + suffix for base in PUMP_DATASET_BASES
    for suffix in ("_start", "_end", "")
) + ("pump_pi_k", "pump_pi_ti", "pump_pi_ni", "pump_pi_ymin", "pump_pi_ymax",
     "pump_pi_gain", "pump_nominal", "pump_pi_rise_time", "pump_power",
     "pump_pi_emission_power")


def _pump_obs(temp, *, integral=0.3, setpoint=19.0, measurement=None, output=0.4,
              flow=0.1, input_switch=1.0, error=None, **params):
    """Synthetic observation carrying the multizone pump_pi channels."""
    temp = list(temp)
    if measurement is None:
        measurement = float(temp[1])  # living room is controlled zone 1
    if error is None:
        error = setpoint - measurement
    values = {"pump_pi_k": 1.0, "pump_pi_ti": 600.0, "pump_pi_ni": 0.1,
              "pump_pi_ymin": 0.0, "pump_pi_ymax": 1.0, "pump_pi_gain": 0.25,
              "pump_nominal": 0.25, "pump_pi_rise_time": 30.0,
              "pump_power": 120.0, "pump_pi_emission_power": 60.0}
    values.update(params)
    obs = {"time": 0.0, "temp": np.asarray(temp, float),
           "t_set": np.full(len(temp), 21.0), "t_sup": 38.0,
           "qrad": np.zeros(len(temp)), "q_energy": 0.0,
           "water": np.array([]), "water_mass": np.array([]), "water_zone": np.array([]),
           "pump_pi_integral": float(integral), "pump_setpoint": float(setpoint),
           "pump_pi_measurement": float(measurement), "pump_pi_output": float(output),
           "pump_error": float(error), "pump_flow_actual": float(flow),
           "pump_pi_input": float(input_switch)}
    obs.update({key: float(value) for key, value in values.items()})
    return obs


class _PumpEnv:
    """Minimal env double for _apply_pump_dynamics (spec + _obs only)."""

    spec = {
        "zones": ["bth", "liv", "ro1", "ro2", "ro3", "hal"],
        "uncontrolled_zones": [{"id": "hal", "controlled": False}],
        "inputs": {"setpoints": ["sp"] * 5, "supply": "sup",
                   "actuator": {"key": "pump", "kind": "continuous", "override": False}},
        "pump_pi": PUMP_SPEC,
    }

    def __init__(self, obs):
        self._obs_value = obs

    def _obs(self):
        return self._obs_value


def _cached_pump_plant(zone=1):
    """Plant carrying the pump_pi config built from the identification dataset."""
    return {"UA": [1.0], "pump_pi": {"k": 1.0, "ti": 600.0, "ni": 0.1, "ymin": 0.0,
            "ymax": 1.0, "gain": 0.25, "nominal": 0.25, "zone": zone, "setpoint": 19.0},
            "pump_integral0": 0.1, "pump_setpoint0": 18.0}


def test_apply_pump_dynamics_refreshes_state_and_keeps_cached_zone():
    temp = [20.0, 18.5, 21.0, 22.0, 20.5, 17.0]
    obs = _pump_obs(temp, integral=0.7, setpoint=19.0, measurement=18.5, output=0.4)
    env = _PumpEnv(obs)
    plant = _cached_pump_plant(zone=1)
    out = rb._apply_pump_dynamics(plant, env)
    assert out is not plant
    assert out["pump_pi"]["zone"] == 1                    # cached zone kept
    assert out["pump_pi"]["k"] == pytest.approx(1.0)      # parameters refreshed
    assert out["pump_pi"]["setpoint"] == pytest.approx(19.0)
    assert out["pump_integral0"] == pytest.approx(0.7)    # refreshed from obs
    assert out["pump_setpoint0"] == pytest.approx(19.0)
    assert plant["pump_integral0"] == pytest.approx(0.1)  # input not mutated


def test_apply_pump_dynamics_does_not_raise_on_ambiguous_reset_obs():
    # At reset all controlled zone temperatures are identical: the measurement
    # matches every zone, no unique match exists, and the cached zone stands.
    temp = [19.0, 19.0, 19.0, 19.0, 19.0, 17.0]
    obs = _pump_obs(temp, integral=0.3, setpoint=19.0, measurement=19.0, error=0.0)
    env = _PumpEnv(obs)
    plant = _cached_pump_plant(zone=3)
    out = rb._apply_pump_dynamics(plant, env)
    assert out["pump_pi"]["zone"] == 3
    assert out["pump_integral0"] == pytest.approx(0.3)


def test_apply_pump_dynamics_rejects_contradictory_unique_match():
    # A unique match for a DIFFERENT zone than the cached one fails closed.
    temp = [20.0, 18.5, 21.0, 22.0, 20.5, 17.0]
    obs = _pump_obs(temp, measurement=18.5)   # unique match: controlled zone 1
    env = _PumpEnv(obs)
    plant = _cached_pump_plant(zone=2)
    with pytest.raises(ValueError, match="identified zone"):
        rb._apply_pump_dynamics(plant, env)


def test_apply_pump_dynamics_rejects_inconsistent_error_when_zone_unique():
    # Verified FMU fact: error = setpoint - measurement = 19.0 - 18.5 = 0.5 K.
    temp = [20.0, 18.5, 21.0, 22.0, 20.5, 17.0]
    obs = _pump_obs(temp, measurement=18.5, setpoint=19.0, error=0.9)
    env = _PumpEnv(obs)
    plant = _cached_pump_plant(zone=1)
    with pytest.raises(ValueError, match="inconsistent"):
        rb._apply_pump_dynamics(plant, env)


def test_apply_pump_dynamics_fails_closed_on_missing_or_nan_channels():
    obs = _pump_obs([20.0, 18.5, 21.0, 22.0, 20.5, 17.0], measurement=18.5)
    del obs["pump_pi_k"]
    with pytest.raises(ValueError, match="missing required channel"):
        rb._apply_pump_dynamics(_cached_pump_plant(), _PumpEnv(obs))
    obs = _pump_obs([20.0, 18.5, 21.0, 22.0, 20.5, 17.0], measurement=18.5)
    obs["pump_pi_ti"] = float("nan")
    with pytest.raises(ValueError, match="NaN/inf"):
        rb._apply_pump_dynamics(_cached_pump_plant(), _PumpEnv(obs))


def test_apply_pump_dynamics_no_fit_passthrough():
    # No-fit mode: the plant has no cached pump_pi; the endogenous model
    # requires identification, so the plant is returned unchanged even though
    # the env spec declares pump_pi (no raise on the degenerate observation).
    obs = _pump_obs([19.0, 19.0, 19.0, 19.0, 19.0, 17.0], measurement=19.0, error=0.0)
    env = _PumpEnv(obs)
    plant = {"UA": [1.0]}
    assert rb._apply_pump_dynamics(plant, env) is plant
    # Without a pump_pi spec at all the pass-through is unchanged as well.
    env2 = _PumpEnv(obs)
    env2.spec = {"zones": ["z"], "inputs": {}}
    assert rb._apply_pump_dynamics(plant, env2) is plant


def _pump_dataset(n=8, living_zone=1, ambiguous=False, no_match=False):
    """Fake identification dataset with pump-PI channels (issue #55).

    Controlled-zone Tz columns: zone 0 = 20.0, living zone = 18.0 + 0.1 k,
    zones 2-4 constant; an uncontrolled hall column follows.  The recorded
    pump measurement equals the living zone's interval-start temperature, and
    the interval-mean series equals Tz_interval's living column.
    """
    temps = np.array([[20.0, 18.0 + 0.1 * k, 21.0, 22.0, 20.5] for k in range(n)])
    if ambiguous:
        temps[:, 0] = temps[:, living_zone]      # two identical zone columns
    measurement = temps[:, living_zone].copy()
    if no_match:
        measurement = measurement + 5.0          # matches no controlled zone
    d = {
        "Tz": np.column_stack([temps, np.full(n, 17.0)]),
        "Tz_interval": np.column_stack([temps + 0.05, np.full(n, 17.05)]),
        "pump_measurement": measurement + 0.05,   # interval mean
        "pump_measurement_start": measurement,    # interval start
        "pump_setpoint": np.full(n, 19.0),
        "pump_setpoint_start": np.full(n, 19.0),
        "pump_integral_start": np.full(n, 0.3),
        "pump_pi_k": np.full(n, 1.0),
        "pump_pi_ti": np.full(n, 600.0),
        "pump_pi_ni": np.full(n, 0.1),
        "pump_pi_ymin": np.zeros(n),
        "pump_pi_ymax": np.ones(n),
        "pump_pi_gain": np.full(n, 0.25),
        "pump_nominal": np.full(n, 0.25),
    }
    return d


def test_pump_plant_from_data_builds_config_and_infers_zone_from_dataset():
    d = _pump_dataset(n=8, living_zone=1)
    plant = {"UA": [1.0], "marker": 7}
    out = rb._pump_plant_from_data(plant, d, n_controlled=5)
    assert out is not plant
    assert plant.get("pump_pi") is None          # input not mutated
    assert out["marker"] == 7
    assert out["pump_pi"] == {"k": 1.0, "ti": 600.0, "ni": 0.1, "ymin": 0.0, "ymax": 1.0,
                              "gain": 0.25, "nominal": 0.25, "zone": 1, "setpoint": 19.0}
    assert out["pump_setpoint0"] == pytest.approx(19.0)
    assert out["pump_integral0"] == pytest.approx(0.3)


def test_pump_plant_from_data_infers_zone_from_interval_means():
    # Without the interval-start series the mean-vs-Tz_interval pairing still
    # identifies the living zone exactly.
    d = _pump_dataset(n=8, living_zone=2)
    del d["pump_measurement_start"]
    out = rb._pump_plant_from_data({"UA": [1.0]}, d, n_controlled=5)
    assert out["pump_pi"]["zone"] == 2


def test_pump_plant_from_data_matches_mean_series_against_tz():
    # Constant temperatures: interval mean == interval start == Tz, so the
    # task-literal pairing (pump_measurement vs Tz) identifies the zone.
    n = 4
    temps = np.tile(np.array([18.5, 20.0, 21.0, 22.0, 20.5]), (n, 1))
    d = _pump_dataset(n=n, living_zone=0)
    d["Tz"] = np.column_stack([temps, np.full(n, 17.0)])
    d["Tz_interval"] = d["Tz"].copy()
    d["pump_measurement"] = temps[:, 0].copy()
    d["pump_measurement_start"] = temps[:, 0].copy()
    out = rb._pump_plant_from_data({"UA": [1.0]}, d, n_controlled=5)
    assert out["pump_pi"]["zone"] == 0


def test_pump_plant_from_data_rejects_ambiguous_zone():
    d = _pump_dataset(n=8, living_zone=1, ambiguous=True)
    with pytest.raises(ValueError, match="exactly one"):
        rb._pump_plant_from_data({"UA": [1.0]}, d, n_controlled=5)


def test_pump_plant_from_data_rejects_missing_zone_match():
    d = _pump_dataset(n=8, living_zone=1, no_match=True)
    with pytest.raises(ValueError, match="exactly one"):
        rb._pump_plant_from_data({"UA": [1.0]}, d, n_controlled=5)


def test_pump_plant_from_data_rejects_bad_parameter_series():
    d = _pump_dataset()
    d["pump_pi_ti"] = np.linspace(600.0, 700.0, len(d["Tz"]))   # not a constant
    with pytest.raises(ValueError, match="consistent constant"):
        rb._pump_plant_from_data({"UA": [1.0]}, d, n_controlled=5)
    d = _pump_dataset()
    del d["pump_pi_k"]
    with pytest.raises(ValueError, match="lacks the pump parameter series"):
        rb._pump_plant_from_data({"UA": [1.0]}, d, n_controlled=5)
    d = _pump_dataset()
    d["pump_pi_gain"] = np.full(len(d["Tz"]), np.nan)          # no finite values
    with pytest.raises(ValueError, match="no finite values"):
        rb._pump_plant_from_data({"UA": [1.0]}, d, n_controlled=5)


class _PumpIdentEnv:
    """Fake FMU env recording the multizone pump-PI channels on a 900 s grid.

    Channel values are deterministic functions of the step index k so the
    recorder's start/end/interval-mean semantics can be checked exactly.
    """

    spec = {
        "zones": ["bth", "liv", "ro1", "ro2", "ro3", "hal"],
        "uncontrolled_zones": [{"id": "hal", "controlled": False}],
        "inputs": {"setpoints": ["sp1", "sp2", "sp3", "sp4", "sp5"], "supply": "sup"},
        "pump_pi": PUMP_SPEC,
    }

    def __init__(self, with_pump=True):
        self.with_pump = with_pump
        if not with_pump:
            self.spec = {k: v for k, v in self.spec.items() if k != "pump_pi"}
        self.t = 0.0
        self.start = 0.0
        self.period_s = 0.0
        self.actions = []

    def reset(self, start_time, period_s):
        self.t = float(start_time)
        self.start = float(start_time)
        self.period_s = float(period_s)

    @staticmethod
    def _channels(k):
        measurement = 18.0 + 0.1 * k
        return {"pump_pi_integral": 10.0 + k, "pump_setpoint": 19.0,
                "pump_pi_measurement": measurement, "pump_pi_output": 0.4 + 0.1 * k,
                "pump_error": 19.0 - measurement, "pump_flow_actual": 0.1 + 0.01 * k,
                "pump_pi_input": 1.0 - 0.1 * k, "pump_pi_k": 1.0, "pump_pi_ti": 600.0,
                "pump_pi_ni": 0.1, "pump_pi_ymin": 0.0, "pump_pi_ymax": 1.0,
                "pump_pi_gain": 0.25, "pump_nominal": 0.25, "pump_pi_rise_time": 30.0,
                "pump_power": 100.0 + 10.0 * k, "pump_pi_emission_power": 50.0 + 5.0 * k}

    def _obs(self):
        k = int(round((self.t - self.start) / 900.0))
        channels = self._channels(k)
        obs = {"time": self.t,
               "temp": np.array([20.0, channels["pump_pi_measurement"], 21.0, 22.0, 20.5, 17.0]),
               "t_set": np.full(6, 21.0), "t_sup": 38.0,
               "qrad": np.zeros(6), "q_energy": 100.0,
               "water": np.array([]), "water_mass": np.array([]), "water_zone": np.array([])}
        if self.with_pump:
            obs.update(channels)
        return obs

    def step(self, action):
        self.actions.append(action)
        self.t += 900.0
        k = int(round((self.t - self.start) / 900.0))   # index after the step
        before = self._channels(k - 1)
        after = self._channels(k)
        interval = {"q_energy": 100.0, "source_heat": 90.0, "qrad": np.zeros(6),
                    "q_heat": np.zeros(6), "q_cool": np.zeros(6), "p_heat": 90.0,
                    "p_cool": 0.0, "p_hp": 0.0, "p_pump": 120.0, "dt_s": 900.0,
                    "temp": np.array([20.0, 18.0 + 0.1 * (k - 0.5), 21.0, 22.0, 20.5, 17.0])}
        if self.with_pump:
            # Trapezoidal interval means, like BoptestEnv._interval_observation.
            for key in before:
                interval[key] = 0.5 * (before[key] + after[key])
        obs = self._obs()
        obs["interval"] = interval
        terminated = self.t >= self.start + self.period_s - 1e-9
        return obs, 0.0, terminated, False, {}

    def close(self):
        pass


def _ident_weather(n=4):
    return [{"t_out": 5.0 + i, "solar": 100.0, "internal": [200.0]} for i in range(n)]


def test_run_identification_records_pump_pi_dataset_channels():
    env = _PumpIdentEnv()
    d = run_identification(env, _ident_weather(), 0.0, 2.0 / 96.0, 900.0, 6, (20.0,),
                           lumped=False, cooldown_h=0.0, n_controlled=5)
    n = len(d["T_o"])
    assert n == 2
    for key in PUMP_DATASET_KEYS:
        assert key in d, key
        assert np.asarray(d[key]).shape == (n,), key
    # start = observation before the step, end = observation after the step,
    # mean = 900 s interval average (trapezoidal mean of the endpoints).
    assert d["pump_integral_start"].tolist() == [10.0, 11.0]
    assert d["pump_integral_end"].tolist() == [11.0, 12.0]
    assert d["pump_integral"].tolist() == [10.5, 11.5]
    assert d["pump_setpoint_start"].tolist() == [19.0, 19.0]
    assert d["pump_setpoint_end"].tolist() == [19.0, 19.0]
    assert d["pump_setpoint"].tolist() == [19.0, 19.0]
    assert d["pump_measurement_start"].tolist() == pytest.approx([18.0, 18.1])
    assert d["pump_measurement_end"].tolist() == pytest.approx([18.1, 18.2])
    assert d["pump_measurement"].tolist() == pytest.approx([18.05, 18.15])
    assert d["pump_output_start"].tolist() == pytest.approx([0.4, 0.5])
    assert d["pump_output_end"].tolist() == pytest.approx([0.5, 0.6])
    assert d["pump_output"].tolist() == pytest.approx([0.45, 0.55])
    assert d["pump_error_start"].tolist() == pytest.approx([1.0, 0.9])
    assert d["pump_error_end"].tolist() == pytest.approx([0.9, 0.8])
    assert d["pump_error"].tolist() == pytest.approx([0.95, 0.85])
    assert d["pump_flow_actual_start"].tolist() == pytest.approx([0.1, 0.11])
    assert d["pump_flow_actual_end"].tolist() == pytest.approx([0.11, 0.12])
    assert d["pump_flow_actual"].tolist() == pytest.approx([0.105, 0.115])
    assert d["pump_pi_input_start"].tolist() == pytest.approx([1.0, 0.9])
    assert d["pump_pi_input_end"].tolist() == pytest.approx([0.9, 0.8])
    assert d["pump_pi_input"].tolist() == pytest.approx([0.95, 0.85])
    # Mean-only parameter/power series (interval means of the constants).
    assert d["pump_pi_k"].tolist() == [1.0, 1.0]
    assert d["pump_pi_ti"].tolist() == [600.0, 600.0]
    assert d["pump_pi_ni"].tolist() == [0.1, 0.1]
    assert d["pump_pi_ymin"].tolist() == [0.0, 0.0]
    assert d["pump_pi_ymax"].tolist() == [1.0, 1.0]
    assert d["pump_pi_gain"].tolist() == [0.25, 0.25]
    assert d["pump_nominal"].tolist() == [0.25, 0.25]
    assert d["pump_pi_rise_time"].tolist() == [30.0, 30.0]
    assert d["pump_power"].tolist() == [105.0, 115.0]
    assert d["pump_pi_emission_power"].tolist() == [52.5, 57.5]


def test_run_identification_pump_channels_nan_without_pump_pi_spec():
    env = _PumpIdentEnv(with_pump=False)
    d = run_identification(env, _ident_weather(), 0.0, 2.0 / 96.0, 900.0, 6, (20.0,),
                           lumped=False, cooldown_h=0.0, n_controlled=5)
    n = len(d["T_o"])
    assert n == 2
    # Same schema as pump cases, NaN-filled like the existing pi_* fallback.
    for key in PUMP_DATASET_KEYS:
        assert key in d, key
        assert np.asarray(d[key]).shape == (n,), key
        assert np.isnan(np.asarray(d[key], float)).all(), key


def _mpc_env(n_zones=1, with_pump=False, temps=None):
    """Fake FMU env for run_mpc; temps defaults to the living zone at 18.5 degC."""
    if temps is None:
        temps = [18.5] + [20.0 + i for i in range(1, n_zones)]

    class Env:
        def __init__(self):
            self.spec = {"zones": [f"z{i}" for i in range(n_zones)], "inputs": {
                "setpoints": [f"sp{i}" for i in range(n_zones)], "supply": "sup",
                "actuator": {"key": "pump", "kind": "continuous", "override": False}}}
            if with_pump:
                self.spec["pump_pi"] = PUMP_SPEC
            self.t = 0.0
            self.last_samples = []
            self.actions = []

        def reset(self, start_time, period_s):
            self.t = float(start_time)
            self.last_samples = []

        def _obs(self):
            return {"time": self.t, "temp": np.asarray(temps, float), "t_sup": 38.0,
                    "actuator": 0.5, "water": np.array([]), "water_mass": np.array([]),
                    "qrad": np.zeros(n_zones), "q_energy": 0.0,
                    "t_set": np.full(n_zones, 21.0),
                    "pump_pi_integral": 0.3, "pump_setpoint": 19.0,
                    "pump_pi_measurement": float(temps[0]), "pump_pi_output": 0.4,
                    "pump_error": 19.0 - float(temps[0]), "pump_flow_actual": 0.1,
                    "pump_pi_input": 1.0, "pump_pi_k": 1.0, "pump_pi_ti": 600.0,
                    "pump_pi_ni": 0.1, "pump_pi_ymin": 0.0, "pump_pi_ymax": 1.0,
                    "pump_pi_gain": 0.25, "pump_nominal": 0.25, "pump_pi_rise_time": 30.0,
                    "pump_power": 120.0, "pump_pi_emission_power": 60.0}

        def supply_limits(self):
            return (20.0, 50.0)

        def price_average(self, t, dt):
            return 0.3

        def price_at(self, t):
            return 0.3

        def step(self, action):
            self.actions.append(action)
            self.t += 900.0
            obs = self._obs()
            obs["interval"] = {"p_hp": 0.0, "p_pump": 0.0, "p_ele": 0.0,
                               "q_energy": 0.0, "q_heat": np.zeros(n_zones),
                               "q_cool": np.zeros(n_zones), "p_heat": 0.0,
                               "p_cool": 0.0, "price": 0.3, "dt_s": 900.0,
                               "pump_flow_actual": 0.1, "pump_pi_output": 0.4,
                               "pump_pi_integral": 0.3}
            return obs, 0.0, True, False, {}

        def kpis(self):
            return {}

        def close(self):
            pass

    return Env()


def _run_fake_mpc(monkeypatch, env, p, plant, schedule, n=20):
    weather = [{"t_out": 5.0, "solar": 0.0, "internal": [0.0], "Qv": 60.0,
                "t_set_cool": 24.0, "t_set_cool_raw": 24.0} for _ in range(n)]
    captured = {}

    def fake_optimise(sys_arg, p_arg, plant_arg, x0, d0, inp, sp, sup, ctx, *args, **kwargs):
        captured["inp"] = inp
        captured["ctx"] = ctx
        captured["plant"] = plant_arg
        n_h = len(sup)
        res = {"T": np.full((n_h + 1, mc.NX), 20.0),
               "Q": np.zeros((n_h, mc.NC)), "P": np.zeros(n_h),
               "Tw": np.full(n_h, 20.0)}
        return {"decisions": {"zoff": np.zeros(mc.NC)},
                "shift_blocks": np.zeros(1), "sup": np.full(n_h, 38.0),
                "actuator": np.ones(n_h), "res": res, "base_res": res,
                "terminal": 0.0}

    monkeypatch.setattr(rb.mc, "optimise", fake_optimise)
    monkeypatch.setattr(rb, "advance_bench_estimator", lambda *args, **kwargs: None)
    kpi, log, _opt = rb.run_mpc(env, weather, schedule, p, plant, 0.0, 1.0 / 96.0, 900.0,
                                horizon_h=1.0, tail_h=1.0)
    return captured, log


@pytest.mark.parametrize("with_pump", [True, False])
def test_run_mpc_pump_mode_suppresses_supply_derived_flow_proxy(monkeypatch, with_pump):
    p, plant = rb.build_house(2, False, None, [25.0, 25.0], 2005)
    if with_pump:
        # Simulate the post-identification state: main() builds pump_pi from
        # the dataset via _pump_plant_from_data before run_mpc is called.
        plant = dict(plant, pump_pi={"k": 1.0, "ti": 600.0, "ni": 0.1, "ymin": 0.0,
                                     "ymax": 1.0, "gain": 0.25, "nominal": 0.25,
                                     "zone": 0, "setpoint": 19.0},
                     pump_integral0=0.1, pump_setpoint0=18.0)
    n = 20
    # Zone 0 is the living room: its baseline schedule column is the pump
    # setpoint schedule (16 -> 19 degC); zone 1 stays at 21 degC.
    schedule = np.column_stack([np.linspace(16.0, 19.0, n), np.full(n, 21.0)])
    env = _mpc_env(n_zones=2, with_pump=with_pump)
    captured, log = _run_fake_mpc(monkeypatch, env, p, plant, schedule, n=n)
    if with_pump:
        # The endogenous pump PI owns the flow: no supply-derived binary proxy
        # may reach the optimiser context, and the plant carries the PI config.
        assert "actuator_off_supply" not in captured["ctx"]
        assert captured["plant"]["pump_pi"]["zone"] == 0
        assert captured["plant"]["pump_integral0"] == pytest.approx(0.3)  # refreshed
        # No actuator is emitted to the FMU either (non-override pump).
        assert "pump" not in env.actions[0]
        assert "actuator" not in env.actions[0]
        # Exogenous pump setpoint schedule on the sp_base/tail_sp rows.
        np.testing.assert_allclose(captured["inp"]["pump_setpoint"], schedule[:4, 0])
        np.testing.assert_allclose(captured["ctx"]["tail_inp"]["pump_setpoint"],
                                   schedule[4:8, 0])
        # Diagnostics: the pump channels are auditable in the MPC log.
        assert log[0]["pump_flow_actual"] == pytest.approx(0.1)
        assert log[0]["pump_pi_integral"] == pytest.approx(0.3)
        assert log[0]["pump_pi_output"] == pytest.approx(0.4)
    else:
        # Legacy behaviour is unchanged when the pump model is absent.
        assert captured["ctx"]["actuator_off_supply"] == 20.0
        assert captured["plant"].get("pump_pi") is None
        assert "pump_setpoint" not in captured["inp"]
        assert "pump_setpoint" not in captured["ctx"]["tail_inp"]


def test_run_mpc_does_not_raise_on_ambiguous_reset_obs_with_cached_zone(monkeypatch):
    # At reset both controlled zone temperatures are identical, so the pump
    # measurement matches every zone: no unique match exists and the cached
    # zone from the identification dataset must stand without raising.
    p, plant = rb.build_house(2, False, None, [25.0, 25.0], 2005)
    plant = dict(plant, pump_pi={"k": 1.0, "ti": 600.0, "ni": 0.1, "ymin": 0.0,
                                 "ymax": 1.0, "gain": 0.25, "nominal": 0.25,
                                 "zone": 1, "setpoint": 19.0},
                 pump_integral0=0.1, pump_setpoint0=18.0)
    n = 20
    schedule = np.column_stack([np.full(n, 21.0), np.linspace(16.0, 19.0, n)])
    env = _mpc_env(n_zones=2, with_pump=True, temps=[19.0, 19.0])
    captured, _log = _run_fake_mpc(monkeypatch, env, p, plant, schedule, n=n)
    assert captured["plant"]["pump_pi"]["zone"] == 1      # cached zone kept
    assert "actuator_off_supply" not in captured["ctx"]
    np.testing.assert_allclose(captured["inp"]["pump_setpoint"], schedule[:4, 1])


def test_make_first_mpc_action_pump_endogenous_suppresses_binary_actuator():
    forecast = {"control_lower": np.array([[20.0]]), "control_upper": np.array([[24.0]])}
    opt = {"sp": np.array([[21.0]]), "sup": np.array([38.0])}
    state = {"n_block": 1, "k": 0}
    # Pump model active: the supply-derived binary actuator must not be emitted.
    action_fn = rb.make_first_mpc_action(off_supply=20.0, pump_endogenous=True)
    action = action_fn(opt, forecast, state)
    assert "actuator" not in action
    # Legacy default unchanged: without the flag the binary proxy is emitted.
    legacy = rb.make_first_mpc_action(off_supply=20.0)
    action = legacy(opt, forecast, state)
    np.testing.assert_array_equal(action["actuator"], np.ones(1))


def _forecast_context(plant, **overrides):
    weather = [{"t_out": 5.0 + 0.01 * i, "solar": 100.0, "internal": [200.0],
                "Qv": 60.0, "t_set_cool": 24.0, "t_set_cool_raw": 24.0}
               for i in range(400)]
    # Living-zone baseline schedule column (the pump setpoint schedule).
    schedule = np.linspace(16.0, 19.0, 400).reshape(-1, 1)

    class _PriceEnv:
        def price_average(self, t, dt_s):
            return 0.25

    fc = {"weather": weather, "schedule": schedule, "env": _PriceEnv(),
          "start_ident": 0.0, "n_h": 8, "tail_n": 4, "control_substeps": 1,
          "supply_limits": (20.0, 50.0), "sp_model": schedule, "apply_all": False,
          "actuator_spec": None, "off_supply": 20.0, "explicit_actuator": False,
          "thermal_plan": False, "plant": plant}
    fc.update(overrides)
    return fc


def _capture_rollout(monkeypatch, fc, plant, state_plant=None, opt_extra=None):
    captured = {}

    def fake_rollout(p, plant_arg, data, starts, forecast_fn, action_fn, **kwargs):
        state = {"plant": dict(state_plant if state_plant is not None else plant_arg,
                               actuator0=1.0)}
        captured["forecast"] = forecast_fn(0, state, None)
        opt = {"sp": np.full((8, 1), 21.0), "sup": np.full(8, 40.0),
               "decisions": {"zoff": np.zeros(1)}}
        opt.update(opt_extra or {})
        captured["action"] = action_fn(opt, captured["forecast"],
                                       {"n_block": 1, "k": 0, "plant": state["plant"]})
        return {"valid": True, "errors": {}, "records": [], "validity_reasons": []}

    monkeypatch.setattr(rb.mc, "candidate_policy_rollout", fake_rollout)
    pv = rb.make_policy_validation_callback(fc)
    pv({}, plant, {"val": {}, "starts": [0], "val_start": 0})
    return captured


def test_policy_validation_forecast_suppresses_actuator_when_pump_active(monkeypatch):
    pump_plant = {"pump_pi": {"k": 1.0, "zone": 0}}
    fc = _forecast_context(plant=pump_plant)
    captured = _capture_rollout(monkeypatch, fc, pump_plant)
    # Neither a supply-derived proxy nor a measured future actuator array may
    # enter the forecast, and the action must not carry a binary actuator.
    assert "actuator_off_supply" not in captured["forecast"]
    assert "actuator" not in captured["forecast"]
    assert "tail_actuator" not in captured["forecast"]
    assert "actuator" not in captured["action"]
    # The exogenous pump setpoint schedule is provided for horizon and tail,
    # from the baseline schedule scan's living-zone column.
    np.testing.assert_allclose(captured["forecast"]["pump_setpoint"],
                               fc["sp_model"][:8, 0])
    np.testing.assert_allclose(captured["forecast"]["tail_pump_setpoint"],
                               fc["sp_model"][8:12, 0])
    np.testing.assert_allclose(captured["forecast"]["tail_inp"]["pump_setpoint"],
                               fc["sp_model"][8:12, 0])
    # The state-plant path alone also activates the suppression.
    fc2 = _forecast_context(plant={})
    captured2 = _capture_rollout(monkeypatch, fc2, pump_plant)
    assert "actuator_off_supply" not in captured2["forecast"]
    assert "actuator" not in captured2["action"]
    assert "pump_setpoint" in captured2["forecast"]


def test_policy_validation_forecast_drops_measured_actuator_when_pump_active(monkeypatch):
    pump_plant = {"pump_pi": {"k": 1.0, "zone": 0}}
    fc = _forecast_context(plant=pump_plant, explicit_actuator=True,
                           actuator_spec={"key": "pump", "kind": "continuous"})
    captured = _capture_rollout(monkeypatch, fc, pump_plant)
    # The measured initial actuator must not be broadcast as a future
    # trajectory while the endogenous pump model owns the flow; the exogenous
    # pump setpoint schedule is still provided.
    assert "actuator" not in captured["forecast"]
    assert "tail_actuator" not in captured["forecast"]
    assert "actuator_off_supply" not in captured["forecast"]
    assert "pump_setpoint" in captured["forecast"]
    assert "tail_pump_setpoint" in captured["forecast"]


def test_policy_validation_forecast_keeps_legacy_actuator_without_pump(monkeypatch):
    fc = _forecast_context(plant={}, explicit_actuator=True,
                           actuator_spec={"key": "pump", "kind": "continuous"})
    captured = _capture_rollout(monkeypatch, fc, {})
    # Legacy behaviour: the measured actuator base and the supply-derived
    # proxy are both present, and no pump setpoint keys appear, when no pump
    # model is active.
    assert captured["forecast"]["actuator_off_supply"] == 20.0
    assert captured["forecast"]["actuator"]["base"].tolist() == [1.0] * 8
    assert captured["forecast"]["tail_actuator"].tolist() == [1.0] * 4
    assert "actuator" in captured["action"]
    assert "pump_setpoint" not in captured["forecast"]
    assert "tail_pump_setpoint" not in captured["forecast"]
    assert "pump_setpoint" not in captured["forecast"]["tail_inp"]
