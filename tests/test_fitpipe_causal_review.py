"""FMU-free tests for production fitpipe split and validation causality."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from moprecont import fitpipe  # noqa: E402


def _data(n=384, end_state=False):
    rows = np.arange(n, dtype=float)
    d = {"T_o": rows + 5.0, "Tz": np.column_stack([rows + 20.0]),
         "sp": np.column_stack([rows + 21.0]), "Qhp": np.full(n, 1000.0),
         "Qv": np.full(n, 60.0), "grid": (rows * 900.0).tolist(),
         "S": np.zeros(n), "solcast": np.full(n, 100.0),
         "master_T": np.full(n, 20.0), "master_sp": np.full(n, 21.0),
         "master_on": np.ones(n), "heat_source": "thermal"}
    if end_state:
        d["Tz_end"] = np.column_stack([rows + 20.5])
    return d


def test_fitpipe_split_is_disjoint_and_state_only_at_explicit_end():
    train, val = fitpipe._split(_data())
    assert len(train["T_o"]) == 192
    assert len(val["T_o"]) == 192
    assert train["T_o"][-1] == 191.0 + 5.0
    assert val["T_o"][0] == 192.0 + 5.0
    assert isinstance(train["grid"], np.ndarray)

    train, val = fitpipe._split(_data(end_state=True))
    assert len(val["T_o"]) == 193
    assert np.isnan(val["sp"][-1, 0])
    assert val["Tz"][-1, 0] == 383.0 + 20.5


class _FakeMC:
    NC = 1
    RHO_C = 1.2
    THERMOSTAT_OFFSET = 0.15

    def __init__(self):
        self.solar_lengths = []
        self.master_lengths = []

    def fit_plant(self, data, plant):
        return dict(plant), {}

    def thermostat_offsets(self, data):
        return [0.0], 1

    def fit_solar_ratio(self, grid, sol, pv):
        self.solar_lengths.append(len(grid))
        return {"ratio": float(np.mean(pv)), "hourly": [float(np.mean(pv))] * 24,
                "n": len(pv)}

    def gating_curve(self, x, on):
        self.master_lengths.append(len(on))
        return None

    def measured_emitter_heat(self, plant, data):
        return np.zeros((len(data["T_o"]), 1))

    def estimate_tau(self, *args):
        return None

    def model_h(self, p):
        return 100.0

    def fit_building(self, data, p_init=None, **kwargs):
        return dict(p_init, _name="new"), {"rmse_all": 1.0, "unc": {}}

    def calibrate_emitters(self, p, plant, data):
        return plant, {}

    def score(self, p, data, **kwargs):
        return {"rmse_all": 1.0}

    def make_segments(self, *args):
        return np.array([0])

    def closed_loop_score_sim(self, *args):
        return 1.0


def test_fitpipe_run_uses_train_for_fan_master_and_solar(monkeypatch):
    fan_lengths = []
    monkeypatch.setattr(fitpipe, "fit_fan_curve",
                        lambda data: fan_lengths.append(len(data["T_o"])) or {"a": 1.0})
    mc = _FakeMC()
    first = _data()
    second = _data()
    # Only validation rows differ; all fitted parameters must be identical.
    second["solcast"][-192:] = 9000.0
    second["master_on"][-192:] = 0.0
    common = dict(p_old={"_name": "old"}, plant_old={"UA": [50.0]}, caps={}, cfg={},
                  state={"fitted": True, "mismatch": 0})
    out1 = fitpipe.run(mc, first, **common)
    out2 = fitpipe.run(mc, second, **common)
    assert out1["ok"] and out2["ok"]
    assert fan_lengths == [192, 192]
    assert mc.solar_lengths == [192, 192]
    assert mc.master_lengths == [192, 192]
    assert out1["pinfo"]["sol_ratio"] == out2["pinfo"]["sol_ratio"]


def test_new_and_old_validation_use_identical_target_heat(monkeypatch):
    monkeypatch.setattr(fitpipe, "fit_fan_curve", lambda data: None)
    seen = []

    class TargetMC(_FakeMC):
        def score(self, p, data, **kwargs):
            seen.append(("open", p.get("_name"), np.asarray(data["Qrad"]).copy()))
            return {"rmse_all": 1.0}

        def closed_loop_score_sim(self, p, plant, data, starts):
            seen.append(("closed", p.get("_name"), np.asarray(data["Qrad"]).copy()))
            return 1.0

    data = _data()
    data["Qrad"] = np.arange(len(data["T_o"]), dtype=float)[:, None]
    out = fitpipe.run(TargetMC(), data, p_old={"_name": "old"}, plant_old={"UA": [50.0]},
                      caps={}, cfg={}, state={"fitted": True, "mismatch": 0})
    assert out["ok"]
    assert len(seen) == 4
    reference = seen[0][2]
    assert all(np.array_equal(item[2], reference) for item in seen)


def test_training_caps_use_training_coverage_not_validation():
    caps = fitpipe._training_caps({"hp_thermal": True, "hp_electric": True},
                                  {"Qhp": np.zeros(20), "Pel": np.ones(20)})
    assert caps["hp_thermal"] is False
    assert caps["hp_electric"] is True


def test_plant_json_rejects_unsupported_mixed_storage_topology():
    encoded = fitpipe.plant_to_json({"water_topology": {"supported_single_tank": False},
                                     "storage_c": 1000.0})
    assert encoded["water_topology"]["supported_single_tank"] is False
    assert fitpipe.plant_from_json(encoded, {}, 1) is None
    valid = fitpipe.plant_to_json({"water_topology": {"supported_single_tank": True},
                                   "storage_c": 1000.0})
    assert fitpipe.plant_from_json(valid, {}, 1)["storage_c"] == 1000.0
