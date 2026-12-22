"""Cross-check the bench KPI module against the actual BOPTEST calculator."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from bench.boptest_kpi import Series, compute_comfort, load_official_case


OFFICIAL_CHECKOUT = Path(os.environ.get("BOPTEST_OFFICIAL_CHECKOUT", ""))
OFFICIAL_KPI = OFFICIAL_CHECKOUT / "kpis" / "kpi_calculator.py"


class _DataManager:
    """Small independent forward-fill resource reader for the official call."""

    def __init__(self, times, lower, upper):
        self.times = np.asarray(times, float)
        self.lower = lower
        self.upper = upper

    @staticmethod
    def _fill(index, xp, fp):
        indices = np.searchsorted(xp, index, side="right") - 1
        indices = np.clip(indices, 0, len(xp) - 1)
        return fp[indices]

    def get_data(self, *, index, variables):
        index = np.asarray(index, float)
        result = {}
        for variable in variables:
            zone = variable.split("[", 1)[1][:-1]
            if variable.startswith("LowerSetp["):
                result[variable] = self._fill(index, self.times, self.lower[zone])
            elif variable.startswith("UpperSetp["):
                result[variable] = self._fill(index, self.times, self.upper[zone])
            else:
                raise AssertionError(variable)
        return result


def _resources(tmp_path):
    resources = tmp_path / "resources"
    resources.mkdir()
    mapping = {
        "AirZoneTemperature[A]": ["a1_y", "a2_y"],
        "OperativeZoneTemperature[B]": ["b1_y"],
    }
    (resources / "kpis.json").write_text(json.dumps(mapping), encoding="utf-8")
    (resources / "categories.json").write_text(json.dumps({"setpoints": {
        "LowerSetp": {"Unit": "K"}, "UpperSetp": {"Unit": "K"}
    }}), encoding="utf-8")
    # Independent raw resource values, in K, with a setpoint change at 600 s.
    (resources / "setpoints.csv").write_text(
        "time,LowerSetp[A],UpperSetp[A],LowerSetp[B],UpperSetp[B]\n"
        "0,293.15,297.15,292.15,305.15\n"
        "600,294.15,298.15,292.15,305.15\n"
        "1200,295.15,299.15,293.15,306.15\n"
        "1800,295.15,299.15,293.15,306.15\n",
        encoding="utf-8",
    )
    return resources, mapping


def _load_official_calculator(monkeypatch):
    # The official module imports pandas for other KPI methods, but the thermal
    # discomfort method itself only needs numpy and the fake case below.  The
    # test environment intentionally does not install pandas.
    monkeypatch.setitem(sys.modules, "pandas", types.ModuleType("pandas"))
    spec = importlib.util.spec_from_file_location("issue55_official_kpi_calculator", OFFICIAL_KPI)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KPI_Calculator


def test_actual_official_calculator_matches_whole_window(tmp_path, monkeypatch):
    if not os.environ.get("BOPTEST_OFFICIAL_CHECKOUT") or not OFFICIAL_KPI.is_file():
        pytest.skip("set BOPTEST_OFFICIAL_CHECKOUT to run the official calculator cross-check")
    resources, mapping = _resources(tmp_path)
    case = load_official_case(resources)
    grid = np.array([0.0, 60.0, 600.0, 601.0, 1200.0, 1800.0])
    temperatures_c = {
        "a1_y": np.array([20.0, 25.0, 22.0, 30.0, 24.0, 26.0]),
        "a2_y": np.array([19.0, 23.0, 25.0, 27.0, 28.0, 29.0]),
        "b1_y": np.array([20.0, 24.0, 30.0, 32.0, 34.0, 35.0]),
    }
    signals = {
        signal: Series(grid, values + 273.15, unit="K")
        for signal, values in temperatures_c.items()
    }
    prototype = compute_comfort(case, signals, time_s=grid, signal_unit="K")

    lower = {
        "A": np.array([293.15, 294.15, 295.15, 295.15]),
        "B": np.array([292.15, 292.15, 293.15, 293.15]),
    }
    upper = {
        "A": np.array([297.15, 298.15, 299.15, 299.15]),
        "B": np.array([305.15, 305.15, 306.15, 306.15]),
    }
    resource_times = np.array([0.0, 600.0, 1200.0, 1800.0])
    y_store = {"time": grid.tolist()}
    y_store.update({signal: (values + 273.15).tolist() for signal, values in temperatures_c.items()})
    fake_case = types.SimpleNamespace(
        kpi_json=mapping,
        data_manager=_DataManager(resource_times, lower, upper),
        y_store=y_store,
        initial_time=0.0,
    )
    calculator_type = _load_official_calculator(monkeypatch)
    calculator = calculator_type(fake_case)
    official_total = calculator.get_thermal_discomfort()

    # One whole-window official call is the mathematical reference.  Live
    # prefixes are checked independently with closed-form expectations in the
    # accumulator tests; this test does not claim compatibility with repeated
    # stateful calls to the reference calculator.
    assert prototype["tdis_tot"] == pytest.approx(official_total, rel=1e-12, abs=1e-12)
    assert prototype["source_count"] == 2
    assert len(prototype["contributions"]) == 3
