import json

import numpy as np
import pytest

from bench.boptest_kpi import (
    KpiResourceError,
    Series,
    compute_comfort,
    load_official_case,
)
from bench.boptest_kpi_accumulator import OfficialComfortAccumulator


def _resources(tmp_path, *, mapping=None, csv_text=None, config=None, categories=True):
    resources = tmp_path / "resources"
    resources.mkdir(parents=True)
    mapping = mapping or {"OperativeZoneTemperature[1]": ["room_y"]}
    (resources / "kpis.json").write_text(json.dumps(mapping), encoding="utf-8")
    if config is not None:
        (resources / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if categories:
        (resources / "categories.json").write_text(json.dumps({"setpoints": {
            "LowerSetp": {"Unit": "K"}, "UpperSetp": {"Unit": "K"}
        }}), encoding="utf-8")
    (resources / "setpoints.csv").write_text(csv_text or (
        "time,LowerSetp[1],UpperSetp[1]\n"
        "0,293.15,297.15\n"
        "3600,293.15,297.15\n"
        "7200,293.15,297.15\n"
    ), encoding="utf-8")
    return resources


def test_official_sources_include_hal_and_normalize_by_sources(tmp_path):
    resources = _resources(
        tmp_path,
        mapping={
            "AirZoneTemperature[1]": ["room_y"],
            "AirZoneTemperature[Hal]": ["hal_y"],
        },
        csv_text=(
            "time,LowerSetp[1],UpperSetp[1],LowerSetp[Hal],UpperSetp[Hal]\n"
            "0,293.15,297.15,292.15,305.15\n"
            "3600,293.15,297.15,292.15,305.15\n"
        ),
    )
    case = load_official_case(resources)
    assert case.signals == ("room_y", "hal_y")
    assert case.source_count == 2
    result = compute_comfort(
        case,
        {"room_y": [25.0, 25.0], "hal_y": [40.0, 40.0]},
        time_s=[0.0, 3600.0], signal_unit="degC",
        active_setpoints={"1": [20.0, 20.0]}, active_unit="degC",
    )
    # Room: 1 K over; Hal: 8 K over.  The official diagnostic divides by two
    # sources, while the legacy-scale gate Kh remains the unnormalised sum.
    assert result["kh_over"] == pytest.approx(9.0)
    assert result["kh_over_trapezoid"] == pytest.approx(9.0)
    assert result["tdis_tot"] == pytest.approx(4.5)
    assert result["kh_over_active"] == pytest.approx(2.0)
    assert result["active_sources"] == ["AirZoneTemperature[1]"]


def test_live_accumulator_covers_unflagged_initial_interval_and_fine_grid(tmp_path):
    case = load_official_case(_resources(tmp_path))
    acc = OfficialComfortAccumulator(case, signal_unit="degC")
    # The first sample is the initial boundary even without the optional flag.
    # Right endpoints [0,6,6] K over two hours give 12 Kh; fine trapezoids give
    # 3 + 6 = 9 Kh.  The two conventions must remain visibly distinct.
    acc.sample(0.0, {"room_y": 20.0})
    acc.sample(3600.0, {"room_y": 30.0}, control_endpoint=True)
    acc.sample(7200.0, {"room_y": 30.0}, control_endpoint=True)
    result = acc.kpis()
    assert result["kh_over"] == pytest.approx(12.0)
    assert result["kh_over_trapezoid"] == pytest.approx(9.0)
    assert result["tdis_tot"] == pytest.approx(9.0)


def test_prefix_accumulation_has_closed_form_gate_and_active_values(tmp_path):
    case = load_official_case(_resources(tmp_path))
    grid = [0.0, 60.0, 3600.0, 3660.0, 7200.0]
    control_grid = {0.0, 3600.0, 7200.0}
    acc = OfficialComfortAccumulator(case, signal_unit="degC")
    for i, t in enumerate(grid):
        acc.sample(
            t, {"room_y": 25.0}, active_setpoints={"1": 20.0},
            control_endpoint=t in control_grid,
        )
        result = acc.kpis()
        elapsed_h = t / 3600.0
        completed_h = max(
            (endpoint for endpoint in control_grid if 0.0 < endpoint <= t),
            default=0.0,
        ) / 3600.0
        assert result["sample_count"] == i + 1
        assert result["kh_over_trapezoid"] == pytest.approx(elapsed_h)
        assert result["kh_over"] == pytest.approx(completed_h)
        assert result["kh_over_active_trapezoid"] == pytest.approx(2.0 * elapsed_h)
        assert result["kh_over_active"] == pytest.approx(2.0 * completed_h)


def test_split_resources_merge_and_source_checkout_exclusions(tmp_path):
    resources = tmp_path / "models" / "Resources"
    resources.mkdir(parents=True)
    models = resources.parent
    (models / "kpis.json").write_text(json.dumps({
        "AirZoneTemperature[A]": ["a_y"], "AirZoneTemperature[B]": ["b_y"]
    }), encoding="utf-8")
    (models / "config.json").write_text(json.dumps({
        "resource_file_exclusion": ["ignored.csv"]
    }), encoding="utf-8")
    (resources / "zone_a.csv").write_text(
        "time,LowerSetp[A],UpperSetp[A]\n0,293.15,297.15\n1000,303.15,307.15\n",
        encoding="utf-8",
    )
    (resources / "zone_b.csv").write_text(
        "time,LowerSetp[B],UpperSetp[B]\n0,293.15,297.15\n500,293.15,297.15\n1000,293.15,297.15\n",
        encoding="utf-8",
    )
    (resources / "ignored.csv").write_text(
        "time,LowerSetp[A],UpperSetp[A]\n0,280.15,285.15\n1000,280.15,285.15\n",
        encoding="utf-8",
    )
    case = load_official_case(resources)
    assert case.lower_c["A"].tolist() == pytest.approx([20.0, 20.0, 30.0])
    assert case.lower_c["B"].tolist() == pytest.approx([20.0, 20.0, 20.0])
    assert len(case.setpoints_paths) == 2


def test_explicit_degc_unit_is_validated_and_honored(tmp_path):
    resources = _resources(
        tmp_path,
        csv_text="time,LowerSetp[1],UpperSetp[1]\n0,20,24\n3600,20,24\n",
        categories=False,
    )
    case = load_official_case(resources, setpoint_unit="degC")
    assert case.setpoint_unit == "degC"
    assert case.lower_c["1"].tolist() == pytest.approx([20.0, 20.0])
    with pytest.raises(KpiResourceError, match="unknown temperature unit"):
        load_official_case(resources, setpoint_unit="guess")


def _year_resources(tmp_path):
    return _resources(
        tmp_path,
        csv_text=(
            "time,LowerSetp[1],UpperSetp[1]\n"
            "0,283.15,288.15\n"
            "500,293.15,298.15\n"
            "1000,303.15,308.15\n"
        ),
    )


def test_year_wrap_default_fail_and_explicit_live_clamp(tmp_path):
    case = load_official_case(_year_resources(tmp_path))
    lower, _ = case.sample_setpoints(
        "1", [500.0, 1000.0, 1500.0], wrap_year=True, year_s=1000.0
    )
    assert lower.tolist() == pytest.approx([20.0, 30.0, 20.0])
    acc = OfficialComfortAccumulator(
        case, signal_unit="degC", wrap_year=True, year_s=1000.0
    )
    acc.sample(500.0, {"room_y": 20.0}, control_endpoint=True)
    with pytest.raises(KpiResourceError, match="outside setpoint resource range"):
        acc.sample(2500.0, {"room_y": 20.0})

    clamped = OfficialComfortAccumulator(
        case, signal_unit="degC", wrap_year=True, year_s=1000.0,
        allow_extrapolate=True,
    )
    clamped.sample(500.0, {"room_y": 20.0}, control_endpoint=True)
    clamped.sample(2500.0, {"room_y": 20.0}, control_endpoint=True)
    result = clamped.kpis()
    assert result["kh_under"] == pytest.approx(10.0 * 2000.0 / 3600.0)
    assert result["kh_under_trapezoid"] == pytest.approx(5.0 * 2000.0 / 3600.0)
    assert result["allow_extrapolate"] is True


def test_official_derived_key_collision_and_missing_signal_fail_closed(tmp_path):
    resources = _resources(
        tmp_path,
        mapping={"AirZoneTemperature[1]": ["a1", "a2"]},
    )
    with pytest.raises(KpiResourceError, match="derived-key collision"):
        load_official_case(resources)

    case = load_official_case(_resources(tmp_path / "other"))
    with pytest.raises(KpiResourceError, match="missing official temperature signal"):
        compute_comfort(case, {}, time_s=[0.0, 3600.0])
