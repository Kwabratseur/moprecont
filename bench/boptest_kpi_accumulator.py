"""Incremental live accumulation of the official BOPTEST comfort KPI.

The accumulator deliberately keeps two different integration grids:

* fine FMU samples -> trapezoidal, source-normalized official diagnostics;
* control-interval right endpoints -> the legacy-scale gate Kh values.

It never changes the bench's legacy schedule reward.  All official signals and
zones must be supplied; missing signals or changing active-source coverage fail
closed instead of silently reducing the KPI.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .boptest_kpi import (
    DEFAULT_YEAR_S,
    OfficialCase,
    KpiResourceError,
    _canonical_unit,
    _float_vector,
    _to_celsius,
)


class OfficialComfortAccumulator:
    """Accumulate official comfort KPIs from scalar FMU samples.

    ``sample`` must be called for the initial boundary and then for every fine
    FMU sample.  Pass ``control_endpoint=True`` at each control-interval right
    endpoint (including the initial boundary).  The first supplied sample is
    always the initial boundary, even if its flag is omitted; it initializes
    the trajectories and contributes no integral.  Out-of-range resource queries
    fail closed unless ``allow_extrapolate=True`` is explicitly supplied for
    the reference endpoint-clamp behavior.
    """

    def __init__(
        self,
        case: OfficialCase,
        *,
        signal_unit: str = "K",
        active_unit: str | None = None,
        setpoint_interpolation: str = "forward_fill",
        wrap_year: bool = False,
        year_s: float = DEFAULT_YEAR_S,
        allow_extrapolate: bool = False,
    ) -> None:
        self.case = case
        self.signal_unit = _canonical_unit(signal_unit)
        self.active_unit = _canonical_unit(active_unit or signal_unit)
        if setpoint_interpolation not in {"forward_fill", "linear"}:
            raise KpiResourceError(
                f"unknown setpoint interpolation {setpoint_interpolation!r}"
            )
        if not math.isfinite(float(year_s)) or float(year_s) <= 0.0:
            raise KpiResourceError("year_s must be positive and finite")
        self.setpoint_interpolation = setpoint_interpolation
        self.wrap_year = bool(wrap_year)
        self.year_s = float(year_s)
        # Default is fail-closed.  The reference endpoint clamp is available
        # only as an explicit option, never as a silent fallback.
        self.allow_extrapolate = bool(allow_extrapolate)
        self._source_by_signal = {
            signal: source
            for source in case.sources
            for signal in source.signals
        }
        self.reset()

    def reset(self) -> None:
        self._fine_time = None
        self._control_time = None
        self._fine_values = None
        self._control_values = None
        self._fine_active = None
        self._control_active = None
        self._active_coverage = None
        self._year_start = None
        self._time_start = None
        self._time_end = None
        self._sample_count = 0
        self._sums = {
            "gate_under": 0.0,
            "gate_over": 0.0,
            "fine_under": 0.0,
            "fine_over": 0.0,
            "active_gate_under": 0.0,
            "active_gate_over": 0.0,
            "active_fine_under": 0.0,
            "active_fine_over": 0.0,
        }
        self._contributions = {
            signal: {
                "source": self._source_by_signal[signal].name,
                "zone_id": self._source_by_signal[signal].zone_id,
                "signal": signal,
                "under_endpoint": 0.0,
                "over_endpoint": 0.0,
                "under_trapezoid": 0.0,
                "over_trapezoid": 0.0,
            }
            for signal in self.case.signals
        }
        self._active_contributions = {}

    @staticmethod
    def _scalar(value, label: str) -> float:
        array = _float_vector(value, label)
        if array.size != 1:
            raise KpiResourceError(f"{label} must be a scalar sample")
        return float(array[0])

    def _temperatures_c(self, temperatures: Mapping, time_s: float) -> dict[str, float]:
        if not isinstance(temperatures, Mapping):
            raise KpiResourceError("temperatures must be keyed by official signal name")
        result = {}
        for signal in self.case.signals:
            if signal not in temperatures:
                raise KpiResourceError(
                    f"missing official temperature signal {signal!r} at {time_s:g} s"
                )
            value = self._scalar(temperatures[signal], f"temperature[{signal}]")
            result[signal] = float(
                _to_celsius(np.asarray([value]), self.signal_unit)[0]
            )
        return result

    def _active_c(self, active_setpoints: Mapping | None) -> dict[str, float]:
        if active_setpoints is None:
            return {}
        if not isinstance(active_setpoints, Mapping):
            raise KpiResourceError("active_setpoints must be keyed by official zone id")
        known = set(self.case.zone_ids)
        unknown = set(active_setpoints) - known
        if unknown:
            raise KpiResourceError(
                f"active setpoints contain unknown official zones: {sorted(unknown)}"
            )
        result = {}
        for zone, value in active_setpoints.items():
            scalar = self._scalar(value, f"active setpoint[{zone}]")
            result[zone] = float(
                _to_celsius(np.asarray([scalar]), self.active_unit)[0]
            )
        return result

    def _bands(self, zone: str, time_s: float, year_start: float | None) -> tuple[float, float]:
        lower, upper = self.case.sample_setpoints(
            zone,
            [time_s],
            interpolation=self.setpoint_interpolation,
            allow_extrapolate=self.allow_extrapolate,
            wrap_year=self.wrap_year,
            year_s=self.year_s,
            # A live window has one fixed year origin.  This is important at
            # the exact year boundary, where per-sample modulo would choose the
            # first row instead of the official last row.
            year_start=year_start,
        )
        return float(lower[0]), float(upper[0])

    def _current_values(
        self,
        time_s: float,
        temperatures: Mapping[str, float],
        active: Mapping[str, float],
        year_start: float | None,
    ) -> tuple[dict[str, tuple[float, float]], dict[tuple[str, str], tuple[float, float]]]:
        values = {}
        active_values = {}
        for source in self.case.sources:
            lower, upper = self._bands(source.zone_id, time_s, year_start)
            active_lower = active_upper = None
            if source.zone_id in active:
                setpoint = active[source.zone_id]
                active_lower, active_upper = setpoint - 1.0, setpoint + 3.0
            for signal in source.signals:
                temperature = temperatures[signal]
                values[signal] = (
                    max(lower - temperature, 0.0),
                    max(temperature - upper, 0.0),
                )
                if active_lower is not None:
                    active_values[(source.name, signal)] = (
                        max(active_lower - temperature, 0.0),
                        max(temperature - active_upper, 0.0),
                    )
        return values, active_values

    @staticmethod
    def _coverage(active_values: Mapping) -> frozenset:
        return frozenset(active_values)

    def sample(
        self,
        time_s: float,
        temperatures: Mapping,
        *,
        active_setpoints: Mapping | None = None,
        control_endpoint: bool = False,
    ) -> dict:
        """Add one scalar sample and return the current KPI summary."""
        time_s = self._scalar(time_s, "time_s")
        first_sample = self._fine_time is None
        if not first_sample and time_s <= self._fine_time:
            raise KpiResourceError(
                f"sample time must be strictly increasing: {time_s:g} <= {self._fine_time:g}"
            )
        # Do not mutate the window state until every input has validated.  A
        # failed first sample must be retryable without a stale time origin.
        year_start = self._year_start
        if first_sample and self.wrap_year:
            # Match Data_Manager.get_data: the year origin is determined by
            # the first index of the whole requested window, not by each
            # individual sample.
            year_start = math.floor(time_s / self.year_s) * self.year_s

        temps = self._temperatures_c(temperatures, time_s)
        active = self._active_c(active_setpoints)
        values, active_values = self._current_values(time_s, temps, active, year_start)
        coverage = self._coverage(active_values)
        if first_sample:
            self._time_start = time_s
            self._year_start = year_start
        if self._active_coverage is None:
            self._active_coverage = coverage
        elif coverage != self._active_coverage:
            raise KpiResourceError(
                "active official source coverage changed during the KPI window; "
                "provide a fixed set of active zones"
            )

        if self._fine_values is not None:
            dt = time_s - self._fine_time
            for signal, (under, over) in values.items():
                previous_under, previous_over = self._fine_values[signal]
                item = self._contributions[signal]
                item["under_trapezoid"] += 0.5 * (previous_under + under) * dt / 3600.0
                item["over_trapezoid"] += 0.5 * (previous_over + over) * dt / 3600.0
                self._sums["fine_under"] += 0.5 * (previous_under + under) * dt / 3600.0
                self._sums["fine_over"] += 0.5 * (previous_over + over) * dt / 3600.0
            for key, (under, over) in active_values.items():
                if key not in self._active_contributions:
                    source_name, signal = key
                    self._active_contributions[key] = {
                        "source": source_name,
                        "signal": signal,
                        "under_endpoint": 0.0,
                        "over_endpoint": 0.0,
                        "under_trapezoid": 0.0,
                        "over_trapezoid": 0.0,
                    }
                previous_under, previous_over = self._fine_active[key]
                item = self._active_contributions[key]
                item["under_trapezoid"] += 0.5 * (previous_under + under) * dt / 3600.0
                item["over_trapezoid"] += 0.5 * (previous_over + over) * dt / 3600.0
                self._sums["active_fine_under"] += 0.5 * (previous_under + under) * dt / 3600.0
                self._sums["active_fine_over"] += 0.5 * (previous_over + over) * dt / 3600.0

        if self._control_values is None:
            # The first supplied sample is the initial boundary by contract,
            # even if the caller forgot to flag it as a control endpoint.
            # Initializing here prevents a silent loss of the first interval.
            self._control_time = time_s
            self._control_values = values
            self._control_active = active_values
        elif control_endpoint:
            dt = time_s - self._control_time
            if dt <= 0.0:
                raise KpiResourceError("control endpoint time must increase")
            for signal, (under, over) in values.items():
                item = self._contributions[signal]
                item["under_endpoint"] += under * dt / 3600.0
                item["over_endpoint"] += over * dt / 3600.0
                self._sums["gate_under"] += under * dt / 3600.0
                self._sums["gate_over"] += over * dt / 3600.0
            for key, (under, over) in active_values.items():
                item = self._active_contributions[key]
                item["under_endpoint"] += under * dt / 3600.0
                item["over_endpoint"] += over * dt / 3600.0
                self._sums["active_gate_under"] += under * dt / 3600.0
                self._sums["active_gate_over"] += over * dt / 3600.0
            self._control_time = time_s
            self._control_values = values
            self._control_active = active_values

        self._fine_time = time_s
        self._fine_values = values
        self._fine_active = active_values
        self._time_end = time_s
        self._sample_count += 1
        return self.kpis()

    def kpis(self) -> dict:
        """Return a JSON-safe summary with explicit integration conventions."""
        denominator = self.case.source_count
        result = {
            # Gate-facing values: official bands/sources, right endpoints,
            # unnormalised signal sum.  These are deliberately not tdis_tot.
            "kh_under": self._sums["gate_under"],
            "kh_over": self._sums["gate_over"],
            "kh_under_endpoint": self._sums["gate_under"],
            "kh_over_endpoint": self._sums["gate_over"],
            "kh_under_trapezoid": self._sums["fine_under"],
            "kh_over_trapezoid": self._sums["fine_over"],
            "tdis_under": self._sums["fine_under"] / denominator,
            "tdis_over": self._sums["fine_over"] / denominator,
            "tdis_tot": (self._sums["fine_under"] + self._sums["fine_over"]) / denominator,
            "source_count": denominator,
            "sources": [source.name for source in self.case.sources],
            "signals": list(self.case.signals),
            "contributions": [dict(self._contributions[s]) for s in self.case.signals],
            "gate_integration": "endpoint",
            "active_integration": "endpoint",
            "signal_unit": self.signal_unit,
            "active_unit": self.active_unit,
            "setpoint_interpolation": self.setpoint_interpolation,
            "time_start_s": self._time_start,
            "time_end_s": self._time_end,
            "sample_count": self._sample_count,
            "wrap_year": self.wrap_year,
            "allow_extrapolate": self.allow_extrapolate,
            "year_start_s": self._year_start,
        }
        if self._active_coverage:
            result.update({
                "kh_under_active": self._sums["active_gate_under"],
                "kh_over_active": self._sums["active_gate_over"],
                "kh_under_active_trapezoid": self._sums["active_fine_under"],
                "kh_over_active_trapezoid": self._sums["active_fine_over"],
                "active_sources": sorted({key[0] for key in self._active_coverage}),
                "active_contributions": [dict(self._active_contributions[k]) for k in sorted(self._active_contributions)],
            })
        else:
            result.update({
                "kh_under_active": None,
                "kh_over_active": None,
                "kh_under_active_trapezoid": None,
                "kh_over_active_trapezoid": None,
                "active_sources": [],
                "active_contributions": [],
            })
        return result


__all__ = ["OfficialComfortAccumulator"]
