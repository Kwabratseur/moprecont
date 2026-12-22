"""Official BOPTEST resource loading and thermal-comfort KPI calculation.

The resource loader intentionally uses the official ``resources/kpis.json``
mapping instead of guessing names from the bench's ``TESTCASES`` dictionary.
The bench uses this module without instantiating an FMU in it.

Two integration conventions are kept visible on purpose:

* ``endpoint`` is the current bench's right-endpoint control-interval convention.
* ``trapezoid`` is the convention in BOPTEST ``kpis/kpi_calculator.py``.

The default gate-facing ``kh_under``/``kh_over`` values use endpoint integration
and an unnormalised zone/signal sum.  ``tdis_tot`` is always the official
unnormalised-integral sum divided by the number of official temperature
*sources*, using trapezoidal integration.  See README.md for the compatibility
rationale.
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

KELVIN_TO_CELSIUS = 273.15
SECONDS_PER_HOUR = 3600.0
DEFAULT_YEAR_S = 31536000.0
TEMPERATURE_SOURCE_PREFIXES = ("AirZoneTemperature", "OperativeZoneTemperature")
_SOURCE_RE = re.compile(r"^(AirZoneTemperature|OperativeZoneTemperature)\[([^\[\]]+)\]$")


class KpiResourceError(ValueError):
    """Raised when official KPI inputs are missing or ambiguous."""


def _canonical_unit(unit: str) -> str:
    if not isinstance(unit, str):
        raise KpiResourceError(f"temperature unit must be a string, got {unit!r}")
    normalized = unit.strip().lower()
    if normalized in {"k", "kelvin"}:
        return "K"
    if normalized in {"c", "degc", "celsius", "°c"}:
        return "degC"
    raise KpiResourceError(
        f"unknown temperature unit {unit!r}; use explicit 'K' or 'degC', not auto-detection"
    )


def _to_celsius(values: np.ndarray, unit: str) -> np.ndarray:
    unit = _canonical_unit(unit)
    return values - KELVIN_TO_CELSIUS if unit == "K" else values.copy()


def _float_vector(values, label: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise KpiResourceError(f"{label} is not a numeric vector") from exc
    if array.ndim == 0:
        # Accept a bare scalar as a single-sample vector.  The live
        # accumulator samples scalar FMU outputs one at a time through this
        # helper; multi-dimensional input is still rejected below.
        array = array.reshape(1)
    if array.ndim != 1:
        raise KpiResourceError(f"{label} must be one-dimensional, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise KpiResourceError(f"{label} contains NaN or infinity")
    return array


def _time_vector(values, label: str, *, minimum: int = 1) -> np.ndarray:
    array = _float_vector(values, label)
    if array.size < minimum:
        raise KpiResourceError(f"{label} needs at least {minimum} samples")
    if array.size > 1 and not np.all(np.diff(array) > 0.0):
        raise KpiResourceError(f"{label} must be strictly increasing in seconds")
    return array


def _same_time(left: np.ndarray, right: np.ndarray) -> bool:
    return left.shape == right.shape and bool(np.allclose(left, right, rtol=0.0, atol=1e-9))


@dataclass(frozen=True)
class Series:
    """A named signal sampled on a time grid expressed in seconds.

    ``unit`` is explicit because FMU temperatures are normally K while the
    current bench observations are already degC.  No unit inference is done.
    """

    time_s: Sequence[float]
    values: Sequence[float]
    unit: str = "K"

    def __post_init__(self) -> None:
        time = _time_vector(self.time_s, "Series.time_s")
        values = _float_vector(self.values, "Series.values")
        if time.size != values.size:
            raise KpiResourceError(
                f"Series time/value length mismatch: {time.size} != {values.size}"
            )
        object.__setattr__(self, "time_s", time)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "unit", _canonical_unit(self.unit))


@dataclass(frozen=True)
class TemperatureSource:
    """One official temperature source and its exact FMU signal names."""

    name: str
    zone_id: str
    signals: tuple[str, ...]


@dataclass(frozen=True)
class OfficialCase:
    """Validated official KPI metadata and setpoint trajectories."""

    testcase: str
    resources_dir: str
    kpis_path: str
    setpoints_paths: tuple[str, ...]
    sources: tuple[TemperatureSource, ...]
    time_s: np.ndarray
    lower_c: Mapping[str, np.ndarray]
    upper_c: Mapping[str, np.ndarray]
    setpoint_unit: str = "K"

    @property
    def setpoints_path(self) -> str:
        """Primary setpoint resource path.

        Single-file layouts return that file (backward compatible).  Merged
        multi-file layouts return a descriptive joined string; use
        ``setpoints_paths`` for the authoritative list of contributing files.
        """
        if len(self.setpoints_paths) == 1:
            return self.setpoints_paths[0]
        return ", ".join(self.setpoints_paths)

    @property
    def source_count(self) -> int:
        return len(self.sources)

    @property
    def zone_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(source.zone_id for source in self.sources))

    @property
    def signals(self) -> tuple[str, ...]:
        return tuple(signal for source in self.sources for signal in source.signals)

    def sample_setpoints(
        self,
        zone_id: str,
        query_times_s: Sequence[float],
        *,
        interpolation: str = "forward_fill",
        allow_extrapolate: bool = False,
        wrap_year: bool = False,
        year_s: float = DEFAULT_YEAR_S,
        year_start: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower_degC, upper_degC)`` on ``query_times_s``.

        BOPTEST's Data_Manager treats setpoints as discrete categories and
        forward-fills them; ``interpolation='linear'`` is available as an
        explicit alternative for experiments.  By default queries outside the
        resource time range fail closed.

        ``wrap_year=True`` reproduces the official one-year wraparound.  The
        year origin is a *fixed* multiple of ``year_s`` (not the resource start
        time): when ``year_start`` is omitted it is derived from the first
        query time exactly like ``Data_Manager.get_data`` does for a whole
        window, and a live caller may pin it explicitly so every sample of a
        window shares one origin.  A normalized time past the year boundary
        wraps to the resource start, while a query exactly on the boundary
        stays in the direct slice and therefore selects the last resource row
        (the official year-boundary behaviour, not a per-sample modulo).

        After the single official year subtraction, a still-out-of-range
        query fails closed by default.  This deliberately avoids silently
        clipping a multi-year window.  ``allow_extrapolate=True`` is an
        explicit opt-in for the reference ``interp0`` endpoint clamp, which
        reproduces the official calculator for such windows.
        """
        if zone_id not in self.lower_c or zone_id not in self.upper_c:
            raise KpiResourceError(f"no official setpoints for zone {zone_id!r}")
        if interpolation not in {"forward_fill", "linear"}:
            raise KpiResourceError(
                f"unknown setpoint interpolation {interpolation!r}; "
                "use 'forward_fill' or 'linear'"
            )
        query = _float_vector(query_times_s, "query_times_s")
        if query.size == 0:
            raise KpiResourceError("query_times_s must not be empty")
        if wrap_year:
            if not math.isfinite(year_s) or year_s <= 0.0:
                raise KpiResourceError("year_s must be positive and finite")
            if year_start is None:
                year_start = math.floor(float(query[0]) / year_s) * year_s
            elif not math.isfinite(float(year_start)):
                raise KpiResourceError("year_start must be finite")
            normalized = query - float(year_start)
            query = np.where(normalized <= year_s, normalized, normalized - year_s)
        elif year_start is not None:
            raise KpiResourceError("year_start requires wrap_year=True")
        resource_start = float(self.time_s[0])
        resource_end = float(self.time_s[-1])
        tolerance = 1e-9
        outside = (query < resource_start - tolerance) | (query > resource_end + tolerance)
        if np.any(outside) and not allow_extrapolate:
            bad = float(query[np.argmax(outside)])
            raise KpiResourceError(
                f"query time {bad:g} s is outside setpoint resource range "
                f"[{resource_start:g}, {resource_end:g}] s; enable wrap_year or "
                "allow_extrapolate explicitly"
            )
        query = np.clip(query, resource_start, resource_end)
        lower = self.lower_c[zone_id]
        upper = self.upper_c[zone_id]
        if interpolation == "linear":
            return (
                np.interp(query, self.time_s, lower),
                np.interp(query, self.time_s, upper),
            )
        # side='right' gives the value at an exact resource timestamp and the
        # preceding row between timestamps, matching Data_Manager.interp0.
        indices = np.searchsorted(self.time_s, query, side="right") - 1
        indices = np.clip(indices, 0, self.time_s.size - 1)
        return lower[indices].copy(), upper[indices].copy()


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise KpiResourceError(f"duplicate JSON key {key!r} in kpis.json")
        result[key] = value
    return result


def _read_kpis(path: Path) -> dict:
    if not path.is_file():
        raise KpiResourceError(f"missing official KPI mapping: {path}")
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            value = json.load(handle, object_pairs_hook=_reject_duplicate_json_keys)
    except KpiResourceError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise KpiResourceError(f"cannot read official KPI mapping {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise KpiResourceError(f"{path} must contain a JSON object")
    return value


def _select_kpis_file(directory: Path, explicit: str | None) -> Path:
    """Select kpis.json in either a cached FMU or a source checkout.

    Cached FMUs store it as ``resources/kpis.json``.  Official source
    checkouts store it as ``models/kpis.json`` beside ``models/Resources``.
    If both exist with different contents, that is ambiguous and is rejected.
    """
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit:
            raise KpiResourceError("kpis_file must be a non-empty path")
        path = Path(explicit)
        if not path.is_absolute():
            path = directory / path
        if not path.is_file():
            raise KpiResourceError(f"missing explicit official KPI mapping: {path}")
        return path
    local = directory / "kpis.json"
    parent = directory.parent / "kpis.json"
    candidates = [path for path in (local, parent) if path.is_file()]
    if not candidates:
        raise KpiResourceError(
            f"missing official KPI mapping: {local} (or {parent} for a source checkout)"
        )
    if len(candidates) == 1:
        return candidates[0]
    try:
        identical = local.read_bytes() == parent.read_bytes()
    except OSError as exc:
        raise KpiResourceError(f"cannot compare official KPI mappings: {exc}") from exc
    if identical:
        return local
    raise KpiResourceError(
        f"conflicting official KPI mappings {local} and {parent}; specify kpis_file"
    )


def _temperature_sources(kpis: Mapping) -> tuple[TemperatureSource, ...]:
    sources = []
    seen_signals = {}
    derived_signals = {}
    for name, signals in kpis.items():
        if not isinstance(name, str):
            raise KpiResourceError(f"non-string KPI source key {name!r}")
        if not name.startswith(TEMPERATURE_SOURCE_PREFIXES):
            continue
        match = _SOURCE_RE.fullmatch(name)
        if match is None:
            raise KpiResourceError(f"malformed temperature source name {name!r}")
        if not isinstance(signals, (list, tuple)) or not signals:
            raise KpiResourceError(f"temperature source {name!r} must have a non-empty signal list")
        if any(not isinstance(signal, str) or not signal for signal in signals):
            raise KpiResourceError(f"temperature source {name!r} has an invalid signal name")
        if len(set(signals)) != len(signals):
            raise KpiResourceError(f"temperature source {name!r} repeats a signal")
        for signal in signals:
            # The reference KPI calculator derives its dictionary keys with
            # signal[:-1].  Distinct FMU names that collapse to the same key
            # would silently merge discomfort contributions in that calculator;
            # reject the ambiguity instead of claiming bug-compatible output.
            derived = signal[:-1]
            if derived in derived_signals and derived_signals[derived] != signal:
                raise KpiResourceError(
                    f"official calculator derived-key collision for {signal!r} and "
                    f"{derived_signals[derived]!r}: both derive {derived + 'dTupper_y'!r}; "
                    "use distinct FMU signal names"
                )
            derived_signals[derived] = signal
            if signal in seen_signals:
                raise KpiResourceError(
                    f"temperature signal {signal!r} is mapped more than once "
                    f"({seen_signals[signal]!r} and {name!r}); refusing to guess"
                )
            seen_signals[signal] = name
        sources.append(TemperatureSource(name, match.group(2), tuple(signals)))
    if not sources:
        raise KpiResourceError(
            "kpis.json has no AirZoneTemperature or OperativeZoneTemperature sources"
        )
    return tuple(sources)


def _resource_exclusions(resources_dir: Path) -> set[str]:
    """Collect ``resource_file_exclusion`` file names from config.json files.

    Both layouts are honored, matching where the official Data_Manager finds
    its config: the cached-FMU ``resources/config.json`` and the
    source-checkout ``models/config.json`` (the parent of ``Resources``).
    Exclusion matches a CSV by file name.  When both config files exist their
    lists are unioned, so a file excluded by either configuration is not
    loaded.
    """
    excluded: set[str] = set()
    for config_path in (
        resources_dir / "config.json",
        resources_dir.parent / "config.json",
    ):
        if not config_path.is_file():
            continue
        try:
            with config_path.open("r", encoding="utf-8-sig") as handle:
                config = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise KpiResourceError(f"cannot read resource config {config_path}: {exc}") from exc
        if not isinstance(config, dict):
            raise KpiResourceError(f"resource config {config_path} must be an object")
        if "resource_file_exclusion" not in config:
            continue
        excluded_list = config["resource_file_exclusion"]
        if not isinstance(excluded_list, list) or any(
            not isinstance(x, str) for x in excluded_list
        ):
            raise KpiResourceError(
                f"resource_file_exclusion in {config_path} must be a list of file names"
            )
        excluded.update(excluded_list)
    return excluded


def _csv_header(path: Path) -> list[str]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                if not row or not any(cell.strip() for cell in row):
                    continue
                if row[0].lstrip().startswith("#"):
                    continue
                return row
    except (OSError, csv.Error) as exc:
        raise KpiResourceError(f"cannot read CSV header {path}: {exc}") from exc
    return []


def _is_setpoint_header(header: Sequence[str]) -> bool:
    return any(
        cell.startswith(("LowerSetp[", "UpperSetp[")) for cell in header
    )


def _read_csv_table(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read a CSV as ``(header, data_rows)``, skipping comment/blank lines.

    The first non-comment, non-blank row is the header; every later
    non-comment, non-blank row is a data row.  This mirrors the official
    ``pandas.read_csv(..., comment='#')`` convention used by Data_Manager.
    """
    header = None
    rows = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                if not row or not any(cell.strip() for cell in row):
                    continue
                if row[0].lstrip().startswith("#"):
                    continue
                if header is None:
                    header = row
                else:
                    rows.append(row)
    except (OSError, csv.Error) as exc:
        raise KpiResourceError(f"cannot read CSV {path}: {exc}") from exc
    if header is None:
        raise KpiResourceError(f"CSV {path} has no header row")
    return header, rows


def _read_setpoint_columns(path: Path):
    """Return ``(time, {column: values})`` for one CSV's setpoint columns.

    Returns ``None`` when the file has no ``time`` column or no
    ``LowerSetp[...]``/``UpperSetp[...]`` columns, matching the official
    Data_Manager, which ignores files without a time column.
    """
    header, rows = _read_csv_table(path)
    if len(header) != len(set(header)):
        raise KpiResourceError(f"duplicate CSV column in {path}")
    if "time" not in header:
        return None
    columns = [
        cell
        for cell in header
        if cell.startswith(("LowerSetp[", "UpperSetp["))
    ]
    if not columns:
        return None
    indices = {name: header.index(name) for name in ["time", *columns]}
    times = []
    values = {column: [] for column in columns}
    for row in rows:
        if len(row) != len(header):
            raise KpiResourceError(f"malformed CSV row in {path}: {row!r}")
        try:
            times.append(float(row[indices["time"]]))
            for column in columns:
                values[column].append(float(row[indices[column]]))
        except ValueError as exc:
            raise KpiResourceError(f"cannot parse setpoint resource {path}: {exc}") from exc
    if len(times) < 2:
        raise KpiResourceError(f"setpoint resource {path} needs at least two data rows")
    time = _time_vector(times, f"time in {path}", minimum=2)
    vectors = {}
    for column in columns:
        vector = _float_vector(values[column], f"{column} in {path}")
        if vector.size != time.size:
            raise KpiResourceError(f"setpoint row length mismatch for {column!r} in {path}")
        vectors[column] = vector
    return time, vectors


def _forward_fill(query: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Zeroth-order hold (forward fill), matching ``Data_Manager.interp0``.

    Queries below the first breakpoint return the first value; queries above
    the last breakpoint return the last value; an exact breakpoint returns its
    own row.
    """
    indices = np.searchsorted(xp, query, side="right") - 1
    indices = np.clip(indices, 0, xp.size - 1)
    return fp[indices]


# Setpoint units declared by the official BOPTEST ``data/categories.json``.
# Used as the metadata-backed default when a case ships no categories.json, so
# the unit is resolved from metadata rather than silently assumed.
_OFFICIAL_SETPOINT_UNITS = {"LowerSetp": "K", "UpperSetp": "K"}


def _categories_setpoint_unit(resources_dir: Path) -> str | None:
    """Resolve the setpoint unit from a discovered ``categories.json``, if any.

    Looks beside the resources directory (cached-FMU layout) and in the parent
    ``models`` directory (source-checkout layout).  ``LowerSetp`` and
    ``UpperSetp`` must agree on a single unit.
    """
    for candidate in (
        resources_dir / "categories.json",
        resources_dir.parent / "categories.json",
    ):
        if not candidate.is_file():
            continue
        try:
            with candidate.open("r", encoding="utf-8-sig") as handle:
                categories = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise KpiResourceError(
                f"cannot read categories metadata {candidate}: {exc}"
            ) from exc
        if not isinstance(categories, dict):
            continue
        setpoints = categories.get("setpoints")
        if not isinstance(setpoints, dict):
            continue
        units = set()
        for variable in ("LowerSetp", "UpperSetp"):
            metadata = setpoints.get(variable)
            if isinstance(metadata, dict) and isinstance(metadata.get("Unit"), str):
                units.add(metadata["Unit"])
        if len(units) > 1:
            raise KpiResourceError(
                f"conflicting setpoint units in {candidate}: {sorted(units)}"
            )
        if units:
            return units.pop()
    return None


def _load_setpoints(
    resources_dir: Path,
    zones: Sequence[str],
    required_columns: set[str],
    explicit: str | None,
    exclusions: set[str],
    setpoint_unit: str,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], tuple[str, ...]]:
    """Load and merge the official setpoint CSV resources.

    Like the official BOPTEST ``Data_Manager``, every non-excluded CSV that
    carries ``LowerSetp[...]``/``UpperSetp[...]`` columns contributes those
    columns to a single merged table, so setpoints split across several files
    (for example one file per zone) are merged instead of rejected.  A setpoint
    column defined in more than one file is a conflict and fails closed.  Each
    column is forward filled onto the union of the contributing time grids,
    which is equivalent to sampling each original grid directly.  An explicit
    ``setpoint_file`` selects a single file and bypasses merging/exclusion.
    """
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit:
            raise KpiResourceError("setpoint_file must be a non-empty relative file name")
        candidate = (resources_dir / explicit).resolve()
        try:
            candidate.relative_to(resources_dir.resolve())
        except ValueError as exc:
            raise KpiResourceError("setpoint_file must stay inside resources_dir") from exc
        if not candidate.is_file():
            raise KpiResourceError(f"missing explicit setpoint resource: {candidate}")
        files = [candidate]
    else:
        files = []
        for path in sorted(resources_dir.glob("*.csv")):
            if path.name in exclusions:
                continue
            if _is_setpoint_header(_csv_header(path)):
                files.append(path)
        if not files:
            raise KpiResourceError(
                f"no setpoint CSV found in {resources_dir}; required columns include "
                + ", ".join(sorted(required_columns))
            )

    column_data = {}    # column -> (time, values)
    column_source = {}  # column -> contributing file name
    union_times: set[float] = set()
    used_files = []
    for path in files:
        parsed = _read_setpoint_columns(path)
        if parsed is None:
            if explicit is not None:
                raise KpiResourceError(
                    f"explicit setpoint resource {path} has no usable time/setpoint columns"
                )
            continue
        time, vectors = parsed
        used_files.append(path)
        union_times.update(float(t) for t in time)
        for column, values in vectors.items():
            if column in column_data:
                raise KpiResourceError(
                    f"setpoint column {column!r} is defined in multiple resources "
                    f"({column_source[column]} and {path.name}); refusing to merge "
                    "conflicting data"
                )
            column_source[column] = path.name
            column_data[column] = (time, values)

    if not column_data:
        raise KpiResourceError(
            f"no setpoint columns found in {resources_dir}; required columns include "
            + ", ".join(sorted(required_columns))
        )

    missing = required_columns - set(column_data)
    if missing:
        raise KpiResourceError(f"setpoint resources lack required columns: {sorted(missing)}")

    grid = np.array(sorted(union_times), dtype=float)
    merged = {
        column: _forward_fill(grid, time, values)
        for column, (time, values) in column_data.items()
    }

    lower_c = {}
    upper_c = {}
    for zone in zones:
        lower = _to_celsius(merged[f"LowerSetp[{zone}]"], setpoint_unit)
        upper = _to_celsius(merged[f"UpperSetp[{zone}]"], setpoint_unit)
        if np.any(lower > upper):
            raise KpiResourceError(f"LowerSetp exceeds UpperSetp for zone {zone!r}")
        lower_c[zone] = lower
        upper_c[zone] = upper
    return grid, lower_c, upper_c, tuple(str(path) for path in used_files)


def load_official_case(
    resources_dir: str | Path,
    *,
    testcase: str | None = None,
    setpoint_file: str | None = None,
    kpis_file: str | None = None,
    setpoint_unit: str | None = None,
) -> OfficialCase:
    """Load and validate one BOPTEST resource directory.

    Both cached-FMU (``resources/kpis.json``) and source-checkout
    (``models/kpis.json`` beside ``models/Resources``) layouts are supported.
    Setpoint columns split across several non-excluded CSVs are merged like
    the official Data_Manager; a setpoint column defined in more than one file
    is a conflict and fails closed.  ``resource_file_exclusion`` is honored
    from both ``resources/config.json`` and ``models/config.json``.

    The setpoint unit is resolved explicitly rather than assumed: an explicit
    ``setpoint_unit`` argument wins, then a discovered ``categories.json``
    metadata unit, and finally the official ``categories.json`` metadata
    default (both setpoint variables are declared with Unit ``K``).
    """
    directory = Path(resources_dir)
    if not directory.is_dir():
        raise KpiResourceError(f"resources directory does not exist: {directory}")
    kpis_path = _select_kpis_file(directory, kpis_file)
    kpis = _read_kpis(kpis_path)
    sources = _temperature_sources(kpis)
    zones = tuple(dict.fromkeys(source.zone_id for source in sources))
    required_columns = set()
    for zone in zones:
        required_columns.update((f"LowerSetp[{zone}]", f"UpperSetp[{zone}]"))

    if setpoint_unit is not None:
        resolved_unit = _canonical_unit(setpoint_unit)
    else:
        metadata_unit = _categories_setpoint_unit(directory)
        if metadata_unit is not None:
            resolved_unit = _canonical_unit(metadata_unit)
        else:
            official = {_canonical_unit(unit) for unit in _OFFICIAL_SETPOINT_UNITS.values()}
            if len(official) != 1:
                raise KpiResourceError("official setpoint metadata units disagree")
            resolved_unit = official.pop()

    exclusions = _resource_exclusions(directory)
    time, lower_c, upper_c, setpoints_paths = _load_setpoints(
        directory, zones, required_columns, setpoint_file, exclusions, resolved_unit
    )
    default_testcase = (
        directory.parent.parent.name
        if directory.parent.name.lower() == "models"
        else directory.parent.name
    )
    return OfficialCase(
        testcase=testcase or default_testcase,
        resources_dir=str(directory),
        kpis_path=str(kpis_path),
        setpoints_paths=setpoints_paths,
        sources=sources,
        time_s=time,
        lower_c=lower_c,
        upper_c=upper_c,
        setpoint_unit=resolved_unit,
    )


def _coerce_series(value, *, default_time, default_unit: str, label: str) -> Series:
    if isinstance(value, Series):
        return value
    if isinstance(value, Mapping):
        if "values" not in value:
            raise KpiResourceError(f"{label} mapping needs a 'values' entry")
        time = value.get("time_s", default_time)
        if time is None:
            raise KpiResourceError(f"{label} needs time_s or an explicit common time_s")
        return Series(time, value["values"], value.get("unit", default_unit))
    if default_time is None:
        raise KpiResourceError(f"{label} needs time_s or a Series time grid")
    return Series(default_time, value, default_unit)


def _resample(series: Series, grid: np.ndarray, label: str, allow_extrapolate: bool) -> np.ndarray:
    if _same_time(series.time_s, grid):
        return series.values.copy()
    if series.time_s.size == 1:
        if not allow_extrapolate:
            raise KpiResourceError(
                f"cannot align single-sample series {label!r} to a multi-sample grid"
            )
        return np.full(grid.shape, series.values[0])
    start, end = float(series.time_s[0]), float(series.time_s[-1])
    if not allow_extrapolate and (grid[0] < start - 1e-9 or grid[-1] > end + 1e-9):
        raise KpiResourceError(
            f"signal {label!r} time range [{start:g}, {end:g}] does not cover "
            f"requested grid [{grid[0]:g}, {grid[-1]:g}]"
        )
    # Measured signals are continuous for this explicit resampling operation.
    # Setpoint category alignment is handled separately by OfficialCase.
    return np.interp(grid, series.time_s, series.values)


def _align_signals(
    series: Mapping[str, Series], time_s, *, allow_extrapolate: bool
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not series:
        raise KpiResourceError("no temperature signals supplied")
    if time_s is not None:
        grid = _time_vector(time_s, "time_s", minimum=2)
    else:
        grid = next(iter(series.values())).time_s
        if grid.size < 2:
            raise KpiResourceError("KPI integration needs at least two time samples")
        for label, item in series.items():
            if not _same_time(item.time_s, grid):
                raise KpiResourceError(
                    f"ambiguous signal time grids for {label!r}; supply a common "
                    "time_s for explicit linear resampling"
                )
    aligned = {}
    for label, item in series.items():
        values = _resample(item, grid, label, allow_extrapolate)
        aligned[label] = _to_celsius(values, item.unit)
    return grid, aligned


def _integral(values: np.ndarray, time_s: np.ndarray, method: str) -> float:
    if method == "trapezoid":
        integral = np.sum(
            0.5 * (values[:-1] + values[1:]) * np.diff(time_s)
        )
    elif method == "endpoint":
        # Current bench step(): the observation at the right edge of each
        # control interval represents that interval.  time_s[0] is therefore
        # the initial boundary and is not counted as a separate interval.
        integral = np.sum(values[1:] * np.diff(time_s))
    else:
        raise KpiResourceError(f"unknown integration method {method!r}")
    return float(integral / SECONDS_PER_HOUR)


def compute_comfort(
    case: OfficialCase,
    signals: Mapping,
    *,
    time_s: Sequence[float] | None = None,
    signal_unit: str = "K",
    active_setpoints: Mapping | None = None,
    active_unit: str | None = None,
    setpoint_interpolation: str = "forward_fill",
    gate_integration: str = "endpoint",
    active_integration: str = "endpoint",
    allow_extrapolate: bool = False,
    wrap_year: bool = False,
) -> dict:
    """Compute corrected bench comfort and official BOPTEST diagnostics.

    ``signals`` maps the exact signal names from ``kpis.json`` to either plain
    values on ``time_s`` or :class:`Series`.  If grids differ, a common
    ``time_s`` must be supplied and measured signals are linearly resampled.
    Endpoint mode expects the initial boundary followed by every control-
    interval right endpoint (N intervals require N+1 samples).
    Missing official signals are errors; in particular there is no fallback
    from ``reaTZon_y`` to ``reaTRoo_y`` (or any other alias).

    The returned ``kh_under``/``kh_over`` are gate-compatible by default:
    right-endpoint integration and an unnormalised sum over all official
    source signals.  ``tdis_tot``/``tdis_under``/``tdis_over`` always use the
    official trapezoidal convention and divide by ``case.source_count``.
    """
    if gate_integration not in {"endpoint", "trapezoid"}:
        raise KpiResourceError("gate_integration must be 'endpoint' or 'trapezoid'")
    if active_integration not in {"endpoint", "trapezoid"}:
        raise KpiResourceError("active_integration must be 'endpoint' or 'trapezoid'")
    signal_unit = _canonical_unit(signal_unit)
    if active_unit is not None:
        active_unit = _canonical_unit(active_unit)
    if not isinstance(signals, Mapping):
        raise KpiResourceError("signals must be a mapping keyed by official signal name")

    official_series = {}
    for source in case.sources:
        for signal in source.signals:
            if signal not in signals:
                raise KpiResourceError(
                    f"missing official temperature signal {signal!r} for {source.name!r}"
                )
            official_series[signal] = _coerce_series(
                signals[signal], default_time=time_s, default_unit=signal_unit, label=signal
            )
    grid, temperatures = _align_signals(
        official_series, time_s, allow_extrapolate=allow_extrapolate
    )

    contributions = []
    endpoint_under = endpoint_over = 0.0
    trapezoid_under = trapezoid_over = 0.0
    for source in case.sources:
        lower, upper = case.sample_setpoints(
            source.zone_id,
            grid,
            interpolation=setpoint_interpolation,
            allow_extrapolate=allow_extrapolate,
            wrap_year=wrap_year,
        )
        for signal in source.signals:
            temperature = temperatures[signal]
            under = np.maximum(lower - temperature, 0.0)
            over = np.maximum(temperature - upper, 0.0)
            item = {
                "source": source.name,
                "zone_id": source.zone_id,
                "signal": signal,
                "under_endpoint": _integral(under, grid, "endpoint"),
                "over_endpoint": _integral(over, grid, "endpoint"),
                "under_trapezoid": _integral(under, grid, "trapezoid"),
                "over_trapezoid": _integral(over, grid, "trapezoid"),
            }
            contributions.append(item)
            endpoint_under += item["under_endpoint"]
            endpoint_over += item["over_endpoint"]
            trapezoid_under += item["under_trapezoid"]
            trapezoid_over += item["over_trapezoid"]

    if gate_integration == "endpoint":
        kh_under, kh_over = endpoint_under, endpoint_over
    else:
        kh_under, kh_over = trapezoid_under, trapezoid_over
    denominator = case.source_count
    result = {
        # Gate-facing keys: official bands/sources, legacy scale and convention.
        "kh_under": kh_under,
        "kh_over": kh_over,
        "kh_under_endpoint": endpoint_under,
        "kh_over_endpoint": endpoint_over,
        "kh_under_trapezoid": trapezoid_under,
        "kh_over_trapezoid": trapezoid_over,
        # Official BOPTEST diagnostics: trapezoidal and source-normalized.
        "tdis_tot": (trapezoid_under + trapezoid_over) / denominator,
        "tdis_under": trapezoid_under / denominator,
        "tdis_over": trapezoid_over / denominator,
        "source_count": denominator,
        "sources": [source.name for source in case.sources],
        "signals": list(case.signals),
        "contributions": contributions,
        "gate_integration": gate_integration,
        "active_integration": active_integration,
        "signal_unit": signal_unit,
        "setpoint_interpolation": setpoint_interpolation,
        "time_start_s": float(grid[0]),
        "time_end_s": float(grid[-1]),
        "sample_count": int(grid.size),
    }

    if active_setpoints is None:
        result.update({
            "kh_under_active": None,
            "kh_over_active": None,
            "active_sources": [],
        })
        return result

    if not isinstance(active_setpoints, Mapping):
        raise KpiResourceError("active_setpoints must be keyed by official zone id")
    if any(not isinstance(zone, str) or not zone for zone in active_setpoints):
        raise KpiResourceError("active_setpoints keys must be non-empty official zone ids")
    known_zones = set(case.zone_ids)
    unknown = set(active_setpoints) - known_zones
    if unknown:
        raise KpiResourceError(f"active setpoints contain unknown official zones: {sorted(unknown)}")
    active_unit = active_unit or signal_unit
    active_series = {}
    for zone, value in active_setpoints.items():
        active_series[zone] = _coerce_series(
            value, default_time=grid, default_unit=active_unit, label=f"active setpoint[{zone}]"
        )
        # Active setpoints are bench observations, so explicit resampling to
        # the already validated official grid is safe and visible.
        active_series[zone] = Series(
            grid,
            _resample(active_series[zone], grid, f"active setpoint[{zone}]", allow_extrapolate),
            active_series[zone].unit,
        )

    active_under = active_over = 0.0
    active_sources = []
    for source in case.sources:
        if source.zone_id not in active_series:
            # Hal and other passive rooms have no active thermostat setpoint.
            # Do not broadcast another zone's setpoint over them.
            continue
        active_sources.append(source.name)
        setpoint = _to_celsius(active_series[source.zone_id].values, active_series[source.zone_id].unit)
        lower = setpoint - 1.0
        upper = setpoint + 3.0
        for signal in source.signals:
            temperature = temperatures[signal]
            under = np.maximum(lower - temperature, 0.0)
            over = np.maximum(temperature - upper, 0.0)
            active_under += _integral(under, grid, active_integration)
            active_over += _integral(over, grid, active_integration)
    if active_sources:
        result.update({
            "kh_under_active": active_under,
            "kh_over_active": active_over,
            "active_sources": active_sources,
        })
    else:
        result.update({"kh_under_active": None, "kh_over_active": None, "active_sources": []})
    return result


__all__ = [
    "DEFAULT_YEAR_S",
    "KELVIN_TO_CELSIUS",
    "OfficialCase",
    "KpiResourceError",
    "Series",
    "TemperatureSource",
    "compute_comfort",
    "load_official_case",
]
