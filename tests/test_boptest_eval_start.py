"""FMU-free tests for the --eval-start-day decoupling in bench/run_boptest.py (issue #55).

The evaluation window may start later than identification end (sharing one fitted
model) via --eval-start-day.  These tests cover the pure window helpers:
_resolve_eval_start, _validate_eval_window, _weather_span and _window_metadata.
No FMU is involved: main() itself is not executed here.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import run_boptest as rb  # noqa: E402

DAY = rb.DAY  # 86400.0
GRID = 900.0
# A quarter of a 900 s step, in days: off the estimator grid.
OFF_GRID_DAYS = 0.25 * GRID / DAY
# A whole number of 900 s steps, in days: 15 min = 1/96 day.
GRID_DAYS = GRID / DAY


def _resolved(start_day=350.0, ident_days=3.0, eval_start_day=None):
    return rb._resolve_eval_start(start_day, ident_days, eval_start_day)


# --------------------------------------------------------------------------- resolution

def test_default_eval_start_equals_identification_end():
    """Without --eval-start-day the behaviour is unchanged: eval starts at ident end."""
    start_ident, start_eval = _resolved(350.0, 3.0)
    assert start_ident == pytest.approx(350.0 * DAY)
    assert start_eval == pytest.approx(353.0 * DAY)
    assert start_eval == pytest.approx(start_ident + 3.0 * DAY)


def test_custom_eval_start_is_absolute_day():
    """A custom --eval-start-day is an absolute day, independent of ident_days."""
    start_ident, start_eval = _resolved(350.0, 3.0, 355.0)
    assert start_ident == pytest.approx(350.0 * DAY)
    assert start_eval == pytest.approx(355.0 * DAY)
    # identification still ends at start_day + ident_days (the fit is unchanged)
    assert start_ident + 3.0 * DAY == pytest.approx(353.0 * DAY)


def test_custom_eval_start_on_subdaily_grid_is_accepted():
    """A fractional eval start that is a whole number of 900 s steps is valid."""
    # 353.0 + 12 h = 353.5 d; offset from start_ident = 3.5 d = 336 * 900 s.
    start_ident, start_eval = _resolved(350.0, 3.0, 353.5)
    rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)  # must not raise
    assert (start_eval - start_ident) / GRID == pytest.approx(336.0)


def test_validation_accepts_exact_identification_end_boundary():
    """start_eval == ident_end (the default) is the accepted boundary, not an overlap."""
    start_ident, start_eval = _resolved(350.0, 3.0)
    rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)  # must not raise


def test_validation_tolerates_float_noise_on_grid():
    """Offsets within the 1e-6 relative tolerance of the 900 s grid are accepted."""
    start_ident = 350.0 * DAY
    # 0.1 ms off a 3-day offset: relative deviation ~1e-7, inside the 1e-6 tolerance
    start_eval = start_ident + 3.0 * DAY + 1e-4
    rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)  # must not raise


def test_validation_rejects_noise_outside_grid_tolerance():
    """Offsets outside the 1e-6 relative tolerance are rejected like any off-grid start."""
    start_ident = 350.0 * DAY
    # 1 ms off a 3-day offset: relative deviation ~1.1e-6, outside the tolerance
    start_eval = start_ident + 3.0 * DAY + 1e-3
    with pytest.raises(ValueError, match="900 s grid"):
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)


# --------------------------------------------------------------------------- overlap rejection

def test_overlap_with_identification_is_rejected():
    """An eval start before identification end must be rejected."""
    start_ident, start_eval = _resolved(350.0, 3.0, 352.0)  # ident ends at 353.0
    with pytest.raises(ValueError, match="may not overlap identification"):
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)


def test_eval_start_at_identification_start_is_rejected():
    start_ident, start_eval = _resolved(350.0, 3.0, 350.0)
    with pytest.raises(ValueError, match="may not overlap identification"):
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)


def test_eval_start_one_grid_step_before_ident_end_is_rejected():
    """Even a single 900 s step of overlap is rejected."""
    start_ident, start_eval = _resolved(350.0, 3.0, 353.0 - GRID_DAYS)
    with pytest.raises(ValueError, match="may not overlap identification"):
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)


def test_error_message_names_the_earliest_valid_eval_start():
    start_ident, start_eval = _resolved(350.0, 3.0, 352.0)
    with pytest.raises(ValueError) as excinfo:
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)
    # ident end = 353.0 d; the message tells the user the earliest allowed value
    assert "353" in str(excinfo.value)


# --------------------------------------------------------------------------- grid rejection

def test_off_grid_eval_start_is_rejected():
    """An eval start offset that is not a whole number of 900 s steps is rejected."""
    start_ident, start_eval = _resolved(350.0, 3.0, 353.0 + OFF_GRID_DAYS)
    with pytest.raises(ValueError, match="900 s grid"):
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)


def test_off_grid_eval_days_are_rejected():
    start_ident, start_eval = _resolved(350.0, 3.0, 355.0)
    with pytest.raises(ValueError, match="eval_days"):
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0 + OFF_GRID_DAYS)


def test_off_grid_eval_start_before_ident_end_reports_overlap_first():
    """Overlap is reported before the grid check when both apply."""
    start_ident, start_eval = _resolved(350.0, 3.0, 352.0 + OFF_GRID_DAYS)
    with pytest.raises(ValueError, match="may not overlap identification"):
        rb._validate_eval_window(start_ident, start_eval, 3.0, 7.0)


# --------------------------------------------------------------------------- weather span

def test_weather_span_default_matches_legacy_total_plus_tail():
    """Default behaviour: span == (ident_days + eval_days) * DAY + forecast_tail (old total)."""
    start_ident, start_eval = _resolved(350.0, 3.0)
    forecast_tail = 60.0 * 3600.0  # 36 h horizon + 24 h tail
    span = rb._weather_span(start_ident, start_eval, 3.0, 7.0, forecast_tail)
    assert span == pytest.approx((3.0 + 7.0) * DAY + forecast_tail)


def test_weather_span_covers_decoupled_evaluation_end_plus_tail():
    """With a decoupled eval start, the scan reaches eval_end + forecast_tail."""
    start_ident, start_eval = _resolved(350.0, 3.0, 355.0)
    forecast_tail = 60.0 * 3600.0
    span = rb._weather_span(start_ident, start_eval, 3.0, 7.0, forecast_tail)
    eval_end = 355.0 * DAY + 7.0 * DAY
    assert span == pytest.approx(eval_end + forecast_tail - start_ident)
    # and it strictly exceeds the legacy span (the scan grew by the decoupling gap)
    legacy_span = (3.0 + 7.0) * DAY + forecast_tail
    assert span > legacy_span
    assert span - legacy_span == pytest.approx((355.0 - 353.0) * DAY)


def test_weather_span_covers_identification_end_when_it_is_the_later_end():
    """max(ident_end, eval_end): the identification period is always covered."""
    # Synthetic values (would fail window validation, but the span formula itself
    # must still cover the identification period): ident ends after eval ends.
    start_ident = 350.0 * DAY
    start_eval = 352.0 * DAY
    span = rb._weather_span(start_ident, start_eval, ident_days=5.0, eval_days=1.0,
                            forecast_tail=100.0)
    ident_end = start_ident + 5.0 * DAY
    assert span == pytest.approx(ident_end + 100.0 - start_ident)


def test_weather_span_starts_at_identification_start():
    """The scan origin stays start_ident so weather_start=start_ident indexing holds."""
    start_ident, start_eval = _resolved(350.0, 3.0, 360.0)
    span = rb._weather_span(start_ident, start_eval, 3.0, 2.0, 0.0)
    # rows are at start_ident + k*900 for k = 0 .. span/900 (both endpoints recorded)
    assert span / GRID == pytest.approx(round(span / GRID))
    last_row_time = start_ident + span
    assert last_row_time == pytest.approx(360.0 * DAY + 2.0 * DAY)


# --------------------------------------------------------------------------- output metadata

def test_window_metadata_default_eval_start_day():
    """Default runs record eval_start_day = start_day + ident_days."""
    start_ident, start_eval = _resolved(350.0, 3.0)
    meta = rb._window_metadata(350.0, start_eval)
    assert meta == {"start_day": 350.0, "eval_start_day": 353.0}


def test_window_metadata_decoupled_eval_start_day():
    """Decoupled runs record the actual evaluation start for reproducibility."""
    start_ident, start_eval = _resolved(350.0, 3.0, 355.5)
    meta = rb._window_metadata(350.0, start_eval)
    assert meta["start_day"] == 350.0  # identification start unchanged
    assert meta["eval_start_day"] == pytest.approx(355.5)


def test_window_metadata_is_strict_json_safe():
    """The metadata values are plain floats: strict JSON (allow_nan=False) works."""
    start_ident, start_eval = _resolved(350.0, 3.0, 355.0)
    meta = rb._window_metadata(350.0, start_eval)
    payload = json.dumps(meta, allow_nan=False)
    assert json.loads(payload)["eval_start_day"] == pytest.approx(355.0)
