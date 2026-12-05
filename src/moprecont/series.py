"""History rows to grid series (pure part of HeatMind's recorder history).

The host (Home Assistant) fetches state rows; these functions
(series_from_rows / build_fit_data) turns rows into the DT-grid arrays mpc_core expects
for fitting (Tz, T_o, T_att, S, I, Qv, Qrad). Pure functions take plain rows
(ts_epoch, state, attributes) so the offline tests need no Home Assistant.
"""
import time

import numpy as np

from .core import mpc_core as mc

DT = mc.DT
MAX_AGE_S = 2 * 3600          # a sample older than this no longer counts for a grid point
FIT_MAX_AGE_S = 6 * 3600      # for fitting: climate entities only report on change (gaps up to ~8 h),
                              # so 2 h would leave too many NaN rows to form a 24 h fit segment


def _to_float(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def series_from_rows(rows, grid, mapper=None, max_age=MAX_AGE_S):
    """One entity's rows -> values on the grid (last sample within max_age, else NaN)."""
    arr = np.full(len(grid), np.nan)
    rows = sorted(rows or [], key=lambda r: r[0])
    if not rows:
        return arr
    ts = np.array([r[0] for r in rows], float)
    vals = np.array([_to_float(mapper(r) if mapper else r[1]) for r in rows])
    idx = np.searchsorted(ts, grid, side="right") - 1
    ok = idx >= 0
    ok[ok] &= (grid[ok] - ts[idx[ok]]) <= max_age
    arr[ok] = vals[idx[ok]]
    return arr


def _sum_series(parts, n):
    """Sum of several sensor series (NaN where all are NaN)."""
    if not parts:
        return np.full(n, np.nan)
    A = np.vstack(parts)
    out = np.nansum(A, axis=0)
    out[np.all(np.isnan(A), axis=0)] = np.nan
    return out


def build_fit_data(rows_by_entity, grid, zones, uncontrolled, t_att_default=None):
    """Recorder rows -> fit dataset for mc.fit_building / segment_sim.

    zones: engine zones (climate entity); uncontrolled: {"sensor": ...}. Qrad is approximated
    from the valve state (heating/not) times a nominal emitter power; the Kalman disturbance
    absorbs the rest. Returns None when there is too little outdoor data.
    """
    def _t_out(r):
        v = _to_float(r[1])
        return v if -40.0 <= v <= 45.0 else np.nan   # sensor glitches out

    t_out = series_from_rows(rows_by_entity.get("t_out"), grid, mapper=_t_out, max_age=FIT_MAX_AGE_S)  # noqa: E501
    t_att = series_from_rows(rows_by_entity.get("t_att"), grid, max_age=FIT_MAX_AGE_S)
    if t_att_default is not None:
        t_att = np.where(np.isnan(t_att), t_att_default, t_att)
    def _cur_t(r):
        # climate glitches report current_temperature 0.0; anything outside 5..40 C is no reading
        v = (r[2] or {}).get("current_temperature")
        try:
            v = float(v)
        except (TypeError, ValueError):
            return np.nan
        return v if 5.0 <= v <= 40.0 else np.nan

    tz_cols = [series_from_rows(rows_by_entity.get(z["climate"]), grid,
                                mapper=_cur_t, max_age=FIT_MAX_AGE_S)
               for z in zones]
    tz_cols += [series_from_rows(rows_by_entity.get(u.get("sensor")), grid, max_age=FIT_MAX_AGE_S)
                for u in uncontrolled]
    if not tz_cols:
        return None
    tz = np.column_stack(tz_cols)
    valve = np.column_stack([
        series_from_rows(rows_by_entity.get(z["climate"]), grid,
                         mapper=lambda r: 1.0 if (r[2] or {}).get("hvac_action") == "heating"
                         else (0.0 if r[1] != "off" else np.nan),
                         max_age=FIT_MAX_AGE_S)
        for z in zones])
    qrad = np.zeros((len(grid), mc.NZ))
    n_c = min(len(zones), mc.NC)
    qrad[:, :n_c] = np.nan_to_num(valve) * 1500.0      # nominal emitter W while heating
    data = {"grid": grid, "Tz": tz, "T_o": t_out, "T_att": t_att,
            "S": series_from_rows(rows_by_entity.get("solar"), grid),
            "I": _sum_series([series_from_rows(rows_by_entity.get(k), grid)
                              for k in sorted(rows_by_entity) if k == "internal" or str(k).startswith("internal#")],
                             len(grid)),
            "Qv": series_from_rows(rows_by_entity.get("ventilation"), grid),
            "Qrad": qrad}
    for k in ("S", "I", "Qv"):
        if np.isnan(data[k]).all():
            data[k] = np.zeros(len(grid))
    if np.isnan(t_out).mean() > 0.5:
        return None
    return data


def fit_grid(end, days):
    """DT-aligned grid of interval starts for the fit window. The start is FLOORED to a DT
    boundary; filtering `grid % DT == 0` on an unaligned start yields an EMPTY grid, which
    surfaced live as 'too little data for a fit (0 segments of 24 h)' (v1.0.15)."""
    start = (int(end) - days * 86400) // DT * DT
    return np.arange(start, int(end), DT, dtype=float)


def _stat_rows(points):
    """statistics_during_period rows -> (epoch, mean, {}) rows (start may be a float or a datetime)."""
    out = []
    for r in points or []:
        t = r.get("start")
        if hasattr(t, "timestamp"):
            t = t.timestamp()
        m = r.get("mean")
        if t is None or m is None:
            continue
        out.append((float(t), m, {}))
    return out
