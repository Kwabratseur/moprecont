"""Forecast inputs for the HACS integration (fase 3) — pure python, no HA imports.

Turns entity attributes (weather forecast, price forecast, solcast) into per-step arrays on
the MPC grid, and builds the ``inp`` dict mc.optimise / mc.simulate expect. Falls back to
constants when an entity has no usable forecast, so a missing Solcast never breaks planning.
"""
import numpy as np

from .core import mpc_core as mc


def _series_from_points(points, grid, default):
    """points: [(epoch, value)] -> per-grid value (last point <= grid, else first/default)."""
    arr = np.full(len(grid), float(default), float)
    pts = sorted((p for p in points if p[1] is not None), key=lambda p: p[0])
    if not pts:
        return arr
    ts = np.array([p[0] for p in pts], float)
    vs = np.array([float(p[1]) for p in pts])
    idx = np.searchsorted(ts, grid, side="right") - 1
    ok = idx >= 0
    arr[ok] = vs[idx[ok]]
    return arr


def weather_to_t_out(attrs, grid, measured=None):
    """HA weather entity attributes -> outdoor temperature per grid step.

    The forecast starts at the measured outdoor temperature (``measured``) and goes to its own values in about six
    hours. Without forecast points the series is flat at the entity's current temperature, else at the measured one,
    and only without either at 10 °C. Houses without a weather entity used to be planned at 10 °C whatever the
    outdoor sensor said."""
    fc = (attrs or {}).get("forecast") or []
    pts = []
    for f in fc:
        ts = f.get("datetime", f.get("start", f.get("time")))   # HA weather=datetime, EnergyZero=start, meter/shadow-price=time
        t = f.get("temperature")
        if ts is None or t is None:
            continue
        import datetime as _dt
        if isinstance(ts, _dt.datetime):
            ts = ts.timestamp()          # HA state-attributen leveren datetime-objecten
        elif isinstance(ts, str):
            ts = _dt.datetime.fromisoformat(ts).timestamp()
        pts.append((float(ts), float(t)))
    base = (attrs or {}).get("temperature")
    if base is None:
        base = measured
    try:
        base = float(base)
    except (TypeError, ValueError):
        base = None
    if base is None or base != base:
        base = 10.0
    out = _series_from_points(pts, grid, base)
    if pts and len(out) and measured is not None and np.isfinite(measured):
        # the forecast is for the region and in whole hours; the house sees its own street now
        out = out + float(np.clip(measured - out[0], -5.0, 5.0)) * np.exp(-(np.asarray(grid, float) - float(grid[0])) / 21600.0)
    return out


def price_to_series(attrs, grid, default=0.30):
    """Price entity attributes -> price per grid step.

    Accepts a ``forecast`` list of {"start"/"datetime", "value"/"price"/"total"} (EnergyZero/
    template style) or a plain ``prices`` list of numbers; else the constant default.
    """
    attrs = attrs or {}
    pts = []
    fc = attrs.get("forecast")
    if isinstance(fc, list):
        for f in fc:
            if not isinstance(f, dict):
                continue
            ts = f.get("start", f.get("datetime", f.get("time")))   # o.a. meter_switchboard_power_balance_shadow_price gebruikt 'time'
            v = f.get("value", f.get("price", f.get("total")))
            if ts is None or v is None:
                continue
            import datetime as _dt
            if isinstance(ts, _dt.datetime):
                ts = ts.timestamp()          # HA state-attributen leveren datetime-objecten
            elif isinstance(ts, str):
                ts = _dt.datetime.fromisoformat(ts).timestamp()
            pts.append((float(ts), float(v)))
    if not pts and isinstance(attrs.get("prices"), list):
        base = float(grid[0]) if len(grid) else 0.0
        pts = [(base + i * 3600.0, float(v)) for i, v in enumerate(attrs["prices"]) if v is not None]
    return _series_from_points(pts, grid, default)


def solcast_to_solar(attrs, grid, default=0.0):
    """Solcast-style attributes (``forecast`` list with ``pv_estimate``/``watts``) -> W per step."""
    attrs = attrs or {}
    pts = []
    fc = attrs.get("forecast")
    if isinstance(fc, list):
        for f in fc:
            if not isinstance(f, dict):
                continue
            ts = f.get("period_start", f.get("start", f.get("datetime", f.get("time"))))
            v = f.get("pv_estimate", f.get("watts"))
            if ts is None or v is None:
                continue
            import datetime as _dt
            if isinstance(ts, _dt.datetime):
                ts = ts.timestamp()          # HA state-attributen leveren datetime-objecten
            elif isinstance(ts, str):
                ts = _dt.datetime.fromisoformat(ts).timestamp()
            pts.append((float(ts), float(v)))
    return _series_from_points(pts, grid, default)


def make_forecast_inputs(grid, t_out_series, price_series, solar_series,
                         internal=0.0, ventilation=0.0):
    """Per-step disturbance inputs for the optimiser (replaces the constant make_inputs)."""
    n = len(grid)
    return {"T_o": np.asarray(t_out_series, float)[:n] if len(t_out_series) >= n else np.full(n, float(t_out_series[0] if len(t_out_series) else 10.0)),
            "T_att": np.asarray(t_out_series, float)[:n] if len(t_out_series) >= n else np.full(n, float(t_out_series[0] if len(t_out_series) else 10.0)),
            "S": np.asarray(solar_series, float)[:n] if len(solar_series) >= n else np.full(n, float(solar_series[0] if len(solar_series) else 0.0)),
            "I": (np.asarray(internal, float)[:n] if np.ndim(internal) and len(internal) >= n
                  else np.full(n, float(np.asarray(internal, float).ravel()[0]) if np.ndim(internal) else float(internal))),
            "Qv": np.full(n, float(ventilation)),
            "Iz": np.zeros((n, mc.NZ)),
            "price": np.asarray(price_series, float)[:n] if len(price_series) >= n else np.full(n, 0.30)}


def _fc_ts(f):
    import datetime as _dt
    ts = f.get("datetime", f.get("start", f.get("time")))
    if isinstance(ts, _dt.datetime):
        return ts.timestamp()
    if isinstance(ts, str):
        try:
            return _dt.datetime.fromisoformat(ts).timestamp()
        except ValueError:
            return None
    return float(ts) if isinstance(ts, (int, float)) else None


def outdoor_long(hourly, daily, grid, t_now=None):
    """Outdoor temperature for the 7-day outlook (AppDaemon OutlookMixin.outdoor_long).

    The hourly forecast first; after it the daily max/min as a cosine with the maximum at 15 h; beyond
    every forecast the mean of the last known day. The start is pulled to the measured temperature
    (6 h decay). Returns (T, beyond): beyond marks the steps without any forecast (wider band there).
    """
    import datetime as _dt
    import math as _m
    grid = np.asarray(grid, float)
    pts = {}
    for f in hourly or []:
        t, v = _fc_ts(f), f.get("temperature")
        if t is not None and v is not None:
            pts[t] = float(v)
    last_h = max(pts) if pts else None
    for f in daily or []:
        t, tx, tn = _fc_ts(f), f.get("temperature"), f.get("templow")
        if t is None or tx is None:
            continue
        tx = float(tx)
        tn = float(tn) if tn is not None else tx - 6.0
        day0 = _dt.datetime.fromtimestamp(t).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        for h in range(24):
            th = day0 + h * 3600
            if last_h is not None and th <= last_h:
                continue
            pts.setdefault(th, (tx + tn) / 2 + (tx - tn) / 2 * _m.cos(2 * _m.pi * (h - 15) / 24))
    if not pts:
        base = 10.0 if t_now is None else float(t_now)
        return np.full(len(grid), base), np.ones(len(grid), bool)
    ts = np.array(sorted(pts))
    vs = np.array([pts[t] for t in ts])
    T = np.interp(grid, ts, vs)
    beyond = grid > ts[-1]
    if beyond.any() and (~beyond).sum() >= 96:
        T = np.where(beyond, float(np.mean(T[~beyond][-96:])), T)
    if t_now is not None:
        T = T + (float(t_now) - T[0]) * np.exp(-(grid - grid[0]) / (6 * 3600))
    return T, beyond
