"""Side-by-side with other energy tools that run next to HeatMind (HAEO's battery schedule, HAFO's
load forecasts): read their forecast attributes onto HeatMind's hourly battery grid and say how far
apart they are. Read-only; nothing here steers anything.

Config (all optional):
    compare_battery_soc: sensor.battery_state_of_charge    # HAEO: planned charge (% or kWh), forecast attr
    compare_load: [sensor.electricity_meter_power_consumption_forecast, ...]   # HAFO: summed (kW or W)
    compare_cost: sensor.grid_net_cost                      # HAEO: its expected cost over its horizon (€)
"""
import numpy as np

from .price import _ts


def _items(attrs):
    fc = (attrs or {}).get("forecast")
    if isinstance(fc, dict):        # {iso: value}
        return [(_ts(k), v) for k, v in fc.items()]
    out = []
    for it in fc or []:
        if not isinstance(it, dict):
            continue
        t = _ts(it.get("time") or it.get("datetime") or it.get("start") or it.get("period_start"))
        v = it.get("value", it.get("native_value", it.get("state")))
        out.append((t, v))
    return out


def hourly(st, t0, H):
    """The entity's forecast on the hours t0, t0+1h, ... (the last value at or before each hour;
    NaN before its first point or when there is none). kW is scaled to W, a ratio 0..1 kept."""
    if st is None:
        return None
    pts = []
    for t, v in _items(getattr(st, "attributes", {}) or {}):
        try:
            pts.append((float(t), float(v)))
        except (TypeError, ValueError):
            continue
    if not pts:
        return None
    pts.sort()
    ts = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts])
    unit = str((getattr(st, "attributes", {}) or {}).get("unit_of_measurement") or "").lower()
    if unit == "kw":
        vs = vs * 1000.0
    grid = float(t0) + np.arange(H) * 3600.0
    idx = np.searchsorted(ts, grid + 1.0, side="right") - 1
    out = np.where(idx >= 0, vs[np.clip(idx, 0, None)], np.nan)
    out[grid > ts[-1] + 3600.0] = np.nan            # past its horizon
    return out


def unit_of(st):
    return str((getattr(st, "attributes", {}) or {}).get("unit_of_measurement") or "").lower()


def compare(get_st, cfg, t0, bp, cap_kwh):
    """{soc: {...}, load: {...}, cost: {...}} or None when nothing is configured."""
    H = len(bp.get("soc_kwh") or bp.get("buy_h") or [])
    if not H or t0 is None:
        return None
    out = {}
    e = cfg.get("compare_battery_soc")
    if e:
        st = get_st(e)
        other = hourly(st, t0, H)
        if other is not None:
            pct = unit_of(st) == "%" or (np.nanmax(other) <= 100.0 and cap_kwh and np.nanmax(other) > cap_kwh)
            other_kwh = other / 100.0 * cap_kwh if pct else other
            mine = np.asarray(bp.get("soc_kwh") or [np.nan] * H, float)[:H]
            ok = np.isfinite(other_kwh) & np.isfinite(mine)
            out["soc"] = {"entity": e, "kwh": [None if not np.isfinite(v) else round(float(v), 2) for v in other_kwh],
                          "hours": int(ok.sum()),
                          "mean_abs_diff_kwh": round(float(np.mean(np.abs(other_kwh[ok] - mine[ok]))), 2) if ok.any() else None,
                          "same_direction": round(float(np.mean(np.sign(np.diff(other_kwh[ok])) == np.sign(np.diff(mine[ok])))), 2)
                          if ok.sum() > 2 else None}
    loads = cfg.get("compare_load")
    if loads:
        ents = [loads] if isinstance(loads, str) else list(loads)
        series = [hourly(get_st(x), t0, H) for x in ents]
        series = [s for s in series if s is not None]
        if series:
            tot = np.sum(np.vstack(series), axis=0)            # NaN where any is missing
            mine = np.asarray(bp.get("load_h") or [np.nan] * H, float)[:H]
            ok = np.isfinite(tot) & np.isfinite(mine)
            k24 = ok & (np.arange(H) < 24)
            out["load"] = {"entities": ents, "w": [None if not np.isfinite(v) else round(float(v)) for v in tot],
                           "hours": int(ok.sum()),
                           "kwh_24h_other": round(float(tot[k24].sum()) / 1000.0, 1) if k24.any() else None,
                           "kwh_24h_heatmind": round(float(mine[k24].sum()) / 1000.0, 1) if k24.any() else None,
                           "mean_abs_diff_w": round(float(np.mean(np.abs(tot[ok] - mine[ok])))) if ok.any() else None}
    e = cfg.get("compare_cost")
    if e:
        st = get_st(e)
        try:
            out["cost"] = {"entity": e, "eur": round(float(st.state), 2)}
        except (AttributeError, TypeError, ValueError):
            pass
    return out or None
