"""Pure port of the AppDaemon price-aware DHW/boiler logic (mpc_price.py BoilerMixin):
comfort floor after a big tap-water draw, price-rank bands over a window, very-cheap
override, min_move_minutes write throttle. No Home Assistant imports.
"""
import numpy as np

DHW_DEFAULTS = {
    "entity": None,            # number.* boiler setpoint
    "toggle": None,            # input_boolean; MPC writes only when on (and marker on)
    "min": 45.0,
    "max": 60.0,
    "tank": None,              # tank temperature sensor
    "comfort_floor_c": 50.0,
    "comfort_after_h": 2.0,
    "comfort_drop_k": 10.0,
    "comfort_watch_h": 1.0,
    "bands": [[0.15, 60.0], [0.35, 55.0], [0.65, 50.0], [0.85, 47.0], [1.01, 45.0]],
    "very_cheap": 0.05,
    "window_h": 24,
    "min_move_minutes": 60,
}


def merge_dhw(user):
    if user is None:
        return None
    cfg = dict(DHW_DEFAULTS, **(user or {}))
    if not cfg.get("entity"):
        return None
    return cfg


def comfort_until(tank_grid, tank_vals, cfg, now, prev_until=0.0):
    """Comfort floor deadline after a big tap-water draw.

    tank_grid/tank_vals: samples in the last comfort_watch_h hours. Returns (until, drop):
    the biggest peak-to-trough fall >= comfort_drop_k sets until = t_of_trough + comfort_after_h.
    Port of BoilerMixin.dhw_comfort (recorder replaced by caller-supplied samples).
    """
    until = float(prev_until or 0.0)
    drop = 0.0
    g = np.asarray(tank_grid, float)
    v = np.asarray(tank_vals, float)
    v = np.where((v >= 5.0) & (v <= 95.0), v, np.nan)   # sensor glitches out
    good = np.isfinite(v)
    if good.sum() >= 6:
        g, v = g[good], v[good]
        drops = np.maximum.accumulate(v) - v
        j = int(np.argmax(drops))
        drop = float(drops[j])
        if drop >= float(cfg["comfort_drop_k"]):
            until = max(until, float(g[j]) + 900 + float(cfg["comfort_after_h"]) * 3600)
    return until, drop


def boiler_plan(grid, price, cfg, comfort_until_ts=0.0):
    """Boiler setpoint per hour for the coming 24 h: (epoch_s, setpoint, rank) per hour.

    rank = share of the following window_h hours that is cheaper than now; the bands map
    rank -> temperature; at/below very_cheap always the max. The comfort floor lifts the
    setpoint while it applies. Port of BoilerMixin.dhw_plan.
    """
    price = np.asarray(price, float)
    n_win = int(float(cfg["window_h"]) * 4)
    out = []
    for k in range(0, min(len(grid), 96), 4):
        win = price[k:k + n_win]
        if len(win) < 48:
            break
        p = float(np.mean(price[k:k + 4]))
        rank = float(np.mean(win < p - 1e-6))
        sp = float(cfg["min"])
        for lim, val in cfg["bands"]:
            if rank < lim:
                sp = float(val)
                break
        if p <= float(cfg["very_cheap"]):
            sp = float(cfg["max"])
        out.append((int(grid[k]), float(np.clip(sp, float(cfg["min"]), float(cfg["max"]))), round(rank, 2)))
    if out and comfort_until_ts > float(out[0][0]):
        floor_c = float(cfg["comfort_floor_c"])
        out = [(t, max(s, floor_c) if t < comfort_until_ts else s, r) for t, s, r in out]
    return out


def boiler_write(plan, cfg, *, now, last_write=0.0, comfort_until_ts=0.0, cur=None):
    """Decide the boiler write for this cycle.

    Returns (sp|None, reason, allowed). No write when the change is < 0.5 K; at most one
    write per min_move_minutes — except the comfort floor, which may write immediately.
    """
    if not plan:
        return None, "geen plan", False
    t, sp, rank = plan[0]
    if cur is not None and abs(float(cur) - sp) < 0.5:
        return None, "verschil < 0.5 K", False
    comfort = comfort_until_ts > now
    if not comfort and now - float(last_write) < float(cfg["min_move_minutes"]) * 60:
        return None, "min_move_minutes", False
    price_why = (f"nu goedkoper dan {round((1 - rank) * 100)}% van de komende "
                 f"{int(float(cfg['window_h']))}u" if rank < 0.5 else
                 f"nu duurder dan {round(rank * 100)}% van de komende {int(float(cfg['window_h']))}u")
    if comfort:
        why = f"comfortvloer {float(cfg['comfort_floor_c']):.0f} C na tapwater ({price_why})"
    else:
        why = price_why
    return sp, why, True


def tank_profile(week):
    """Learned boiler behaviour from the 8-day dataset: per hour of the day the mean temperature drop
    per 15 min while not loading (tap water + standing loss), the rise per 15 min while loading, and
    the hysteresis (setpoint minus tank temperature at which the heat pump starts loading)."""
    import time as _t
    out = {"drop": [0.15] * 24, "rise": 2.5, "hyst": 5.0, "n": 0}
    if not week or "tank" not in week:
        return out
    g = np.asarray(week["grid"], float)
    T = np.asarray(week["tank"], float)
    frac = np.asarray(week.get("dhw_frac", week.get("dhw", np.zeros(len(g)))), float)
    frac = np.nan_to_num(frac)
    d = np.diff(T)
    ok = np.isfinite(d)
    idle = ok & (frac[1:] < 0.1) & (frac[:-1] < 0.1)
    load = ok & (frac[1:] > 0.5)
    hrs = np.array([_t.localtime(float(t)).tm_hour for t in g[1:]])
    drop = []
    for h in range(24):
        m = idle & (hrs == h)
        drop.append(round(float(max(0.0, -np.mean(d[m]))), 3) if m.sum() >= 4 else None)
    known = [v for v in drop if v is not None]
    base = float(np.median(known)) if known else 0.15
    out["drop"] = [v if v is not None else base for v in drop]
    if load.sum() >= 3:
        r = d[load]
        r = r[r > 0]
        if len(r):
            out["rise"] = round(float(np.median(r)), 2)
    sp = week.get("tank_sp")
    if sp is not None:
        starts = np.where((frac[1:] > 0.5) & (frac[:-1] < 0.1))[0]
        gaps = [float(sp[i] - T[i]) for i in starts if np.isfinite(sp[i]) and np.isfinite(T[i])]
        gaps = [v for v in gaps if 0.0 < v < 20.0]
        if gaps:
            out["hyst"] = round(float(np.median(gaps)), 1)
    out["n"] = int(idle.sum())
    return out


def tank_forecast(grid, tank_now, sp_series, prof):
    """Expected boiler temperature per step: it cools by the learned drop for that hour, and the heat
    pump reloads it to the setpoint (at the learned rise) once it falls ``hyst`` below the setpoint."""
    import time as _t
    if tank_now is None or not np.isfinite(tank_now):
        return None
    T = float(tank_now)
    loading = False
    out = []
    for k, t in enumerate(grid):
        sp = float(sp_series[min(k, len(sp_series) - 1)])
        if not loading and T < sp - prof["hyst"]:
            loading = True
        if loading:
            T = min(sp, T + prof["rise"])
            if T >= sp - 1e-6:
                loading = False
        else:
            T -= prof["drop"][_t.localtime(float(t)).tm_hour]
        out.append(round(T, 1))
    return out
