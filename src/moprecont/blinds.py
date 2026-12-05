"""Pure port of the AppDaemon blinds logic (mpc_actuators.py BLIND_DEFAULTS, daylight,
blind_model's write side). No Home Assistant imports: engine feeds grid/readings in,
actuators.py writes cover/set_cover_position (only when the marker switch is on).
"""
import math
from datetime import datetime, timezone

import numpy as np

BLIND_DEFAULTS = {
    "entity": None,
    "toggle": None,
    "zone": None,
    "levels": [0, 25, 50, 75, 100],
    "min_day": 100,            # in daylight open, unless it is a warm day (shade_tout)
    "shade_tout": 15.0,        # daytime shading only when the day's max outdoor temp exceeds this
    "min_move_minutes": 60,    # at least this long between two MPC moves in daylight
    "night_closed": True,      # closed after sunset, open after sunrise
    "override_hours": 4,
}


def merge_blinds(user):
    if user is None:
        return None
    cfg = dict(BLIND_DEFAULTS, **(user or {}))
    if not cfg.get("entity"):
        return None
    return cfg


def daylight(grid, lat=52.2, lon=6.9):
    """Sun above the horizon (simple solar position), per grid step. Port of daylight()."""
    lat = math.radians(float(lat))
    lon = float(lon)
    out = np.zeros(len(grid), bool)
    for k, t in enumerate(np.asarray(grid, float) + 900 / 2):
        d = datetime.fromtimestamp(t, timezone.utc)
        n = d.timetuple().tm_yday
        decl = math.radians(23.44) * math.sin(2 * math.pi * (284 + n) / 365)
        hour = d.hour + d.minute / 60 + lon / 15
        ha = math.radians(15 * (hour - 12))
        el = math.asin(math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha))
        out[k] = el > math.radians(-2)
    return out


def blind_decision(cfg, *, now, day, tmax_today=None, cur=None, override_until=0.0,
                   last_move=0.0, active=True):
    """Cover position to write now, whether it is a fixed night/day transition, and why.

    Returns (position|None, fixed, reason). None = leave the blinds alone.
    Night -> closed (privacy), normal day -> open; only on a warm day (day max outdoor >
    shade_tout) may the blinds shade (position 0), at most once per min_move_minutes.
    """
    if not cfg:
        return None, True, None
    night_pos = 0.0 if cfg.get("night_closed", True) else 100.0
    base = 100.0 if day else night_pos
    warm = tmax_today is not None and float(tmax_today) > float(cfg.get("shade_tout", 15.0))
    fixed = not (day and warm)
    if now < float(override_until) and cur is not None:
        return float(cur), True, "handmatig bediend"
    if not active:
        return (float(cur) if cur is not None else base), True, "zonwering niet onder MPC"
    if fixed:
        return base, True, "nacht/dag stand"
    calm = now - float(last_move) >= float(cfg.get("min_move_minutes", 60)) * 60
    if calm and (cur is None or abs(float(cur) - 0.0) >= 5):
        return 0.0, False, "zonwering (warme dag)"
    return None, False, "beweegt niet (min_move_minutes)"


def blind_model(cfg, grid, T_o, zone_index, *, cur=None, override_until=0.0, writes=True,
                lat=52.2, lon=6.9):
    """Blinds model for the optimiser (AppDaemon blind_model).

    Night: closed (privacy, night_closed). A cold day: open all daylight (sun on the windows is a gain).
    Only on a warm day (forecast maximum above shade_tout) may the optimiser choose a daylight position
    from ``levels``; moves cost w_move_blind in the plan. A manual move fixes the current position until
    the override ends; without MPC writing the first half hour stays as it is.
    """
    import datetime as _dt
    grid = np.asarray(grid, float)
    day = daylight(grid, lat, lon)
    night_pos = 0.0 if cfg.get("night_closed", True) else 100.0
    base = np.where(day, 100.0, night_pos)
    dates = [_dt.date.fromtimestamp(float(t)) for t in grid]
    tmax = {}
    for d, v in zip(dates, T_o):
        tmax[d] = max(tmax.get(d, -99.0), float(v))
    close_ok = np.array([tmax[d] > float(cfg.get("shade_tout", 15.0)) for d in dates])
    fixed = np.where(day & close_ok, np.nan, base)
    reason = None
    now = float(grid[0])
    if now < float(override_until) and cur is not None:
        fixed[grid < float(override_until)] = float(cur)
        reason = "handmatig bediend"
    elif not writes and cur is not None:
        fixed[:2] = float(cur)
    return {"zone": int(zone_index), "levels": [float(x) for x in cfg.get("levels") or [0, 25, 50, 75, 100]],
            "base": base, "fixed": fixed, "fc": float(cfg.get("fc_closed", 0.65)),
            "dH": float(cfg.get("dH_closed", 0.0)), "day": day, "close_ok": close_ok,
            "min_day": float(cfg.get("min_day", 100)), "current": cur, "reason": reason}
