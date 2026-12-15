"""Measured house use (moprecont 1.11).

The battery plan needs the house's electric use per hour. The heat pump, hot water and the car are
planned or forecast separately; what is left (lights, cooking, appliances, the rest) used to be one
fixed number (``base_load_w``, 400 W). With a grid meter and the battery's own power that rest can
be measured:

    house = grid (import - export) - battery (+ = charging) + own solar
    base  = house - heat pump - car

``update`` keeps a profile per hour of the day (an average that adapts over a few days);
``series`` gives it per plan step once every hour has enough samples, else the fixed number.
"""
import time

import numpy as np

HOURS = 24
READY_N = 3            # samples per hour of the day before the profile is used (about a day)
ALPHA_MIN = 0.1        # once warmed up: an hour of the day adapts over ~10 samples (2-3 days)


def house_w(grid_w, battery_w=0.0, pv_w=0.0):
    """The house's own use (W) from the grid meter, the battery (+ = charging) and own solar."""
    if grid_w is None:
        return None
    return max(0.0, float(grid_w) - float(battery_w or 0.0) + float(pv_w or 0.0))


def update(track, house, hp_w=0.0, ev_w=0.0, now=None):
    """Add one measurement of the rest of the house (house - heat pump - car) to the hour-of-day
    profile in ``track`` (a dict kept by the engine). Returns the base (W) or None."""
    if house is None:
        return None
    base = max(0.0, float(house) - float(hp_w or 0.0) - float(ev_w or 0.0))
    h = time.localtime(time.time() if now is None else now).tm_hour
    w = track.setdefault("w", [None] * HOURS)
    n = track.setdefault("n", [0] * HOURS)
    a = max(ALPHA_MIN, 1.0 / (n[h] + 1))
    w[h] = base if w[h] is None else (1 - a) * w[h] + a * base
    n[h] += 1
    track["t"] = time.time() if now is None else now
    return base


def ready(track):
    n = (track or {}).get("n") or []
    return len(n) == HOURS and min(n) >= READY_N


def series(track, grid, default_w=400.0):
    """Base load per step of ``grid`` (epoch per step): the learned hour-of-day profile once every
    hour has READY_N samples, else ``default_w``."""
    g = np.asarray(grid, float)
    if not ready(track):
        return np.full(len(g), float(default_w))
    prof = np.array([float(x) for x in track["w"]])
    hrs = np.array([time.localtime(t).tm_hour for t in g])
    return prof[hrs]


def block(track, default_w=400.0):
    """What the dashboard shows: the profile, whether it is used and how many samples it has."""
    tr = track or {}
    w = tr.get("w") or [None] * HOURS
    return {"used": ready(tr), "default_w": float(default_w),
            "profile_w": [None if x is None else round(float(x)) for x in w],
            "samples_min": min(tr.get("n") or [0]), "now_w": tr.get("now_w"), "house_w": tr.get("house_w")}
