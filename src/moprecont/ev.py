"""Pure EV charge-plan parsing (AppDaemon MPCEngine.ev_plan): the HAEO forecast attribute
([{"time": iso, "value": kW}, ...]) resampled to W per MPC step. Plan data only — the
charger itself is driven by HAEO, MPC never writes to it (same as the AppDaemon app).
"""
from datetime import datetime

import numpy as np

from .core import mpc_core as mc


def parse_time(s):
    """Epoch seconds of a number, datetime or ISO-8601 string; None when unparseable."""
    if isinstance(s, (int, float)):
        return float(s)
    if isinstance(s, datetime):
        return s.timestamp()
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def ev_plan(forecast_attr, grid):
    """W per grid step from the HAEO forecast attribute; NaN where no plan covers the step."""
    pts = []
    for f in (forecast_attr or []):
        t = parse_time(f.get("time")) if isinstance(f, dict) else None
        try:
            v = float(f.get("value")) * 1000.0
        except (TypeError, ValueError, AttributeError):
            v = None
        if t is not None and v is not None:
            pts.append((t, v))
    if not pts:
        return np.full(len(grid), np.nan)
    return mc.resample_steps(sorted(pts), grid, mc.DT)
