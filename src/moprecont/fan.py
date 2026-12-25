"""Pure port of the AppDaemon fan/CO2 logic (mpc_actuators.py FAN_DEFAULTS, fan_need_base,
fan_floor, fan_guard, fan_model's write side). No Home Assistant imports: the engine feeds
live readings in, actuators.py writes the result (only when the marker switch is on).
"""
import numpy as np

FAN_DEFAULTS = {
    "entity": None,
    "toggle": None,
    "levels": [20, 35, 50, 75, 100],
    "qv_per_pct": None,        # m3/h per %; null = default curve (a=0, b=1.89)
    "qv_offset": 0.0,
    "co2": None,               # CO2 sensor that sees the house air (planning model)
    "co2_guard": [],           # room sensors: above co2_guard_ppm the fan goes to 100 % at once
    "co2_guard_ppm": 1200,
    "rh_guard": None,          # bathroom humidity minus indoor humidity (%)
    "rh_guard_delta": 10.0,
    "demand": None,            # own fan-demand sensor (%); at/above demand_guard MPC follows with 100 %
    "demand_guard": 99,
    "cool_max_pct": 75,        # in the cooling season cool outdoor air may turn the fan up to this level
    "override_minutes": 60,    # a manual change: MPC leaves the fan alone this long
    "volume": 268.0,
    "infiltration": 45.0,      # m3/h
    "co2_out": 420.0,
}


def merge_fan(user):
    """User block over FAN_DEFAULTS; None (or no entity) disables the fan."""
    if user is None:
        return None
    cfg = dict(FAN_DEFAULTS, **(user or {}))
    g = cfg.get("co2_guard") or []
    cfg["co2_guard"] = [g] if isinstance(g, str) else list(g)
    if not cfg.get("entity"):
        return None
    return cfg


def fan_need_base(levels, a, b, E, target, qinf, cout):
    """Smallest fan level whose flow keeps the CO2 source E under the target (per step).

    Qv = a + b*pct; need = E / (target - cout) - qinf. Port of mpc_actuators.fan_need_base.
    """
    levels = sorted(float(x) for x in levels)
    qv = [max(float(a), 0.0) + float(b) * float(x) for x in levels]
    need = np.asarray(E, float) / max(float(target) - float(cout), 100.0) - float(qinf)
    idx = np.clip(np.searchsorted(qv, need, side="left"), 0, len(levels) - 1)
    return np.asarray(levels, float)[idx]


def fan_floor(cfg, demand=None, rh=None, co2_vals=()):
    """(100.0, reason) while a hard ventilation need is active, else (None, None).

    Thresholds are exactly the guards of the AppDaemon fan_floor.
    """
    if demand is not None and demand >= float(cfg.get("demand_guard", 99)):
        return 100.0, f"eigen ventilatielogica vraagt {demand:.0f} %"
    if rh is not None and rh > float(cfg.get("rh_guard_delta", 10.0)):
        return 100.0, f"badkamer vochtig (+{rh:.0f} %)"
    hi = [float(v) for v in co2_vals if v is not None and float(v) < 4900]
    if hi and max(hi) > float(cfg.get("co2_guard_ppm", 1200)):
        return 100.0, f"CO2 {max(hi):.0f} ppm"
    return None, None


def fan_decision(cfg, *, now, cur=None, demand=None, rh=None, co2_vals=(), E=None,
                 target=1000.0, override_until=0.0, active=True):
    """Fan level to write now, and why. None = leave the fan alone.

    Manual change (override_until) wins; then the hard-need floor; when the fan is not
    under MPC control (toggle off / shadow) the current level is kept; otherwise the
    smallest level that covers the current CO2 source E.
    """
    if not cfg:
        return None, None
    if now < float(override_until) and cur is not None:
        return float(cur), "handmatig gewijzigd"
    val, why = fan_floor(cfg, demand, rh, co2_vals)
    if val is not None:
        return val, why
    if not active:
        return (float(cur) if cur is not None else None), "fan niet onder MPC"
    a = float(cfg.get("qv_offset") or 0.0)
    b = float(cfg.get("qv_per_pct") or 1.89)
    e = float(E) if E is not None else 15000.0
    base = fan_need_base(cfg.get("levels") or FAN_DEFAULTS["levels"], a, b, [e], target,
                         float(cfg.get("infiltration", 45.0)), float(cfg.get("co2_out", 420.0)))[0]
    return float(base), "CO2-behoefte"


FAN_MODEL_DEFAULTS = {"power_w": 40.0, "levels": [20, 35, 50, 75, 100]}


def emission_profile(grid, week_grid, E_week, default=15000.0):
    """CO2 source E (ppm·m³/h) for the horizon: last week's value at the same time; where that is
    unknown the median of the same hour of the day over the week (a whole-week median carried daytime
    occupancy into the night and drove the night fan up); default without data."""
    import time as _t
    grid = np.asarray(grid, float)
    if week_grid is None or E_week is None or not np.isfinite(E_week).any():
        return np.full(len(grid), float(default))
    g = np.asarray(week_grid, float)
    E_week = np.asarray(E_week, float)
    idx = np.round((grid - 7 * 86400 - g[0]) / 900).astype(int)
    ok = (idx >= 0) & (idx < len(g))
    E = np.full(len(grid), np.nan)
    E[ok] = E_week[idx[ok]]
    wh = np.array([_t.localtime(float(t)).tm_hour for t in g])
    med = float(np.nanmedian(E_week))
    med_h = np.array([float(np.nanmedian(E_week[(wh == h) & np.isfinite(E_week)])) if
                      ((wh == h) & np.isfinite(E_week)).any() else med for h in range(24)])
    gh = np.array([_t.localtime(float(t)).tm_hour for t in grid])
    return np.where(np.isfinite(E), E, med_h[gh])


def co2_model(cfg, C0, E):
    """CO2 model of the house for the optimiser, or None without a plausible reading."""
    if C0 is None or not (300 < float(C0) < 5000):
        return None
    return {"C0": float(C0), "E": np.asarray(E, float), "qinf": float(cfg.get("infiltration", 45.0)),
            "V": float(cfg.get("volume", 268.0)), "cout": float(cfg.get("co2_out", 420.0))}


def fan_curve(cfg, fan_fit=None):
    """(a, b) of Qv = a + b·pct: the fitted curve, else the configured one, else the default."""
    if fan_fit and fan_fit.get("b"):
        return float(fan_fit["a"]), float(fan_fit["b"])
    return float(cfg.get("qv_offset") or 0.0), float(cfg.get("qv_per_pct") or 1.89)


def fan_model(cfg, grid, co2, target, *, cur=None, fixed_val=None, fixed_until=0.0, writes=True,
              fan_fit=None, cooling=False):
    """Fan model for the optimiser (AppDaemon fan_model).

    The base per step is the smallest level that keeps the CO2 source under the target. A guard or a
    manual change fixes the steps until it ends; without MPC writing (shadow, switch off) the first
    hour stays at the current level. The fan only follows the CO2 need and the guards push it UP: left
    free, the optimiser used it as a cooling knob and blew heated air outside all night.
    In the season of ``cooling`` there is no heated air to lose. The plan may then turn the fan up, to ``cool_max_pct``,
    when the air outside is cooler than the rooms; never below what the CO2 needs (``least``).
    """
    grid = np.asarray(grid, float)
    a, b = fan_curve(cfg, fan_fit)
    levels = [float(x) for x in (cfg.get("levels") or FAN_MODEL_DEFAULTS["levels"])]
    if co2 is not None:
        E = np.where(np.isfinite(co2["E"]), co2["E"], 15000.0)
        base = fan_need_base(levels, a, b, E, target, co2["qinf"], co2["cout"])
    else:
        base = np.full(len(grid), float(min(levels)))
    fixed = np.full(len(grid), np.nan)
    if fixed_val is not None:
        fixed[grid < max(float(fixed_until), float(grid[0]) + 900)] = float(fixed_val)
    elif not writes and cur is not None:
        fixed[:4] = float(cur)
    least = None
    if cooling:
        most, least = float(cfg.get("cool_max_pct") or 75), base
        levels = [x for x in levels if x <= most] or [min(levels)]
    else:
        fixed = np.where(np.isnan(fixed), base, fixed)
    return {"levels": levels, "base": base, "least": least, "fixed": fixed, "qv_a": a, "qv_b": b,
            "power_w": float(cfg.get("power_w", FAN_MODEL_DEFAULTS["power_w"])), "current": cur}
