"""Comfort as people feel it (moprecont 1.9): the felt (operative) temperature next to the air
temperature, with a weight the user sets (0 = air only, 1 = fully felt).

Two effects, both small and well known:
- Radiant: the felt temperature is about the mean of the air and the surrounding surfaces. Outer
  walls and windows are colder than the air by (U / h_i) x (T_air - T_out) (h_i = 7.7 W/m²K), so a
  room with a big cold surface feels colder: d_rad = -0.5 x f_ext x (U_ext / 7.7) x (T_air - T_out).
- Humidity: at the same air temperature, humid air feels warmer and dry air cooler, about
  0.02 K per % relative humidity away from 50 % (clipped to 20..80 %).

The correction is applied to the air setpoint: a room that feels 0.4 K colder than its air gets a
0.4 K x weight higher air setpoint (at most 1.5 K either way).
"""
from __future__ import annotations

import math

H_I = 7.7            # W/m²K inside surface resistance
F_EXT = 0.35         # share of a room's surfaces that are outer wall / window
RH_K = 0.02          # K per % RH
MAX_K = 1.5


def u_ext(cfg):
    """Mean U of the outer surfaces from the label values (Control settings: wall Rc, window U);
    defaults for a 1990s house."""
    el = (cfg or {}).get("elements") or {}
    rc = el.get("wall_rc") or (cfg or {}).get("wall_rc")
    uw = el.get("window_u") or (cfg or {}).get("window_u")
    u_wall = 1.0 / (float(rc) + 0.17) if rc else 0.5
    u_win = float(uw) if uw else 2.0
    share = float((cfg or {}).get("window_share") or 0.3)
    return (1.0 - share) * u_wall + share * u_win


def rh_from_absolute(abs_gm3, t_c):
    """Relative humidity (%) from absolute humidity (g/m³) at air temperature t_c."""
    sat = 6.112 * math.exp(17.67 * t_c / (t_c + 243.5)) * 216.74 / (273.15 + t_c)
    return 100.0 * float(abs_gm3) / sat


def correction(t_air, t_out, rh=None, u=0.95, f_ext=F_EXT):
    """Felt minus air temperature (K): radiant part (cold outer surfaces) + humidity part."""
    if t_air is None or t_out is None:
        return 0.0
    d = -0.5 * f_ext * (u / H_I) * max(float(t_air) - float(t_out), 0.0)
    if rh is not None:
        d += RH_K * (min(max(float(rh), 20.0), 80.0) - 50.0)
    return d


def adjust(sp, t_air, t_out, weight, rh=None, u=0.95):
    """(air setpoint, correction) for one room: the air setpoint that makes the felt temperature
    reach ``sp`` with the given weight (0..1)."""
    if sp is None or weight <= 0:
        return sp, 0.0
    d = correction(t_air if t_air is not None else sp, t_out, rh, u)
    shift = max(-MAX_K, min(MAX_K, -float(weight) * d))
    return round(float(sp) + shift, 2), round(d, 2)
