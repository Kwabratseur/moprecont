"""Pure port of the AppDaemon summer-cooling logic (mpc_cooling.py): robust season switch
(EN 16798-1 running mean of daily outdoor means, hysteresis + persist window + calendar
months), non-condensing supply temperature around the indoor dew point, per-zone valve
hysteresis and compressor protection. No Home Assistant imports: the engine feeds
measurements/state in, actuators.py writes climate/number entities (marker-gated).
"""
import math
from datetime import datetime, timezone

import numpy as np

from .core import mpc_core as mc

COOL_DEFAULTS = {
    "enabled": True,
    "climate": None,             # heat-pump climate entity (hvac heat/cool/off)
    "setpoint": None,            # number.* cooling supply setpoint
    "work_mode": None,           # select.* Tuya work mode (primary hvac route)
    "work_heat": "Hot Water + Heating",
    "work_cool": "Hot Water + Cooling",
    "work_off": "Hot Water",
    "t_indoor": None,
    "rh_indoor": None,
    "dew_margin_k": 3.0,
    "supply_min": 12.0,
    "supply_max": 22.0,          # still cools a room of 25 C; at 20 C nearly every muggy day was blocked by its dew point
    "valve_sp_k": 1.5,
    "on_k": 0.7,                 # a room asks for cooling above the comfort limit - on_k
    "off_k": 1.2,                # and stops asking below the limit - off_k
    "min_run_min": 30,
    "min_idle_min": 30,
    "max_swaps_per_day": 6,
    "summer_trm_on": 18.0,
    "summer_trm_off": 15.0,
    "persist_h": 12.0,
    "months": [5, 6, 7, 8, 9],
    "sub_dew_floor": 12.0,
    "sub_dew_helper": None,      # input_boolean allowing sub-dew cooling
    "cv_modus": None,            # input_select Auto/Verwarmen/Koelen/Uit
}


def merge_cooling(user):
    """User block over COOL_DEFAULTS; None/disabled/no climate -> off."""
    if user is None:
        return None
    cfg = dict(COOL_DEFAULTS, **(user or {}))
    if not cfg.get("enabled") or not (cfg.get("climate") or cfg.get("work_mode")):
        return None
    return cfg


def dew_point(t, rh):
    """Indoor dew point (C) from air temperature (C) and RH (%), Magnus formula."""
    if t is None or rh is None:
        return None
    try:
        rh = min(max(float(rh), 1.0), 100.0)
        t = float(t)
    except (TypeError, ValueError):
        return None
    g = math.log(rh / 100.0) + 17.62 * t / (243.12 + t)
    return 243.12 * g / (17.62 - g)


def season_update(daily, now, cfg, summer=False, pending=None):
    """Robust summer/winter switch. daily: {"YYYY-MM-DD": [sum_t_out, n]} (kept <= 10 days).

    Returns (summer, pending, trm). Port of CoolingMixin.season without the HA state store.
    """
    means = [daily[k][0] / daily[k][1] for k in sorted(daily) if daily[k][1]]
    trm = mc.running_mean_outdoor(means) if means else None
    month = datetime.fromtimestamp(now, timezone.utc).month
    # local month is what the user experiences; HA runs in local time zone
    month = datetime.fromtimestamp(now).month
    in_window = not cfg.get("months") or month in cfg["months"]
    want = summer
    if trm is not None:
        if not summer and trm >= float(cfg["summer_trm_on"]) and in_window:
            want = True
        if summer and (trm <= float(cfg["summer_trm_off"]) or not in_window):
            want = False
    if want != summer:
        pend = pending or {}
        if pend.get("to") == want and now - pend.get("t", 0) >= float(cfg["persist_h"]) * 3600:
            pending = None
            summer = want
        elif pend.get("to") != want:               # the wait began when this was first wanted, not at the last cycle
            pending = {"to": want, "t": now}
    else:
        pending = None
    return summer, pending, trm


def cool_supply(dp, cfg, sub_dew=False):
    """Cooling supply temperature (C), or None when cooling is blocked (dew point too high)."""
    if sub_dew:
        return round(min(max(float(cfg["sub_dew_floor"]), float(cfg["supply_min"])),
                         float(cfg["supply_max"])), 1)
    if dp is None or dp + float(cfg["dew_margin_k"]) > float(cfg["supply_max"]) + 0.05:
        return None
    return round(min(max(dp + float(cfg["dew_margin_k"]), float(cfg["supply_min"])),
                     float(cfg["supply_max"])), 1)


def sub_dew_allowed(helper_on, fans_state, fans_min_w=5.0):
    """(allowed, fans_ok): cooling below the dew point needs the helper on and, when a convector-fans
    entity is configured, those fans actually running (switch on or power above fans_min_w)."""
    fans_ok = None
    if fans_state is not False:
        cur = fans_state
        if cur is None:
            fans_ok = None
        elif cur in ("", "unavailable", "unknown"):
            fans_ok = False
        elif cur == "on":
            fans_ok = True
        else:
            try:
                fans_ok = float(cur) >= float(fans_min_w)
            except (TypeError, ValueError):
                fans_ok = False
    return bool(helper_on) and fans_ok is not False, fans_ok


def cooling_decision(cfg, *, now, Tz, upper, dp, sub_dew=False, valves=None, running=False,
                     on_t=0.0, off_t=0.0, swaps=None, sp_base=None, cv_mode="auto"):
    """Cooling branch decision for one cycle. Port of CoolingMixin.summer_control.

    Returns dict: valves {zone_id: bool}, running, supply, hvac ("cool"/"off"/"heat"),
    setpoints {zone_id: C}, swaps, active (summer or hand-cool), blocked, trm-less.
    """
    valves = dict(valves or {})
    swaps = dict(swaps or {})
    Tz = np.asarray(Tz, float)
    upper = np.asarray(upper, float)
    sp_base = np.asarray(sp_base if sp_base is not None else np.full(len(Tz), 21.0), float)
    ov = {"auto": None, "verwarmen": "heat", "koelen": "cool", "uit": "off"}.get(
        str(cv_mode or "auto").lower())
    summer = cfg.get("_summer", False)
    if ov == "off":
        return {"active": True, "hvac": "off", "running": False, "supply": None, "blocked": False,
                "valves": {z: False for z in valves}, "setpoints": {}, "swaps": swaps,
                "reason": "CV-modus handmatig Uit",
                "notes": [("uit", "CV-modus staat handmatig op Uit: de warmtepomp doet alleen nog tapwater")]}
    if ov == "heat":
        # hand heating: the heat pump stays on heating, also in the middle of summer
        return {"active": False, "hvac": "heat", "hand_heat": True, "running": False, "supply": None,
                "blocked": False, "valves": {}, "setpoints": {}, "swaps": swaps,
                "reason": "CV-modus handmatig Verwarmen"}
    if not summer and ov != "cool":
        return {"active": False, "hvac": "heat", "running": False, "supply": None, "blocked": False,
                "valves": valves, "setpoints": {}, "swaps": swaps, "reason": None}
    notes = []
    if ov == "cool" and not summer:
        notes.append(("koelenwinter", "CV-modus staat handmatig op Koelen, buiten het zomerseizoen: op eigen verzoek"))
    supply = cool_supply(dp, cfg, sub_dew)
    blocked = supply is None
    zone_ids = cfg.get("_zone_ids") or [f"z{i}" for i in range(len(Tz))]
    # it stops well below where it started: without that it turns on and off around one temperature, and the switches of a
    # whole day are gone in a few hours
    start_k = float(cfg["on_k"])
    stop_k = max(float(cfg["off_k"]), start_k + .3)
    for z, zid in enumerate(zone_ids):
        if z >= len(Tz) or not np.isfinite(Tz[z]) or z >= len(upper) or not np.isfinite(upper[z]):
            valves[zid] = False
            continue
        if Tz[z] > upper[z] - start_k:
            valves[zid] = True
        elif Tz[z] < upper[z] - stop_k:
            valves[zid] = False
    need = any(valves.values()) and not blocked
    key = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    if swaps.get("d") != key:
        swaps = {"d": key, "n": 0}
    cap_ok = swaps.get("n", 0) < int(cfg["max_swaps_per_day"])
    # dewpoint-blocked stop is a safety stop (always allowed); a comfort stop respects the cap
    if running and (blocked or (not need and now - on_t >= float(cfg["min_run_min"]) * 60 and cap_ok)):
        running = False
        off_t = now
        swaps["n"] = swaps.get("n", 0) + 1
        if blocked:
            notes.append(("dewpoint", f"Koelen gestopt: dauwpunt te hoog voor niet-condenserend koelen"
                                      + (f" (dauwpunt {dp:.1f} °C)" if dp is not None else "")))
    if (not running) and need and not blocked \
            and now - off_t >= float(cfg["min_idle_min"]) * 60 \
            and swaps.get("n", 0) < int(cfg["max_swaps_per_day"]):
        running = True
        on_t = now
        swaps["n"] = swaps.get("n", 0) + 1
    setpoints = {}
    for z, zid in enumerate(zone_ids):
        if z >= len(Tz):
            continue
        if valves.get(zid):
            # above the room, whatever it is there: a thermostat set below its room shuts the valve (its own maximum is kept
            # when this is written)
            v = round(float(np.clip(Tz[z] + float(cfg["valve_sp_k"]), 15.0, 32.0)), 1)
        else:
            v = round(float(np.clip(sp_base[z] if z < len(sp_base) else 21.0, 15.0, 25.0)), 1)
        setpoints[zid] = v
    if running and sub_dew:
        notes.append(("subdew", f"Koelt onder het dauwpunt (aanvoer tot {supply:.1f} °C): "
                                "veronderstelt draaiende ventilatoren op de convectoren"))
    return {"active": True, "notes": notes, "hvac": "cool" if running else "off", "running": running,
            "supply": supply, "blocked": blocked, "valves": valves, "setpoints": setpoints,
            "swaps": swaps, "on_t": on_t, "off_t": off_t,
            "reason": "dauwpunt te hoog" if blocked else ("koelen" if running else "geen koelvraag")}
