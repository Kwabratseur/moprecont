"""Split-unit / direct-expansion airco as a cooling actuator (extension of cooling.py).

cooling.py drives hydronic cooling through the heat pump (chilled water above the dew point).
Many homes cool with one or more airco split units instead: no water circuit, no dew-point
limit (the unit dehumidifies), but a capacity limit and an EER that falls with outdoor
temperature. This module is the pure decision core for that path: per-unit on/off with the
same hysteresis and compressor protection as the hydronic branch, plus the electric power
model. The engine/HA layer maps the result onto climate entities (setpoint + hvac mode).

Units: [{"zone": "living", "cap_w": 3500.0, "eer": 4.0}, ...] — zone is the room id the unit
cools (must be a configured zone), cap_w the nominal cooling capacity, eer the nominal EER.
"""
import numpy as np

SPLIT_DEFAULTS = {
    "units": [],               # [{"zone": id, "cap_w": W, "eer": -}]
    "on_k": 0.5,               # start cooling when Tz > upper - on_k
    "off_k": 1.5,              # stop when Tz < upper - off_k
    "min_run_min": 30,
    "min_idle_min": 30,
    "max_swaps_per_day": 6,
    "eer_derate_per_k": 0.03,  # EER loss per K above eer_ref_t
    "eer_ref_t": 35.0,
    "sp_min": 16.0,
    "sp_max": 26.0,
    "sp_margin_k": 0.5,        # cooling setpoint below the zone temperature when on
}


def merge_split(user):
    """User block over SPLIT_DEFAULTS; empty/disabled -> None (no split units)."""
    if not user:
        return None
    cfg = dict(SPLIT_DEFAULTS, **(user or {}))
    units = [u for u in (cfg.get("units") or []) if u.get("zone") and float(u.get("cap_w", 0)) > 0]
    if not units or not cfg.get("enabled", True):
        return None
    cfg["units"] = units
    return cfg


def eer(cfg, t_out, base_eer=4.0):
    """Effective EER at outdoor temperature t_out (C), linear derate above the reference."""
    derate = 1.0 - float(cfg["eer_derate_per_k"]) * max(0.0, float(t_out) - float(cfg["eer_ref_t"]))
    return max(0.5, float(base_eer) * derate)


def split_power(cfg, on, t_out):
    """Electric power (W) of the units that are on, at outdoor temperature t_out.

    on: {zone: bool}; each running unit draws its capacity over its own (derated) EER.
    """
    if not cfg:
        return 0.0
    p = 0.0
    for u in cfg["units"]:
        if on.get(u["zone"]):
            p += float(u["cap_w"]) / eer(cfg, t_out, u.get("eer", 4.0))
    return p


def split_decision(cfg, *, Tz, upper, zone_ids, running=None, on_t=0.0, off_t=0.0,
                   swaps=None, sp_base=None, now=0.0):
    """One-cycle decision for the split units. Mirrors cooling_decision's hysteresis and
    compressor protection, without the dew-point block (split units dehumidify).

    Returns dict: on {zone: bool}, running {zone: bool}, setpoints {zone_id: C},
    swaps, on_t, off_t, notes.
    """
    running = dict(running or {})
    swaps = dict(swaps or {})
    Tz = np.asarray(Tz, float)
    upper = np.asarray(upper, float)
    sp_base = np.asarray(sp_base if sp_base is not None else np.full(len(Tz), 24.0), float)
    on, notes = {}, []
    idx = {zid: z for z, zid in enumerate(zone_ids)}
    for u in cfg["units"]:
        zid = u["zone"]
        if zid not in idx:
            notes.append(("split_unknown_zone", f"split-unit zone '{zid}' is geen geconfigureerde zone"))
            continue
        z = idx[zid]
        if not np.isfinite(Tz[z]) or not np.isfinite(upper[z]):
            on[zid] = False
        elif Tz[z] > upper[z] - float(cfg["on_k"]):
            on[zid] = True
        elif Tz[z] < upper[z] - float(cfg["off_k"]):
            on[zid] = False
        else:
            on[zid] = bool(running.get(zid))
    key = str(int(now // 86400))
    if swaps.get("d") != key:
        swaps = {"d": key, "n": 0}
    for zid in on:
        was, is_ = bool(running.get(zid)), on[zid]
        if was == is_:
            continue
        if swaps.get("n", 0) >= int(cfg["max_swaps_per_day"]):
            on[zid] = was          # daily swap cap reached: no switch in either direction
            continue
        if was and not is_:
            if now - on_t >= float(cfg["min_run_min"]) * 60:
                on[zid] = False
                off_t = now
                swaps["n"] = swaps.get("n", 0) + 1
            else:
                on[zid] = was
        elif not was and is_:
            if now - off_t >= float(cfg["min_idle_min"]) * 60:
                on[zid] = True
                on_t = now
                swaps["n"] = swaps.get("n", 0) + 1
            else:
                on[zid] = was
    setpoints = {}
    for z, zid in enumerate(zone_ids):
        if z >= len(Tz):
            continue
        if on.get(zid):
            v = float(np.clip(Tz[z] - float(cfg["sp_margin_k"]), float(cfg["sp_min"]), float(cfg["sp_max"])))
        else:
            v = float(np.clip(sp_base[z] if z < len(sp_base) else 24.0, float(cfg["sp_min"]), float(cfg["sp_max"])))
        setpoints[zid] = round(v, 1)
    return {"on": on, "running": on, "setpoints": setpoints, "swaps": swaps,
            "on_t": on_t, "off_t": off_t, "notes": notes}


def precool_now(price, horizon=96):
    """Pre-cool with split units only in the cheaper half of the coming day: an airco that pre-cools
    at the evening peak pays the most for the same cooling. Unknown prices: pre-cool (old behaviour)."""
    pr = np.asarray(price if price is not None else [], float)[:horizon]
    pr = pr[np.isfinite(pr)]
    if pr.size < 8:
        return True
    return bool(pr[0] <= np.median(pr))
