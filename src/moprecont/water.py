"""Whole-house water meter: draws, hot-water share, leak detection and a DHW / heating COP split.

One meter on the cold-water inlet sees every litre, including what later leaves the hot-water
tank (the tank refills from the same inlet). Correlating the draws with the tank temperature
tells how much of a draw was hot water:

    V_hot ≈ V_tank · ΔT_tank / (T_tank − T_cold)        (capped at the draw volume)

and the heat that has to be put back is Q = V_hot · ρc · (T_tank − T_cold). Divided by the heat
pump's electricity while it loads the tank this gives a measured DHW COP, so the space-heating COP
no longer has to absorb the boiler runs.

Everything here is pure (numpy only): the host feeds samples, these functions read them.
A missing meter means every function returns an empty/neutral result.

Meter kinds (auto-detected from the unit):
    cumulative: 'm³', 'L', 'gal'         (total_increasing meter: volume per interval = difference)
    rate:       'L/min', 'L/h', 'm³/h'   (flow: volume per interval = rate · dt)
"""
from __future__ import annotations

import math

RHO_C = 4.186          # kJ per litre per kelvin
KEEP_S = 8 * 86400     # sample history (night baselines need a few nights)

DEFAULTS = {
    "tank_l": 200.0,          # tank volume (L)
    "cold_c": 10.0,           # inlet water temperature (°C)
    "draw_min_l": 0.2,        # below this per interval: no flow (meter noise)
    "leak_hours": 2.0,        # flow in every interval for this long: continuous leak
    "leak_night_lph": 1.0,    # smallest night hour above this on `leak_nights` nights: small leak
    "leak_nights": 3,
    "night_hours": (2, 5),    # local hours [from, to) for the night baseline
    "tank_loss_w": 60.0,      # standing loss of the tank (W) for the DHW energy balance
}

_CUM = {"m³": 1000.0, "m3": 1000.0, "l": 1.0, "L": 1.0, "gal": 3.785}
_RATE = {"l/min": 1.0 / 60.0, "L/min": 1.0 / 60.0, "l/h": 1.0 / 3600.0, "L/h": 1.0 / 3600.0,
         "m³/h": 1000.0 / 3600.0, "m3/h": 1000.0 / 3600.0}


def merge(user):
    """Water config with defaults, or None without a meter entity ({'entity': ...})."""
    if not user or not user.get("entity"):
        return None
    return dict(DEFAULTS, **user)


def kind(unit):
    """'cumulative', 'rate' or None for a meter unit."""
    u = (unit or "").strip()
    if u in _CUM or u.lower() in _CUM:
        return "cumulative"
    if u in _RATE or u.lower() in _RATE:
        return "rate"
    return None


def litres(prev, cur, unit, dt_s):
    """Litres used between two readings (None when it cannot be told).

    A cumulative meter that goes backwards (reset, replaced) gives None instead of a negative draw.
    """
    if cur is None or dt_s is None or dt_s <= 0:
        return None
    k = kind(unit)
    if k == "cumulative":
        if prev is None:
            return None
        f = _CUM.get(unit, _CUM.get((unit or "").lower(), 1.0))
        d = (float(cur) - float(prev)) * f
        return d if d >= 0 else None
    if k == "rate":
        f = _RATE.get(unit, _RATE.get((unit or "").lower(), 0.0))
        return max(float(cur), 0.0) * f * float(dt_s)
    return None


def add_sample(hist, now, l, tank=None, hp_w=None, dhw=False, keep_s=KEEP_S):
    """Append [t, litres, tank °C, heat-pump W, dhw 0/1] and drop old samples (in place, returns hist)."""
    hist.append([float(now), None if l is None else round(float(l), 3),
                 None if tank is None else float(tank), None if hp_w is None else float(hp_w), 1 if dhw else 0])
    cut = float(now) - keep_s
    while hist and hist[0][0] < cut:
        hist.pop(0)
    return hist


def draws(hist, cfg):
    """Draw events: [{start, end, litres, tank_before, tank_min, hot_l}].

    Consecutive intervals with flow are one draw; the tank drop is looked for until 15 min after
    the draw (sensors lag).
    """
    cfg = dict(DEFAULTS, **(cfg or {}))
    out, cur = [], None
    for i, (t, l, tank, _w, _d) in enumerate(hist):
        if l is not None and l >= cfg["draw_min_l"]:
            if cur is None:
                prev_tank = hist[i - 1][2] if i > 0 else tank
                cur = {"start": t, "end": t, "litres": 0.0, "tank_before": prev_tank, "i0": i}
            cur["end"] = t
            cur["litres"] += l
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    for d in out:
        win = [h[2] for h in hist[d["i0"]:] if h[0] <= d["end"] + 900 and h[2] is not None]
        d["tank_min"] = min(win) if win else None
        d["hot_l"] = hot_litres(d["litres"], d["tank_before"], d["tank_min"], cfg)
        del d["i0"]
    return out


def hot_litres(draw_l, tank_before, tank_min, cfg):
    """Hot-water litres in a draw from the tank temperature drop (0 without a drop)."""
    if tank_before is None or tank_min is None:
        return None
    drop = float(tank_before) - float(tank_min)
    lift = float(tank_before) - float(cfg["cold_c"])
    if drop <= 0.2 or lift <= 5:
        return 0.0
    return round(min(float(draw_l), float(cfg["tank_l"]) * drop / lift), 2)


def leak(hist, cfg, now, tz_hour=None):
    """Leak verdict: {'kind': None|'continuous'|'night', 'detail': str}.

    continuous: flow in every interval of the last `leak_hours` (a running tap or toilet);
    night: the quietest night hour stays above `leak_night_lph` on `leak_nights` nights in a row
           (a dripping tap, a leaking cistern, a pipe).
    tz_hour: function t -> local hour (the host's time zone); default UTC.
    """
    cfg = dict(DEFAULTS, **(cfg or {}))
    if not hist:
        return {"kind": None, "detail": ""}
    win = [h for h in hist if h[0] >= now - cfg["leak_hours"] * 3600]
    span = (win[-1][0] - win[0][0]) if len(win) > 1 else 0.0
    if span >= cfg["leak_hours"] * 3600 * 0.9 and all(h[1] is not None and h[1] >= cfg["draw_min_l"] for h in win):
        tot = sum(h[1] for h in win)
        return {"kind": "continuous", "detail": f"{tot:.0f} L in {cfg['leak_hours']:g} h without a pause"}
    tz_hour = tz_hour or (lambda t: int((t // 3600) % 24))
    h0, h1 = cfg["night_hours"]
    nights = {}
    for t, l, *_ in hist:
        if l is None or not (h0 <= tz_hour(t) < h1):
            continue
        day = int((t - h0 * 3600) // 86400)
        hour = int(t // 3600)
        nights.setdefault(day, {}).setdefault(hour, 0.0)
        nights[day][hour] += l
    mins = [min(v.values()) for _k, v in sorted(nights.items()) if len(v) >= max(1, h1 - h0 - 1)]
    last = mins[-int(cfg["leak_nights"]):]
    if len(last) >= int(cfg["leak_nights"]) and all(m > cfg["leak_night_lph"] for m in last):
        return {"kind": "night", "detail": f"quietest night hour {min(last):.1f} L/h for {len(last)} nights"}
    return {"kind": None, "detail": ""}


def energy_split(hist, cfg, cycle_s=None):
    """DHW / space-heating energy split over the history.

    Returns {'dhw_kwh_th', 'dhw_kwh_el', 'cop_dhw', 'heat_kwh_el', 'hot_l', 'total_l', 'hot_share'}.
    cop_dhw needs the heat pump's power and a DHW flag in the samples; None otherwise.
    """
    cfg = dict(DEFAULTS, **(cfg or {}))
    ds = draws(hist, cfg)
    hot = sum(d["hot_l"] or 0.0 for d in ds)
    total = sum(d["litres"] for d in ds)
    lift = None
    tanks = [h[2] for h in hist if h[2] is not None]
    if tanks:
        lift = max(sum(tanks) / len(tanks) - cfg["cold_c"], 0.0)
    q_draw = hot * RHO_C * (lift or 0.0) / 3600.0
    span_h = (hist[-1][0] - hist[0][0]) / 3600.0 if len(hist) > 1 else 0.0
    q_loss = cfg["tank_loss_w"] * span_h / 1000.0 if tanks else 0.0
    e_dhw = e_heat = 0.0
    for i in range(1, len(hist)):
        w = hist[i][3]
        if w is None:
            continue
        dt = hist[i][0] - hist[i - 1][0]
        if cycle_s and dt > 3 * cycle_s:
            continue                              # gap in the samples
        kwh = w * dt / 3.6e6
        if hist[i][4]:
            e_dhw += kwh
        else:
            e_heat += kwh
    q_dhw = q_draw + q_loss
    cop = round(q_dhw / e_dhw, 2) if e_dhw > 0.3 and q_dhw > 0 else None
    if cop is not None and not (0.8 <= cop <= 6.0):
        cop = None                                # implausible: wrong tank volume or flag
    return {"dhw_kwh_th": round(q_dhw, 2), "dhw_kwh_el": round(e_dhw, 2), "cop_dhw": cop,
            "heat_kwh_el": round(e_heat, 2), "hot_l": round(hot, 1), "total_l": round(total, 1),
            "hot_share": round(hot / total, 3) if total > 0 else None}


def summary(hist, cfg, now, tz_hour=None, cycle_s=None):
    """Everything the status/health card shows; neutral without samples."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    day = [h for h in hist if h[0] >= now - 86400]
    today_l = sum(h[1] for h in day if h[1] is not None)
    lk = leak(hist, cfg, now, tz_hour)
    sp = energy_split(day, cfg, cycle_s)
    return {"litres_24h": round(today_l, 1), "leak": lk, **{k: sp[k] for k in sp},
            "samples": len(hist), "draws_24h": len(draws(day, cfg)),
            "since": hist[0][0] if hist else None, "ok": bool(hist) and not math.isnan(today_l)}
