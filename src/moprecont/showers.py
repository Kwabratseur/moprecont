"""Showers learned from fast samples (the host's ~60 s live tick): when, how long, how much hot water.

The 15-minute control cycle is too coarse to time a shower, so the host feeds a sample per minute
(tank temperature, shower-room humidity, optionally the water meter) and ``step`` runs a small
state machine over them. Every finished shower becomes an event:

    {"t": start, "end": end, "min": minutes, "drop_k": tank drop, "kwh": heat drawn,
     "litres": litres at shower temperature, "src": "humidity" | "tank" | "meter", "partial": bool}

Which signal times the shower, best first:
    humidity  rises while the shower runs and peaks when it stops: start = rise above the baseline,
              end = the peak (no further rise for ``end_quiet_s``)
    tank      without a humidity sensor: the tank sensor falls while hot water is drawn
    meter     a water meter adds the litres (and confirms a draw is going on)

Energy is measured in the tank sensor's own units (K of drop on *this* sensor), so the deadline
plan in dhw.py compares like with like whatever the tank's stratification. ``partial`` marks a
shower during which the heat pump was loading the tank: its drop is underestimated.

``stats`` turns the events into what the deadline plan and the Goals page need: typical minutes,
drop and litres per shower, showers and drop per evening (a high percentile, so a busy evening
still fits). Pure: numpy only, no Home Assistant.
"""
from __future__ import annotations

import datetime as _dt
import time as _time

import numpy as np

RHO_C = 4.186 / 3600.0          # kWh per litre per kelvin

DEFAULTS = {
    "tank_l": 200.0,            # tank volume (L)
    "cold_c": 10.0,             # inlet water (°C)
    "shower_c": 40.0,           # temperature at the shower head (°C)
    "rh_rise": 3.0,             # %RH above the 20-min baseline: a shower started
    "ah_rise": 0.8,             # g/m³ above the baseline (absolute humidity sensors)
    "tank_drop_k": 1.5,         # tank fall within 10 min that counts as a draw (no humidity sensor)
    "flow_lpm": 3.0,            # water meter flow (L/min) that counts as a draw
    "end_quiet_s": 240,         # no further rise / fall for this long: the shower ended
    "min_s": 120,               # shorter: hand washing, not a shower
    "max_s": 2700,              # longer: a bath or a sensor fault, not counted
    "keep_events": 200,
    "keep_s": 2 * 3600,         # fast sample history
    # used until enough showers were measured
    "default_min": 8.0,         # minutes per shower
    "default_lpm": 8.0,         # litres per minute at shower temperature
    "default_n": 3.0,           # showers per evening
    "min_events": 5,
    "days": 21,                 # learning window
    "pct": 80,                  # evening demand percentile the plan has to cover
}


def merge(user=None):
    return dict(DEFAULTS, **(user or {}))


def _is_absolute(h):
    return h is not None and h < 28.0


def new_state():
    return {"samples": [], "on": False, "events": [], "days": {}}


def add_sample(state, t, tank=None, hum=None, meter_l=None, loading=False, cfg=None):
    """Append one sample [t, tank, hum, meter_l, loading] and keep the last keep_s seconds."""
    cfg = cfg or DEFAULTS
    s = state.setdefault("samples", [])
    if s and t <= s[-1][0]:
        return
    s.append([float(t), tank, hum, meter_l, bool(loading)])
    cut = t - float(cfg["keep_s"])
    while s and s[0][0] < cut:
        s.pop(0)


def _window(samples, t0, t1, i):
    return [x[i] for x in samples if t0 <= x[0] <= t1 and x[i] is not None]


def _flow_lpm(samples, t, span=120.0):
    """Water meter flow (L/min) over the last ``span`` seconds from a cumulative litre reading."""
    pts = [(x[0], x[3]) for x in samples if x[3] is not None and t - span <= x[0] <= t]
    if len(pts) < 2 or pts[-1][0] - pts[0][0] < 30:
        return None
    return max(0.0, (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]) * 60.0)


def step(state, cfg=None):
    """Advance the detector on the newest sample. Returns a finished event or None."""
    cfg = cfg or DEFAULTS
    s = state.get("samples") or []
    if len(s) < 3:
        return None
    t, tank, hum = s[-1][0], s[-1][1], s[-1][2]
    has_hum = any(x[2] is not None for x in s[-10:])
    on = state.get("on")
    if not on:
        started = False
        src = None
        # never look back past the end of the previous shower: its drop / humidity is not a new one
        since = max(t - 600, float(state.get("last_end") or 0.0))
        if has_hum and hum is not None:
            base = _window(s, max(t - 1200, float(state.get("last_end") or 0.0)), t - 60, 2)
            if base:
                rise = cfg["ah_rise"] if _is_absolute(hum) else cfg["rh_rise"]
                prev = [x[2] for x in s[-3:-1] if x[2] is not None]
                if hum - min(base) >= rise and prev and hum > prev[-1]:
                    started, src = True, "humidity"
        if not started and not has_hum and tank is not None:
            recent = _window(s, since, t, 1)
            loading = any(x[4] for x in s if since <= x[0] <= t)
            if recent and max(recent) - tank >= cfg["tank_drop_k"] and not loading:
                started, src = True, "tank"
        if not started and not has_hum:
            f = _flow_lpm(s, t)
            if f is not None and f >= cfg["flow_lpm"]:
                started, src = True, "meter"
        if started:
            # the shower began when the signal started to move, a few samples back
            t0 = t
            if src == "humidity":
                lo_t = max(t - 1200, float(state.get("last_end") or 0.0))
                base_min = min(_window(s, lo_t, t - 60, 2))
                for x in reversed(s[:-1]):
                    if x[0] <= lo_t or x[2] is None or x[2] <= base_min + 0.5:
                        t0 = x[0]
                        break
                    t0 = x[0]
            elif src == "tank":
                recent = [(x[0], x[1]) for x in s if since <= x[0] <= t and x[1] is not None]
                t0 = max(recent, key=lambda p: (p[1], p[0]))[0]     # the last moment it was still full
            pre_tank = _window(s, t0 - 600, t0, 1)
            pre_m = [x[3] for x in s if x[3] is not None and x[0] <= t0]
            state.update(on=True, src=src, t0=t0, t_last=t, peak=hum, t_peak=t,
                         tank0=max(pre_tank) if pre_tank else tank, tank_min=tank,
                         meter0=pre_m[-1] if pre_m else None, partial=False)
        return None
    # a shower is running
    src = state["src"]
    if tank is not None:
        state["tank_min"] = tank if state.get("tank_min") is None else min(state["tank_min"], tank)
    if s[-1][4]:
        state["partial"] = True
    moving = False
    if src == "humidity" and hum is not None:
        if state.get("peak") is None or hum > state["peak"] + 0.05:
            state["peak"], state["t_peak"] = hum, t
            moving = True
    elif src == "tank" and tank is not None:
        prev = [x[1] for x in s[-3:-1] if x[1] is not None]
        if prev and tank < min(prev) - 0.05:
            state["t_peak"] = t
            moving = True
    elif src == "meter":
        f = _flow_lpm(s, t)
        if f is not None and f >= cfg["flow_lpm"]:
            state["t_peak"] = t
            moving = True
    if moving:
        state["t_last"] = t
    if t - state["t_last"] < float(cfg["end_quiet_s"]) and t - state["t0"] <= float(cfg["max_s"]) + 600:
        return None
    # ended: the end is the last moment the signal still moved
    end = float(state.get("t_peak") or state["t_last"])
    dur = end - float(state["t0"])
    tank_after = _window(s, state["t0"], end + 600, 1)
    tank_min = min(tank_after) if tank_after else state.get("tank_min")
    drop = None
    if state.get("tank0") is not None and tank_min is not None:
        drop = max(0.0, float(state["tank0"]) - float(tank_min))
    litres_meter = None
    m1 = [x[3] for x in s if x[3] is not None and x[0] <= end + 60]
    if state.get("meter0") is not None and m1:
        litres_meter = max(0.0, m1[-1] - float(state["meter0"]))
    ev = None
    if float(cfg["min_s"]) <= dur <= float(cfg["max_s"]):
        V = float(cfg["tank_l"])
        kwh = drop * V * RHO_C if drop is not None else None
        dT = max(1.0, float(cfg["shower_c"]) - float(cfg["cold_c"]))
        litres = litres_meter if litres_meter is not None else (kwh / (RHO_C * dT) if kwh is not None else None)
        ev = {"t": int(state["t0"]), "end": int(end), "min": round(dur / 60.0, 1),
              "drop_k": None if drop is None else round(drop, 2),
              "kwh": None if kwh is None else round(kwh, 3),
              "litres": None if litres is None else round(litres, 1),
              "src": src + ("+meter" if litres_meter is not None and src != "meter" else ""),
              "partial": bool(state.get("partial"))}
        evs = state.setdefault("events", [])
        evs.append(ev)
        del evs[:-int(cfg["keep_events"])]
    for k in ("src", "t0", "t_last", "peak", "t_peak", "tank0", "tank_min", "meter0", "partial"):
        state.pop(k, None)
    state["on"] = False
    state["last_end"] = t
    return ev


def mark_day(state, t, sampled=True):
    """Remember that the detector was running on this local date (a day without events then
    counts as a day without showers, instead of a day without data)."""
    d = _dt.date.fromtimestamp(t).isoformat()
    days = state.setdefault("days", {})
    if sampled:
        days[d] = days.get(d, 0) + 1
    for k in sorted(days)[:-60]:
        del days[k]


def in_window(t, window):
    """True when epoch ``t`` falls inside a daily (start_h, end_h) window in local hours."""
    if not window:
        return True
    lt = _time.localtime(t)
    h = lt.tm_hour + lt.tm_min / 60.0
    a, b = window
    if b > 24.0:                                   # a window running past midnight, e.g. (22, 24.5)
        return h >= a or h < b - 24.0
    return a <= h < b if a <= b else (h >= a or h < b)


def _evening_date(t, window):
    """The evening an event belongs to: after midnight inside a window that started the day before,
    that previous day."""
    d = _dt.datetime.fromtimestamp(t)
    if window and window[1] > 24.0 and d.hour + d.minute / 60.0 < window[1] - 24.0:
        d -= _dt.timedelta(days=1)
    return d.date()


def stats(state, cfg=None, now=None, window=None, manual_n=None, manual_min=None, weekend=None):
    """What the family uses, from the measured showers (defaults until enough were measured).

    window: (start_h, end_h) local hours of the evening the plan covers (e.g. (18.5, 21.5)).
    manual_n / manual_min: the Goals-page overrides (0/None = learn).
    weekend: True/False counts only Saturdays-Sundays / weekdays for the evening figures (the
    weekend window differs), None counts every day.

    Returns per shower (minutes, drop K, litres, kWh, K per minute), per evening (showers and drop
    at the median and at the ``pct`` percentile), the number of measured showers, and the source.
    """
    cfg = cfg or DEFAULTS
    now = _time.time() if now is None else float(now)
    cut = now - float(cfg["days"]) * 86400
    evs = [e for e in state.get("events") or [] if e["t"] >= cut]
    full = [e for e in evs if not e.get("partial") and e.get("drop_k") is not None]
    learned = len(evs) >= int(cfg["min_events"])
    V = float(cfg["tank_l"])
    dT = max(1.0, float(cfg["shower_c"]) - float(cfg["cold_c"]))
    k_per_kwh = 1.0 / (V * RHO_C)
    if learned:
        minutes = float(np.median([e["min"] for e in evs]))
    else:
        minutes = float(cfg["default_min"])
    if len(full) >= max(3, int(cfg["min_events"]) // 2):
        drop = float(np.median([e["drop_k"] for e in full]))
        kpm = float(np.median([e["drop_k"] / max(e["min"], 1.0) for e in full]))
    else:
        kwh = float(cfg["default_lpm"]) * minutes * RHO_C * dT
        drop = kwh * k_per_kwh
        kpm = drop / max(minutes, 1.0)
    lit = [e["litres"] for e in evs if e.get("litres") is not None]
    litres = float(np.median(lit)) if len(lit) >= 3 else float(cfg["default_lpm"]) * minutes
    if manual_min:
        minutes = float(manual_min)
        drop = kpm * minutes
        litres = litres / max(float(np.median([e["min"] for e in evs])) if learned else float(cfg["default_min"]), 1.0) * minutes
    # per evening: count and drop on the days the detector ran
    same = (lambda iso: True) if weekend is None else \
        (lambda iso: (_dt.date.fromisoformat(iso).weekday() >= 5) == bool(weekend))
    days = sorted(d for d in (state.get("days") or {}) if d >= _dt.date.fromtimestamp(cut).isoformat()
                  and d < _dt.date.fromtimestamp(now).isoformat() and same(d))
    per_day = {d: [0, 0.0] for d in days}
    for e in evs:
        if not in_window(e["t"], window):
            continue
        d = _evening_date(e["t"], window).isoformat()
        if d in per_day:
            per_day[d][0] += 1
            per_day[d][1] += e["drop_k"] if e.get("drop_k") is not None else drop
    counts = [v[0] for v in per_day.values()]
    drops = [v[1] for v in per_day.values()]
    if learned and len(per_day) >= 3:
        n_med, n_hi = float(np.median(counts)), float(np.percentile(counts, cfg["pct"]))
        k_med, k_hi = float(np.median(drops)), float(np.percentile(drops, cfg["pct"]))
    else:
        n_med = n_hi = float(cfg["default_n"])
        k_med = k_hi = n_hi * drop
    if manual_n:
        n_med = n_hi = float(manual_n)
        k_med = k_hi = n_hi * drop
    return {"minutes": round(minutes, 1), "drop_k": round(drop, 2), "k_per_min": round(kpm, 3),
            "litres": round(litres, 1), "kwh": round(drop / k_per_kwh, 2),
            "n_evening": round(n_med, 1), "n_evening_hi": round(n_hi, 1),
            "drop_evening_k": round(k_med, 1), "drop_evening_hi_k": round(k_hi, 1),
            "events": len(evs), "days": len(per_day), "learned": bool(learned),
            "manual": {"n": manual_n or None, "min": manual_min or None},
            "source": (evs[-1]["src"] if evs else None)}
