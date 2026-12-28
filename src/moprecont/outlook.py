"""7-day outlook helpers for the HACS integration (pure port of the AppDaemon mpc_outlook.py parts).

The 15-min cycle plans 24-36 h ahead; beyond that the decisions matter little, but the energy does:
battery, EV and grid planning want to know what the heat pump will use this week. This module holds the
pure computations the engine runs once an hour into ``summary["outlook"]``:

  cold_snap      cold-snap lookahead from the p10 outdoor temperature (raises the 36 h plan's terminal value)
  events         what is coming: cold snap, heatwave, expensive and mild stretch
  within         the same, but only what comes within the hours the user wants to react ahead
  cold_ahead     per hour how much extra the battery keeps back for cold that is that close
  ev_windows     recommended EV charge windows per day (cheapest hours, penalised for heat-pump p90 load)
  battery_plan   greedy 7-day charge/discharge plan (only when a battery is configured) with expected saving
  island_matrix  autonomy if the grid fails at the start of each of the next 7 days (p10 and p50 weather)
  comfort_alerts zones whose p10 temperature drops below setpoint - margin

No Home Assistant imports: the engine feeds series in. Island autonomy reuses mc.autonomy from the core.
"""
from datetime import datetime

import numpy as np

from . import battery as bat_mod
from .core import mpc_core as mc

H = 3600.0
AHEAD_MAX_H = 120.0          # the outlook's own windows end here: reacting to everything it sees

OUTLOOK_DEFAULTS = {
    "snap_delta_k": 4.0, "snap_window_h": [24, 120], "snap_boost": 1.5, "snap_horizon_h": 72,
    # other outlook events that change the 36 h plan (see events())
    "heatwave_t": 27.0, "heatwave_span_k": 4.0, "heatwave_window_h": [12, 120], "heatwave_precool_k": 1.0,
    "stress_rel": 0.25, "stress_window_h": [36, 120], "stress_boost": 1.0,
    "mild_delta_k": 4.0, "mild_window_h": [24, 72], "mild_cut": 0.5,
    "ev_max_w": 7400.0, "ev_daily_kwh": 0.0, "ev_heat_penalty": 0.02,
    "battery_max_w": 5000.0, "battery_reserve": 0.10,
    "essential_load_w": 300.0, "survival_temp": 17.0,
    "comfort_alert_margin": 1.0,
}


def ocfg(cfg, key):
    return cfg.get(key, OUTLOOK_DEFAULTS[key])


def cold_snap(cur_t_out, p10, cfg):
    """Cold-snap lookahead from the 7-day outlook's p10 outdoor temperature.

    Args:
        cur_t_out: current outdoor temperature (C) or None.
        p10: p10 outdoor temperature per hour for the next 7 days (list, may contain None/NaN).
        cfg: effective config (snap_window_h, snap_delta_k).

    Returns:
        dict with strength 0-1 (how far the p10 drops below current within the window, relative to
        snap_delta_k), the minimum p10 and the hour it occurs at.
    """
    w0, w1 = ocfg(cfg, "snap_window_h")
    w1 = min(int(w1), len(p10))
    if cur_t_out is None or w1 <= w0:
        return {"strength": 0.0}
    seg = np.asarray([np.nan if v is None else float(v) for v in p10[w0:w1]], float)
    if not np.isfinite(seg).any():
        return {"strength": 0.0}
    j = int(np.nanargmin(seg))
    mn = float(seg[j])
    delta = float(ocfg(cfg, "snap_delta_k"))
    drop = float(cur_t_out) - mn
    if drop <= delta:
        return {"strength": 0.0, "min_p10": round(mn, 1), "at_h": w0 + j, "now": round(float(cur_t_out), 1)}
    return {"strength": round(min(1.0, (drop - delta) / delta), 2), "min_p10": round(mn, 1),
            "at_h": w0 + j, "drop_k": round(drop, 1), "now": round(float(cur_t_out), 1)}


def _seg(arr, w):
    w0, w1 = int(w[0]), min(int(w[1]), len(arr))
    if w1 <= w0:
        return np.asarray([], float)
    return np.asarray([np.nan if v is None else float(v) for v in arr[w0:w1]], float)


def heatwave(p50, cfg):
    """Heatwave ahead: the median hourly outdoor temperature reaches heatwave_t within the window.

    strength 0-1 grows over heatwave_span_k above the threshold. The engine extends the plan
    (blinds/fans see it coming), stops valuing stored heat, and lowers the cooling trigger by
    heatwave_precool_k x strength so the house is cooled earlier (pre-cooling).
    """
    seg = _seg(p50, ocfg(cfg, "heatwave_window_h"))
    if not seg.size or not np.isfinite(seg).any():
        return {"strength": 0.0}
    j = int(np.nanargmax(seg))
    mx = float(seg[j])
    t = float(ocfg(cfg, "heatwave_t"))
    at = int(ocfg(cfg, "heatwave_window_h")[0]) + j
    if mx < t:
        return {"strength": 0.0, "max_p50": round(mx, 1), "at_h": at}
    return {"strength": round(min(1.0, (mx - t + 1.0) / float(ocfg(cfg, "heatwave_span_k"))), 2),
            "max_p50": round(mx, 1), "at_h": at}


def price_stress(price_h, cfg, near_h=36):
    """Expensive stretch ahead ('Dunkelflaute'): the mean price in the window (beyond the plan)
    is stress_rel or more above the mean of the coming near_h hours. Prices beyond the day-ahead
    market come from the fitted wind/sun price model. strength 0-1 at twice stress_rel.
    """
    near = _seg(price_h, (0, near_h))
    far = _seg(price_h, ocfg(cfg, "stress_window_h"))
    if not near.size or not far.size or not np.isfinite(near).any() or not np.isfinite(far).any():
        return {"strength": 0.0}
    a, b = float(np.nanmean(near)), float(np.nanmean(far))
    if a <= 0:
        return {"strength": 0.0}
    r = b / a
    rel = float(ocfg(cfg, "stress_rel"))
    out = {"near": round(a, 3), "far": round(b, 3), "ratio": round(r, 2)}
    if r < 1.0 + rel:
        return dict(out, strength=0.0)
    return dict(out, strength=round(min(1.0, (r - 1.0) / (2.0 * rel)), 2))


def mild_ahead(p50, cfg):
    """Mild spell ahead: the median outdoor temperature in the window is mild_delta_k or more above
    the coming 24 h. Heat stored now is then worth less (the house would coast anyway), so the plan
    values heat left at the end of the horizon less (down to 1 - mild_cut).
    """
    near = _seg(p50, (0, 24))
    far = _seg(p50, ocfg(cfg, "mild_window_h"))
    if not near.size or not far.size or not np.isfinite(near).any() or not np.isfinite(far).any():
        return {"strength": 0.0}
    d = float(np.nanmean(far)) - float(np.nanmean(near))
    delta = float(ocfg(cfg, "mild_delta_k"))
    out = {"rise_k": round(d, 1)}
    if d < delta:
        return dict(out, strength=0.0)
    return dict(out, strength=round(min(1.0, (d - delta) / delta + 0.5), 2))


def events(t_out, t_p10, t_p50, price_p50, cfg):
    """The four events of the outlook, each with a strength 0-1, from the hourly series."""
    return {"cold_snap": cold_snap(t_out, t_p10, cfg), "heatwave": heatwave(t_p50, cfg),
            "price_stress": price_stress(price_p50, cfg), "mild": mild_ahead(t_p50, cfg)}


def within(cfg, hours):
    """``cfg`` with every event window cut off ``hours`` from now (the user's anticipation time): what
    comes later is still reported, but the plan does not act on it yet. The windows that average over a
    day and night (price, mild) are cut to whole days, or an evening alone would count as expensive."""
    out = dict(cfg)
    for k, by in (("snap_window_h", 1), ("heatwave_window_h", 1), ("stress_window_h", 24), ("mild_window_h", 24)):
        w0, w1 = ocfg(cfg, k)
        out[k] = [w0, w1 if hours >= w1 else w0 + max(0, int(hours) - w0) // by * by]
    return out


def cold_ahead(p10, t_out, past, hours, cfg):
    """Per hour 0-1: how much extra the battery keeps back because it gets cold within ``hours``.

    An hour counts as cold when its p10 is snap_delta_k below the temperature now and below that of the
    same time in the past day (``past``: 24 hourly readings up to now, None where unknown), so an ordinary
    night is no cold snap. The reserve starts ``hours`` before the first cold hour and ends with the last.
    """
    p = np.asarray([np.nan if v is None else float(v) for v in p10], float)
    if t_out is None or hours <= 0 or not p.size:
        return np.zeros(len(p))
    ref = np.full(len(p), float(t_out))
    if past is not None and len(past) == 24:
        day = np.asarray([np.nan if v is None else float(v) for v in past], float)
        ref = np.fmin(ref, np.resize(day, len(p)))
    delta = float(ocfg(cfg, "snap_delta_k"))
    s = np.nan_to_num(np.clip((ref - p - delta) / delta, 0.0, 1.0))
    n = int(hours) + 1
    return np.array([s[h:h + n].max() for h in range(len(s))])


def plan_effect(ev, cfg, base_h=36):
    """Plan horizon (h), terminal-value scale and pre-cool offset (K) from the outlook events.

    cold snap and expensive stretch: look further ahead and value stored heat more (pre-heat);
    mild spell: value stored heat less (coast); heatwave: look further ahead, no value for stored
    heat, cool earlier. Horizon max 96 h, scale clipped to 0..3.
    """
    def st(k):
        try:
            return float(((ev or {}).get(k) or {}).get("strength") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    cs, ps, md, hw = st("cold_snap"), st("price_stress"), st("mild"), st("heatwave")
    h = base_h
    if max(cs, ps, hw) > 0:
        h = max(base_h, min(int(float(ocfg(cfg, "snap_horizon_h"))), 96))
    scale = (1.0 + float(ocfg(cfg, "snap_boost")) * cs) * (1.0 + float(ocfg(cfg, "stress_boost")) * ps)
    if cs <= 0 and ps <= 0:
        scale *= 1.0 - float(ocfg(cfg, "mild_cut")) * md
    scale *= 1.0 - hw
    return h, float(min(3.0, max(0.0, scale))), round(float(ocfg(cfg, "heatwave_precool_k")) * hw, 2)


def ev_windows(price_h, p90_h, ev_h, t0, cfg):
    """Recommended EV charge windows per day: the day's EV energy (HAEO plan, else ev_daily_kwh) is
    filled into the hours with the lowest score (price + ev_heat_penalty per kW of heat-pump p90),
    at most ev_max_w per hour. Contiguous hours are merged into windows.

    Args:
        price_h/p90_h/ev_h: per-hour price (EUR/kWh), heat-pump p90 load (W) and EV plan (W) for 7*24 h.
        t0: epoch of hour 0.
        cfg: effective config (ev_max_w, ev_daily_kwh, ev_heat_penalty).

    Returns:
        List per day: {date, kwh, windows: [{start, hours, kwh, avg_price}]}.
    """
    max_w = float(ocfg(cfg, "ev_max_w"))
    pen = float(ocfg(cfg, "ev_heat_penalty"))
    Hh = len(price_h)
    score = np.asarray(price_h, float) + pen * np.asarray(p90_h, float) / 1000.0
    ev_kwh = np.asarray(ev_h, float) / 1000.0                 # kWh per hour
    dates = [datetime.fromtimestamp(t0 + H * h).date() for h in range(Hh)]
    out_days = []
    for d in sorted(set(dates)):
        hs = [h for h in range(Hh) if dates[h] == d]
        if not hs:
            continue
        target = float(np.sum(ev_kwh[hs]))
        if target <= 0.05:
            target = float(ocfg(cfg, "ev_daily_kwh"))
        if target <= 0.05:
            continue
        alloc = {h: 0.0 for h in hs}
        left = target
        for h in sorted(hs, key=lambda x: score[x]):
            e = min(left, max_w / 1000.0)                      # one hour at max power
            alloc[h] = e
            left -= e
            if left <= 1e-6:
                break
        wins, cur = [], None
        for h in hs:
            if alloc[h] > 1e-6:
                if cur is not None and cur["end"] == h - 1:
                    cur["end"] = h
                    cur["kwh"] += alloc[h]
                else:
                    if cur is not None:
                        wins.append(cur)
                    cur = {"start": h, "end": h, "kwh": alloc[h]}
            elif cur is not None:
                wins.append(cur)
                cur = None
        if cur is not None:
            wins.append(cur)
        out_days.append({"date": d.isoformat(), "kwh": round(target, 1), "windows": [
            {"start": datetime.fromtimestamp(t0 + H * w["start"]).isoformat(timespec="minutes"),
             "hours": w["end"] - w["start"] + 1, "kwh": round(w["kwh"], 1),
             "avg_price": round(float(np.mean(price_h[w["start"]:w["end"] + 1])), 4)} for w in wins]})
    return out_days


def battery_plan(price_h, load_h, pv_h, cap_kwh, cfg, soc_pct=None):
    """Greedy 7-day battery schedule on the hourly profiles: charge at the cheapest quartile of the week
    (grid + PV surplus), discharge at the most expensive quartile up to the load; PV surplus always
    charges first.

    Args:
        price_h/load_h/pv_h: per-hour price, load (W) and PV (W) for 7*24 h.
        cap_kwh: battery capacity; <= 0 -> None (no battery).
        cfg: effective config (battery_max_w, battery_reserve).
        soc_pct: current state of charge (%), None -> half full.

    Returns:
        None without a battery, else {plan_w (hourly, +=charge), week_saving_eur, cost_without_eur,
        cost_with_eur, end_soc_kwh, cap_kwh, max_w}.
    """
    cap = float(cap_kwh or 0)
    if cap <= 0:
        return None
    bs = bat_mod.settings(dict(cfg or {}, battery_capacity_kwh=cap))
    max_w = float(ocfg(cfg, "battery_max_w"))
    usable = cap * (1 - float(ocfg(cfg, "battery_reserve")))
    soc = (float(soc_pct) / 100.0 * cap) if soc_pct is not None else 0.5 * cap
    soc0, socs = soc, []
    Hh = len(price_h)
    price_h = np.asarray(price_h, float)
    load_h = np.asarray(load_h, float)
    pv_h = np.asarray(pv_h, float)
    q_lo, q_hi = np.quantile(price_h, [0.25, 0.75])
    plan = np.zeros(Hh)
    for h in range(Hh):
        load = max(0.0, float(load_h[h]))
        surplus = max(0.0, float(pv_h[h]) - load)
        if price_h[h] <= q_lo:
            ch = min(max_w, (usable - soc) * 1000.0)           # W for one hour
            plan[h] = ch
            soc = min(usable, soc + ch / 1000.0)
        elif price_h[h] >= q_hi:
            dis = min(max_w, load, soc * 1000.0)
            plan[h] = -dis
            soc = max(0.0, soc - dis / 1000.0)
        else:
            ch = min(surplus, (usable - soc) * 1000.0)
            plan[h] = ch
            soc = min(usable, soc + ch / 1000.0)
        socs.append(soc)
    cost_wo = float(np.sum(load_h * price_h) / 1000.0)
    grid_cost = float(np.sum((load_h + plan) * price_h) / 1000.0)
    cost_w = bat_mod.economic_cost(grid_cost, soc0, socs, price_h, bs["eta"], bs["wear"])
    return {"plan_w": [round(float(v), 0) for v in plan],
            "week_saving_eur": round(cost_wo - cost_w, 2), "cost_without_eur": round(cost_wo, 2),
            "cost_with_eur": round(cost_w, 2), "end_soc_kwh": round(soc, 1),
            "cap_kwh": cap, "max_w": max_w}


def island_matrix(sysd, p, plant, x0, d0, inp, T_o50_h, T_o10_h, pv10_h, cfg, soc_pct=None):
    """Autonomy if the grid fails at the start of each of the next 7 days, p50 and p10 weather
    (see mpc_core.autonomy). Without a battery the hours fields stay None but the coast time and the
    heating energy per day are still reported.

    Args:
        sysd: (Ad, Bd) of the fitted system; p, plant: model; x0, d0: current estimator state.
        inp: base per-step (15-min) inputs for one day, dict of arrays; T_o/S are overridden per scenario.
        T_o50_h/T_o10_h: hourly outdoor temperature p50/p10 for 7*24 h (C).
        pv10_h: hourly PV p10 (W), used for the p10 scenario.
        cfg: effective config (survival_temp, survival_supply, essential_load_w, battery_*).
        soc_pct: current battery SoC (%); None -> 100 % at the day of the outage.

    Returns:
        List of 7 rows: {date, coast_h_p50, coast_h_p10, heat_kwh_day_p50, heat_kwh_day_p10,
        hours_p50, hours_p10, battery_configured}.
    """
    cap = float(cfg.get("battery_capacity_kwh") or 0)
    avail = max(0.0, ((soc_pct if soc_pct is not None else 100.0) / 100.0
                      - float(ocfg(cfg, "battery_reserve")))) * cap
    sup = float(cfg.get("survival_supply", 35.0))
    rows = []
    for d in range(7):
        k0 = d * 24
        if k0 + 24 > len(T_o50_h):
            break
        row = {"date": datetime.fromtimestamp(
            datetime.now().timestamp() + d * 86400.0).date().isoformat()}
        for tag, T_o, pv in (("p50", T_o50_h, None), ("p10", T_o10_h, pv10_h)):
            try:
                inp_d = dict(inp)
                inp_d["T_o"] = np.repeat(np.asarray(T_o, float)[k0:k0 + 24], mc.STEPS_PER_H)
                inp_d["T_att"] = inp_d["T_o"] + float(np.mean(np.asarray(inp["T_att"], float) - np.asarray(inp["T_o"], float)))
                inp_d["S"] = np.zeros(24 * mc.STEPS_PER_H) if pv is None else \
                    np.repeat(np.asarray(pv, float)[k0:k0 + 24], mc.STEPS_PER_H)
                a = mc.autonomy(sysd, p, plant, x0, d0, inp_d,
                                t_min=float(ocfg(cfg, "survival_temp")), sup=sup,
                                essential_w=float(ocfg(cfg, "essential_load_w")),
                                pv_w=None if pv is None else inp_d["S"],
                                battery_kwh=avail, battery_cap_kwh=cap * (1 - float(ocfg(cfg, "battery_reserve"))),
                                days=1)
                row[f"coast_h_{tag}"] = a["coast_h"]
                row[f"heat_kwh_day_{tag}"] = a["heat_kwh_day"]
                row[f"hours_{tag}"] = a["hours"] if cap > 0 else None
            except Exception:
                row[f"coast_h_{tag}"] = None
                row[f"hours_{tag}"] = None
        row["battery_configured"] = cap > 0
        rows.append(row)
    return rows


def comfort_alerts(tq_p10, sp, zone_ids, cfg):
    """Zones whose p10 temperature drops more than comfort_alert_margin below their setpoint.

    Args:
        tq_p10: (hours, NZ) p10 zone temperatures; sp: (hours, NZ) setpoints (or (NZ,)).
    """
    margin = float(ocfg(cfg, "comfort_alert_margin"))
    tq = np.asarray(tq_p10, float)
    sp = np.asarray(sp, float)
    if sp.ndim == 1:
        sp = np.tile(sp, (tq.shape[0], 1))
    alerts = []
    for z, zid in enumerate(zone_ids):
        if z >= tq.shape[1]:
            break
        drop = sp[:, z] - tq[:, z]
        j = int(np.nanargmax(np.where(np.isfinite(drop), drop, -np.inf))) if np.isfinite(drop).any() else None
        if j is not None and float(drop[j]) > margin:
            alerts.append({"zone": zid, "min_p10": round(float(tq[j, z]), 1),
                           "sp": round(float(sp[j, z]), 1), "drop_k": round(float(drop[j]), 1),
                           "at_h": j})
    return alerts
