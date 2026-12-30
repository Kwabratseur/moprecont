"""7-day RC-network outlook with a calibrated uncertainty band (port of AppDaemon mpc_outlook.py).

The 36 h plan decides; beyond it the energy still matters (battery, EV, grid planning). Once an hour
the fitted RC model runs 7 days ahead: the MPC plan first, the normal (preference) setpoints after.
The band comes from an ensemble (default 40 members), each with
  outdoor temperature   forecast + correlated AR(1) error, spread grows with lead (~0.7 K at 1 day,
                        ~2.5 K at 7 days; x1.6 beyond the forecast)
  sun                   Solcast p10-p90 per day (detailedForecast of the day sensors), else +-35 %
  internal gains        +-15 % per day
  model                 Kalman disturbance at its posterior spread + a slow bias per zone
and is calibrated on reality: every day the forecast daily kWh per lead (1-7 days) is stored,
compared with the measured space-heating kWh once the day is over, and the band per lead is
widened or narrowed so the stated p10-p90 matches the real errors (after >= 3 days per lead).

Outputs (mpc.json 'outlook', AppDaemon shape): hourly P / load / T_o / PV / price bands, zone
temperature bands, daily kWh p10/p50/p90 + cost + tap water, calibration, EV windows, battery
plan, island matrix, comfort alerts, per-source attribution, tap-water shift, and 'autonomy'
(island operation if the grid fails now). Pure python + numpy: the engine passes everything in.
"""
import math
from datetime import datetime, timedelta

import numpy as np

from . import battery as bat_mod

DT = 900
DAYS = 7
SPH = 4


def _r1(a, n=1):
    return [round(float(v), n) for v in a]


# ------------------------------------------------------------------ helpers (AppDaemon parity)
def dhw_shift(dhw_P, price, grid, cap_w=3000.0):
    """Each day's tap-water electricity redistributed over that day's cheapest steps (energy kept).
    Returns (shifted dhw_P, saving EUR, per-day list)."""
    out_P = np.array(dhw_P, float)
    saving, per_day = 0.0, []
    dates = [datetime.fromtimestamp(t).date() for t in grid]
    for d in sorted(set(dates)):
        idx = np.array([k for k, x in enumerate(dates) if x == d])
        if len(idx) < 8 or dhw_P[idx].sum() <= 0:
            continue
        E = dhw_P[idx] * DT
        order = np.argsort(price[idx])
        alloc = np.zeros(len(idx))
        left = float(E.sum())
        for p in order:
            take = min(left, cap_w * DT)
            alloc[p] = take / DT
            left -= take
            if left <= 1e-9:
                break
        out_P[idx] = alloc
        save = float((dhw_P[idx] - alloc) @ price[idx]) * DT / 3.6e6
        saving += save
        per_day.append({"date": d.isoformat(), "kwh": round(float(E.sum() / 3.6e6), 1), "saving_eur": round(save, 3)})
    return out_P, saving, per_day


PV_POLICIES = ("auto", "self_consume", "export_first")


def solar_price(price, surplus, cfg, sell=None):
    """Price a flexible load pays per step: in surplus steps the export value of the own PV it uses
    instead of the grid price, per the pv_policy (auto / self_consume / export_first). ``sell`` is the
    feed-in price per step; without it the fixed feed-in price of the settings."""
    price = np.asarray(price, float)
    pol = (cfg or {}).get("pv_policy") or "auto"
    if pol == "export_first":
        return price
    feed = (cfg or {}).get("feed_in_price")
    fi = np.resize(np.asarray(sell, float), len(price)) if sell is not None else float(feed) if feed is not None else 0.0
    sun = np.asarray(surplus, float) > 50.0
    if pol == "self_consume":
        return np.where(sun, np.minimum(price, fi), price)
    return np.where(sun & (fi < price), fi, price)


def solar_split(surplus, dhw_P, ev, grid, cfg, soc=None):
    """Per day: PV surplus (kWh) and where it goes: tap water and EV in surplus steps, then the
    battery up to its free capacity, the rest exported."""
    dates = [datetime.fromtimestamp(t).date() for t in grid]
    cap = float((cfg or {}).get("battery_capacity_kwh") or 0.0)
    free = cap * max(0.0, 1.0 - float(soc or 0) / 100.0) if cap else 0.0
    out = []
    for d in sorted(set(dates)):
        idx = np.array([k for k, x in enumerate(dates) if x == d])
        sur = np.asarray(surplus, float)[idx]
        if sur.sum() * DT / 3.6e6 < 0.05:
            continue
        flex = np.minimum(sur, np.asarray(dhw_P, float)[idx] + np.asarray(ev, float)[idx])
        used = float(flex.sum() * DT / 3.6e6)
        rest = float(sur.sum() * DT / 3.6e6) - used
        bat = min(rest, free)
        free -= bat
        out.append({"date": d.isoformat(), "surplus_kwh": round(float(sur.sum() * DT / 3.6e6), 1),
                    "self_kwh": round(used, 1), "battery_kwh": round(bat, 1), "export_kwh": round(rest - bat, 1)})
    return {"policy": (cfg or {}).get("pv_policy") or "auto", "days": out}


FLEX_LOADS = [{"name": "washer", "kwh": 1.0, "hours": 2}, {"name": "dryer", "kwh": 2.5, "hours": 2},
              {"name": "dishwasher", "kwh": 1.2, "hours": 2}]


def flex_windows(price_h, t0, cfg, hours_ahead=48):
    """Best start time per shiftable appliance for today and tomorrow: the cheapest run of its
    length on the effective price (own solar valued at the feed-in price, per the pv_policy).
    cfg['flex_loads'] overrides the default washer / dryer / dishwasher."""
    loads = (cfg or {}).get("flex_loads") or FLEX_LOADS
    pr = np.asarray(price_h, float)[:hours_ahead]
    out = []
    for ld in loads:
        n = max(1, int(round(float(ld.get("hours") or 1))))
        if len(pr) < n:
            continue
        run = np.convolve(pr, np.ones(n), "valid") / n
        k = int(np.argmin(run))
        kwh = float(ld.get("kwh") or 1.0)
        out.append({"name": ld.get("name") or "load", "start": int(t0 + 3600 * k), "hours": n,
                    "avg_price": round(float(run[k]), 3), "cost_eur": round(float(run[k]) * kwh, 2),
                    "saving_eur": round(float(run[0] - run[k]) * kwh, 2)})
    return out


def ev_windows(price_h, p90_h, ev_h, t0, cfg):
    """Recommended EV charge windows per day (cheapest hours, penalised for heat-pump p90 load)."""
    max_w = float(cfg.get("ev_max_w", 7400.0))
    pen = float(cfg.get("ev_heat_penalty", 0.02))
    H = len(price_h)
    score = np.asarray(price_h, float) + pen * np.asarray(p90_h, float) / 1000.0
    ev_kwh = np.asarray(ev_h, float) / 1000.0
    dates = [datetime.fromtimestamp(t0 + 3600 * h).date() for h in range(H)]
    out_days = []
    for d in sorted(set(dates)):
        hs = [h for h in range(H) if dates[h] == d]
        target = float(np.sum(ev_kwh[hs]))
        if target <= 0.05:
            target = float(cfg.get("ev_daily_kwh", 0.0))
        if target <= 0.05:
            out_days.append({"date": d.isoformat(), "kwh": None, "windows": []})
            continue
        alloc = {h: 0.0 for h in hs}
        left = target
        for h in sorted(hs, key=lambda x: score[x]):
            e = min(left, max_w / 1000.0)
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
            {"start": datetime.fromtimestamp(t0 + 3600 * w["start"]).isoformat(),
             "hours": w["end"] - w["start"] + 1, "kwh": round(w["kwh"], 1),
             "avg_price": round(float(np.mean(price_h[w["start"]:w["end"] + 1])), 4)} for w in wins]})
    return out_days


def battery_plan(price_h, load_h, pv_h, cfg, soc_pct=None):
    """Greedy 7-day battery plan on the p50 profiles (None without a battery)."""
    cap = float(cfg.get("battery_capacity_kwh") or 0)
    if cap <= 0:
        return None
    bs = bat_mod.settings(cfg)
    max_w = float(cfg.get("battery_max_w", 5000.0))
    usable = cap * (1 - float(cfg.get("battery_reserve", 0.10)))
    soc = (soc_pct / 100.0 * cap) if soc_pct is not None else 0.5 * cap
    soc0, socs = soc, []
    price_h = np.asarray(price_h, float)
    q_lo, q_hi = np.quantile(price_h, [0.25, 0.75])
    plan = np.zeros(len(price_h))
    for h in range(len(price_h)):
        load = max(0.0, float(load_h[h]))
        surplus = max(0.0, float(pv_h[h]) - load)
        if price_h[h] <= q_lo:
            ch = min(max_w, (usable - soc) * 1000.0)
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
    load_h = np.asarray(load_h, float)
    cost_wo = float(np.sum(load_h * price_h) / 1000.0)
    grid_cost = float(np.sum((load_h + plan) * price_h) / 1000.0)
    cost_w = bat_mod.economic_cost(grid_cost, soc0, socs, price_h, bs["eta"], bs["wear"])
    return {"plan_w": _r1(plan, 0), "week_saving_eur": round(cost_wo - cost_w, 2), "cost_without_eur": round(cost_wo, 2),
            "cost_with_eur": round(cost_w, 2), "end_soc_kwh": round(soc, 1), "cap_kwh": cap, "max_w": max_w}


def island_rows(mc, sysd, p, plant, x0, d0, grid, T_o50, T_o10, pv10, I, Qv, att_off, cfg, soc_pct=None):
    """Autonomy if the grid fails at the start of each of the next 7 days, p50 and p10 weather."""
    cap = float(cfg.get("battery_capacity_kwh") or 0)
    reserve = float(cfg.get("battery_reserve", 0.10))
    avail = max(0.0, (soc_pct or 0) / 100 - reserve) * cap if cap else 0.0
    rows = []
    for d in range(DAYS):
        k0 = d * 24 * SPH
        if k0 >= len(grid):
            break
        row = {"day": d, "date": datetime.fromtimestamp(grid[k0]).date().isoformat()}
        for tag, To, pv in (("p50", T_o50, None), ("p10", T_o10, pv10)):
            try:
                inp = {"T_o": To[k0:], "T_att": (To + att_off)[k0:], "S": np.zeros(len(grid) - k0),
                       "I": I[k0:], "Qv": Qv[k0:]}
                a = mc.autonomy(sysd, p, plant, x0, np.asarray(d0, float), inp,
                                t_min=float(cfg.get("survival_temp", 17.0)), sup=float(cfg.get("survival_supply", 35.0)),
                                essential_w=float(cfg.get("essential_load_w", 300.0)),
                                pv_w=None if pv is None else pv[k0:],
                                battery_kwh=avail, battery_cap_kwh=cap * (1 - reserve))
                row[f"coast_h_{tag}"] = a["coast_h"]
                row[f"heat_kwh_day_{tag}"] = a["heat_kwh_day"]
                row[f"hours_{tag}"] = a["hours"] if cap else None
            except Exception:
                row[f"coast_h_{tag}"] = None
        rows.append(row)
    return rows


def comfort_alerts(tq, sp, zones, huniq, hmask, margin=1.0):
    """Zones whose p10 temperature drops more than ``margin`` below their setpoint on a day."""
    H = tq.shape[1]
    sp_h = sp[:H * SPH:SPH, :]
    alerts = []
    for zi, z in enumerate(zones):
        p10_h = tq[0][:, zi]
        for d in huniq:
            msk = hmask[d]
            if msk.sum() < 8:
                continue
            k = np.where(msk)[0]
            j = int(k[np.argmin(p10_h[k])])
            if p10_h[j] < sp_h[j, zi] - margin:
                alerts.append({"zone": z["id"], "name": z["name"], "date": d.isoformat(),
                               "min_p10": round(float(p10_h[j]), 1), "sp": round(float(sp_h[j, zi]), 1)})
    return alerts


def disturbance_spread(d_hist, nz, now):
    """Spread (W) of the daily mean Kalman disturbance per zone over the last week.
    d_hist: per zone a list of [t, d] samples (the ring's '<room>|d')."""
    out = np.full(nz, 120.0)
    for z, pts in enumerate(d_hist[:nz]):
        by_day = {}
        for t, v in pts or []:
            if v is not None and now - 7 * 86400 <= t <= now:
                by_day.setdefault(datetime.fromtimestamp(t).date(), []).append(float(v))
        means = [np.mean(v) for v in by_day.values() if len(v) >= 48]
        if len(means) >= 3:
            out[z] = float(np.clip(np.std(means) + 30.0, 30.0, 400.0))
    return out


# ------------------------------------------------------------------ calibration (learning the band)
def measured_heating_kwh(week, date_iso):
    """What space heating used on a past local day (electricity, or the gas or heat of a boiler) from the week
    dataset, tap-water steps removed."""
    used = "F" if "F" in (week or {}) else "P"
    if not week or used not in week:
        return None
    d = datetime.fromisoformat(date_iso)
    a, b = d.timestamp(), (d + timedelta(days=1)).timestamp()
    g = week["grid"]
    sel = (g >= a) & (g < b)
    P = week[used][sel]
    # tap-water share per step: the detected fraction (tank rise / outlet above the supply setpoint),
    # the heat pump's own flag only as fallback: it is often off while the boiler is being loaded,
    # which counted the boiler's electricity as space heating
    if "dhw_frac" in week:
        dhw = week["dhw_frac"][sel]
    else:
        dhw = week["dhw"][sel] if "dhw" in week else np.zeros(sel.sum())
    ok = np.isfinite(P)
    if ok.sum() < 72:                     # 18 of 24 h known: scaled up to the full day below
        return None
    heat = P[ok] * (1 - np.nan_to_num(dhw[ok]))
    return float(heat.sum() * DT / 3.6e6 * 96 / ok.sum())


LOG_V = 2   # forecasts logged before moprecont 0.7 (Kalman without heat inputs) are not compared


def log_outlook(state, daily, today_iso):
    """Keep, per target day and lead, the forecast made at the first outlook of each day.

    Entry: [p10, p50, p90, LOG_V]; older 3-element entries are ignored by :func:`update_cal`.
    """
    log = state.setdefault("outlook_log", {})
    made = state.setdefault("outlook_made", {})
    if made.get("date") == today_iso:
        return False
    made["date"] = today_iso
    for d in daily:
        if d["lead"] >= 1 and not d["partial"]:
            log.setdefault(d["date"], {})[str(d["lead"])] = [d["heat_p10"], d["heat_p50"], d["heat_p90"], LOG_V]
    return True


def update_cal(state, week, today):
    """Compare stored daily forecasts with the measured heating kWh and update the band factor per
    lead: RMS of the normalised errors over the last 14 comparisons, 0.7-3, used from 3 on.

    Cheap and idempotent (recomputed from the log), so it runs on every outlook: a day whose
    measurements were not complete yet (the week dataset refreshes every 6 h) is picked up later
    the same day instead of a day later.
    """
    log = state.get("outlook_log", {})
    if not week or not ("P" in week or "F" in week):
        # the measured week is not loaded yet (right after a restart): keep the last calibration
        # instead of marking every day as waiting and dropping the band factors
        return state.get("outlook_cal")
    errs, hist, waiting = {}, [], []
    for date_iso, leads in sorted(log.items()):
        if datetime.fromisoformat(date_iso).date() >= today:
            continue
        meas = measured_heating_kwh(week, date_iso)
        if meas is None:
            waiting.append(date_iso)              # shown in the UI: why a finished day is not compared
            continue
        fc = {}
        for L, v in leads.items():
            if len(v) < 4 or v[3] < LOG_V:
                continue                          # made by an older model: not representative
            p10, p50, p90 = v[:3]
            sd = max((p90 - p10) / 2.56, 0.05)
            errs.setdefault(L, []).append(((meas - p50) / sd, meas - p50))
            fc[L] = p50
        if fc:
            hist.append({"date": date_iso, "measured": round(meas, 1), "fc": fc})
    factor = {}
    for L, v in errs.items():
        if len(v) >= 3:
            z = np.array([a for a, _ in v[-14:]])
            factor[L] = round(float(np.clip(np.sqrt(np.mean(z ** 2)), 0.7, 3.0)), 2)
    state["outlook_cal"] = {"factor": factor, "n": {L: len(v) for L, v in errs.items()},
                            "bias": {L: round(float(np.mean([b for _, b in v[-14:]])), 2) for L, v in errs.items()},
                            "history": hist[-10:], "waiting": waiting[-7:],
                            "logged": sorted(k for k in log if k < today.isoformat())[-7:]}
    cut = (today - timedelta(days=8)).isoformat()
    state["outlook_log"] = {k: v for k, v in log.items() if k >= cut}
    return state["outlook_cal"]


# ------------------------------------------------------------------ the ensemble
def run(mc, ctx, members=40, seed=None, attr_members=6):
    """Run the 7-day ensemble.

    ctx keys:
      grid (N,) epoch per 15-min step from now; n_plan; sp_plan (n_plan, NC); sup_plan (n_plan,);
      sp_base (NC,) preference setpoints; sup_base (float); T_o (N,); no_fc (N,) bool;
      att_off (N,); I (N,); Qv (N,); price (N,), price_lo/price_hi/price_known (N,) or None;
      pv50/pv10/pv90 (N,) PV W (Solcast) or None; dhw_P (N,); ev (N,) W; base_load_w;
      sysd, p, plant, x0, d0, Pdd (NZ,) disturbance variance; sd_b (NZ,); zones [{id,name}] (NC);
      cfg (outlook settings); cal (factor per lead); battery_soc (%) or None.
    """
    grid = np.asarray(ctx["grid"], float)
    N = len(grid)
    NC, NZ = mc.NC, mc.NZ
    n_plan = int(min(ctx["n_plan"], N))
    sp = np.tile(np.asarray(ctx["sp_base"], float)[:NC], (N, 1))
    sup = np.full(N, float(ctx["sup_base"]))
    sp[:n_plan] = np.asarray(ctx["sp_plan"], float)[:n_plan, :NC]
    sup[:n_plan] = np.asarray(ctx["sup_plan"], float)[:n_plan]
    T_o = np.asarray(ctx["T_o"], float)
    no_fc = np.asarray(ctx["no_fc"], bool)
    plant, p, sysd = ctx["plant"], ctx["p"], ctx["sysd"]
    ratio = mc.solar_gain_forecast(plant, grid, np.ones(N))       # window gain per PV watt, per step
    if ctx.get("pv50") is not None:
        S50, S10, S90 = (np.asarray(ctx[k], float) for k in ("pv50", "pv10", "pv90"))
        no_sun = np.zeros(N, bool)
    else:
        S50 = S10 = S90 = np.zeros(N)
        no_sun = np.ones(N, bool)
    I = np.asarray(ctx["I"], float)
    Qv = np.asarray(ctx["Qv"], float)
    att_off = np.asarray(ctx["att_off"], float)
    cfg = ctx.get("cfg") or {}
    rng = np.random.default_rng(seed)
    lead_h = (grid - grid[0]) / 3600.0
    sig_T = np.minimum(0.4 + 0.0125 * lead_h, 4.0) * np.where(no_fc, 1.6, 1.0)
    rho = math.exp(-DT / (12 * 3600.0))
    d0 = np.asarray(ctx["d0"], float)
    sd_d = np.sqrt(np.clip(np.asarray(ctx["Pdd"], float), 0, 400.0 ** 2))
    sd_b = np.asarray(ctx["sd_b"], float)
    day_idx = ((grid - grid[0]) // 86400).astype(int)
    dates = [datetime.fromtimestamp(t).date() for t in grid]
    uniq = sorted(set(dates))
    dmask = {d: np.array([x == d for x in dates]) for d in uniq}
    price = np.asarray(ctx["price"], float)
    pr_lo = np.asarray(ctx.get("price_lo") if ctx.get("price_lo") is not None else price, float)
    pr_hi = np.asarray(ctx.get("price_hi") if ctx.get("price_hi") is not None else price, float)
    known = np.asarray(ctx.get("price_known") if ctx.get("price_known") is not None else np.ones(N, bool), bool)
    dhw_P = np.asarray(ctx["dhw_P"], float)
    base_w = float(cfg.get("base_load_w", 400.0))
    if ctx.get("base_w") is not None:          # 1.11: the measured hour-of-day profile per step
        base_w = np.resize(np.asarray(ctx["base_w"], float), N)
    # solar surplus policy (#97): what a kWh of own PV is worth decides where flexible loads go.
    # auto = use it yourself when exporting earns less than buying (almost always without net
    # metering); self_consume = always; export_first = plan on the grid price only.
    pv_on = ctx.get("pv50") is not None
    surplus = np.clip(S50 - base_w, 0.0, None) if pv_on else np.zeros(N)
    eff_price = solar_price(price, surplus, cfg, ctx.get("sell")) if pv_on else price
    dhw_shift_out = None
    if cfg.get("dhw_shift", True) and dhw_P.sum() > 0:
        dhw_P, sav, days = dhw_shift(dhw_P, eff_price, grid, float(cfg.get("dhw_max_w", 3000.0)))
        dhw_shift_out = {"saving_eur": round(sav, 2), "days": days}
    ev = np.nan_to_num(np.asarray(ctx["ev"], float))
    extra_w = ev + base_w

    def run1(To, S, Ii, dz, bias):
        inp = {"T_o": To, "T_att": To + att_off, "S": S, "I": Ii, "Qv": Qv}
        pp = dict(p, b=np.asarray(p["b"], float) + bias)
        return mc.simulate(sysd, pp, plant, ctx["x0"], dz, inp, sp, sup)

    def make_e():
        e = np.empty(N)
        x = 0.0
        for k in range(N):
            x = rho * x + math.sqrt(1 - rho * rho) * rng.standard_normal()
            e[k] = x
        return e

    def make_sun(e):
        q = np.clip(rng.normal(0, 1, DAYS + 1)[day_idx] * 0.85 + 0.15 * e, -2.5, 2.5)
        S = np.where(q >= 0, S50 + q / 1.28 * (S90 - S50), S50 + q / 1.28 * (S50 - S10))
        return np.maximum(S, 0) * ratio

    central = run1(T_o, ratio * S50, I, d0, np.zeros(NZ))
    # the energy that heating costs: electricity, or the gas or heat of a boiler, at its own price. P stays electric:
    # it is what the battery and the grid see
    used = "F" if "F" in central else "P"
    price_used = np.asarray(ctx["price_fuel"], float) if used == "F" and ctx.get("price_fuel") is not None else price
    P_m, U_m = np.empty((members, N)), np.empty((members, N))
    T_m = np.empty((members, N, NZ))
    To_m = np.empty((members, N))
    S_m = np.empty((members, N))
    for m in range(members):
        e = make_e()
        To = T_o + sig_T * e
        S = make_sun(e)
        Ii = I * (1 + 0.15 * rng.normal(0, 1, DAYS + 1)[day_idx])
        dz = d0 + sd_d * rng.standard_normal(NZ)
        bias = sd_b * rng.standard_normal(NZ)
        r = run1(To, S, Ii, dz, bias)
        P_m[m], U_m[m] = r["P"], r[used]
        T_m[m] = r["T"][1:, :NZ]
        To_m[m] = To
        S_m[m] = S
    # per-source attribution of the weekly heating band
    src_sd = {}
    am = max(2, int(attr_members))
    for tag, which in (("T_o", "T"), ("zon", "S"), ("internal", "I"), ("model", "M")):
        wk = []
        for _ in range(am):
            e = make_e()
            To, S, Ii, dz, bias = T_o, ratio * S50, I, d0, np.zeros(NZ)
            if which == "T":
                To = T_o + sig_T * e
            elif which == "S":
                S = make_sun(e)
            elif which == "I":
                Ii = I * (1 + 0.15 * rng.normal(0, 1, DAYS + 1)[day_idx])
            else:
                dz = d0 + sd_d * rng.standard_normal(NZ)
                bias = sd_b * rng.standard_normal(NZ)
            wk.append(float(run1(To, S, Ii, dz, bias)[used].sum() * DT / 3.6e6))
        src_sd[tag] = round(float(np.std(wk)), 2)
    cal = ctx.get("cal") or {}
    daily = []
    for d in uniq:
        msk = dmask[d]
        if msk.sum() < 8:
            continue
        e_m = U_m[:, msk].sum(axis=1) * DT / 3.6e6
        e_c = float(central[used][msk].sum() * DT / 3.6e6)
        dhw = float(dhw_P[msk].sum() * DT / 3.6e6)
        lead = (d - uniq[0]).days
        f = float(cal.get(str(lead), 1.0))
        p10, p50, p90 = np.percentile(e_m, [10, 50, 90])
        p10, p90 = p50 - f * (p50 - p10), p50 + f * (p90 - p50)
        cost = float(np.sum(central[used][msk] * price_used[msk] + dhw_P[msk] * price[msk]) * DT / 3.6e6)
        p10, p50, p90 = float(p10), float(p50), float(p90)
        daily.append({"date": d.isoformat(), "lead": lead, "partial": bool(msk.sum() < 96),
                      "p10": round(max(0.0, p10) + dhw, 1), "p50": round(p50 + dhw, 1), "p90": round(p90 + dhw, 1),
                      "central": round(e_c + dhw, 1), "dhw": round(dhw, 1), "cost": round(cost, 2),
                      "heat_p10": round(max(0.0, p10), 2), "heat_p50": round(p50, 2), "heat_p90": round(p90, 2),
                      "factor": round(f, 2)})
    H = N // SPH
    hr = lambda a: a[..., :H * SPH].reshape(a.shape[:-1] + (H, SPH)).mean(axis=-1)
    Ph = hr(P_m) + hr(dhw_P)[None, :]
    Lh = Ph + hr(extra_w)[None, :]
    pv_h = hr(S50)
    Lq10, Lq50, Lq90 = np.percentile(Lh, [10, 50, 90], axis=0)
    lead_day = np.minimum((np.arange(H) * 3600) // 86400, DAYS - 1)
    fac = np.array([float(cal.get(str(int(L)), 1.0)) for L in lead_day])
    q10, q50, q90 = np.percentile(Ph, [10, 50, 90], axis=0)
    q10, q90 = q50 - fac * (q50 - q10), q50 + fac * (q90 - q50)
    Tz = T_m[:, :H * SPH:SPH, :]
    tq = np.percentile(Tz, [10, 50, 90], axis=0)
    toq = np.percentile(To_m[:, :H * SPH:SPH], [10, 50, 90], axis=0)
    sq = np.percentile(hr(S_m / np.maximum(ratio, 1e-6)[None, :]), [10, 50, 90], axis=0)
    price_h = hr(price)
    load_out = {"p10": _r1(np.maximum(Lq10, 0), 0), "p50": _r1(np.maximum(Lq50, 0), 0),
                "p90": _r1(np.maximum(Lq90, 0), 0), "net50": _r1(np.maximum(Lq50, 0) - pv_h, 0),
                "ev50": _r1(hr(ev), 0), "pv50": _r1(pv_h, 0), "base_w": round(float(np.mean(base_w)), 0)}
    ev_days = ev_windows(hr(eff_price), q90, hr(ev), grid[0], cfg)
    solar = solar_split(surplus, dhw_P, ev, grid, cfg, ctx.get("battery_soc")) if pv_on else None
    bs = ctx.get("battery")
    if bs:
        from . import battery as bat_mod
        cap = bs["cap"]
        soc_k = None if ctx.get("battery_soc") is None else float(ctx["battery_soc"]) / 100.0 * cap
        sell = ctx.get("sell")
        sell_h = hr(np.resize(np.asarray(sell, float), N)) if sell is not None else np.zeros(H)
        # forecast margin per hour: how much worse the net load can be (load p90 - p50, solar p50 - p10)
        margin_h = np.maximum(Lq90 - Lq50, 0) + (np.maximum(pv_h - hr(S10), 0) if pv_on else 0.0)
        # more in reserve for a storm (all week) and for cold (only from the user's anticipation time before it)
        storm = float(ctx.get("snap_strength") or 0.0)
        from .outlook import cold_ahead
        cold = cold_ahead(toq[0], ctx.get("t_out_now"), ctx.get("t_out_past"), float(ctx.get("cold_hours") or 0.0), cfg)
        bat = bat_mod.optimise(price_h, sell_h, np.maximum(Lq50, 0), pv_h, bs, soc_k,
                               ev_h=hr(ev), flex_h=hr(dhw_P), snap_strength=np.maximum(storm, cold),
                               load_p90=np.maximum(Lq90, 0), margin_w=margin_h)
        extra = np.flatnonzero(cold > storm)
        if len(extra):
            bat["cold"] = {"from_t": int(grid[0] + 3600 * extra[0]), "to_t": int(grid[0] + 3600 * (extra[-1] + 1)),
                           "kwh": round(float((cold - storm).max()) * 0.5 * max(0.0, cap - bs["safety_kwh"]), 1)}
        bat["margin_h"] = _r1(margin_h, 0)
        bat["sell_h"] = _r1(sell_h, 3)
        bat["buy_h"] = _r1(price_h, 3)
        # the inputs, so the engine can re-plan the next hours every cycle and draw the timeline
        bat["load_h"] = _r1(np.maximum(Lq50, 0), 0)
        bat["pv_h"] = _r1(pv_h, 0)
        bat["ev_h"] = _r1(hr(ev), 0)
        bat["dhw_h"] = _r1(hr(dhw_P), 0)
        prev_tr = ctx.get("battery_tradeoff")
        if prev_tr:       # the sweep of an earlier outlook (a few hours old), with the current setting
            bat["tradeoff"] = dict(prev_tr, reused=True,
                                   current={"trading": round(bs.get("trading", 0.5), 2),
                                            "safety_pct": round(100.0 * bs["safety_kwh"] / cap, 1)})
        else:
            try:      # trade-off behind the sliders, on the first 72 h (15 plans)
                k = 72
                bat["tradeoff"] = bat_mod.tradeoff(price_h[:k], sell_h[:k], np.maximum(Lq50, 0)[:k], pv_h[:k], bs,
                                                   soc_k, ev_h=hr(ev)[:k], flex_h=hr(dhw_P)[:k])
                bat["tradeoff"]["t"] = int(grid[0])
            except Exception as err:  # noqa: BLE001 - optional view
                bat["tradeoff"] = {"error": repr(err)}
    else:
        bat = battery_plan(price_h, np.maximum(Lq50, 0), pv_h, cfg, ctx.get("battery_soc"))
    island = island_rows(mc, sysd, p, plant, ctx["x0"], d0, grid, T_o, np.repeat(toq[0], SPH),
                         np.repeat(sq[0], SPH), I, Qv, att_off, cfg, ctx.get("battery_soc"))
    # expected COP per hour: the central run's water temperature against the outdoor band
    # (a colder hour, p10, gives the lower COP); shown next to the electric power on the 7-day view
    cop_out = None
    try:
        tw_h = hr(np.asarray(central["Tw"], float))
        cop_out = {"p10": _r1(mc.cop(plant, tw_h, toq[0]), 2), "p50": _r1(mc.cop(plant, tw_h, toq[1]), 2),
                   "p90": _r1(mc.cop(plant, tw_h, toq[2]), 2), "heating": [bool(v > 50) for v in hr(central["Qh"])]}
    except Exception:
        cop_out = None
    hdates = [datetime.fromtimestamp(grid[0] + 3600 * h).date() for h in range(H)]
    huniq = sorted(set(hdates))
    hmask = {d: np.array([x == d for x in hdates]) for d in huniq}
    alerts = comfort_alerts(tq, sp, ctx["zones"], huniq, hmask, float(cfg.get("comfort_alert_margin", 1.0)))
    # island operation if the grid fails now (dashboard 'autonomy' card; AppDaemon MPCEngine.island)
    autonomy = None
    try:
        cap = float(cfg.get("battery_capacity_kwh") or 0)
        reserve = float(cfg.get("battery_reserve", 0.10))
        soc = ctx.get("battery_soc")
        autonomy = mc.autonomy(sysd, p, plant, ctx["x0"], d0,
                               {"T_o": T_o, "T_att": T_o + att_off, "S": np.zeros(N), "I": I, "Qv": Qv},
                               t_min=float(cfg.get("survival_temp", 17.0)), sup=float(cfg.get("survival_supply", 35.0)),
                               essential_w=float(cfg.get("essential_load_w", 300.0)),
                               pv_w=S10 if ctx.get("pv10") is not None else None,
                               battery_kwh=max(0.0, (soc or 0) / 100 - reserve) * cap if cap else 0.0,
                               battery_cap_kwh=cap * (1 - reserve))
    except Exception:
        autonomy = None
    return {"t0": int(grid[0]), "step_s": 3600, "n": H, "members": members, "plan_h": n_plan // SPH,
            "P": {"p10": _r1(np.maximum(q10, 0), 0), "p50": _r1(q50, 0), "p90": _r1(q90, 0),
                  "central": _r1(hr(central["P"]) + hr(dhw_P), 0)},
            # gas or district heat (W); None when the house heats with electricity
            "F": None if used == "P" else dict(zip(("p10", "p50", "p90"), (
                _r1(np.maximum(v, 0), 0) for v in np.percentile(hr(U_m), [10, 50, 90], axis=0)))),
            "load": load_out,
            "cop": cop_out,
            "T_o": {"p10": _r1(toq[0]), "p50": _r1(toq[1]), "p90": _r1(toq[2]), "no_forecast_h": int(no_fc.sum() // SPH)},
            "pv": {"p10": _r1(sq[0], 0), "p50": _r1(sq[1], 0), "p90": _r1(sq[2], 0), "no_solcast_h": int(no_sun.sum() // SPH)},
            "zones": [{"id": z["id"], "name": z["name"], "p10": _r1(tq[0][:, i]), "p50": _r1(tq[1][:, i]),
                       "p90": _r1(tq[2][:, i]), "sp": _r1(sp[:H * SPH:SPH, i])} for i, z in enumerate(ctx["zones"][:NC])],
            "price": {"p10": _r1(hr(pr_lo), 3), "p50": _r1(price_h, 3), "p90": _r1(hr(pr_hi), 3),
                      "known_h": int(known[:H * SPH].sum() // SPH)},
            "daily": daily, "ev_windows": ev_days, "flex_windows": flex_windows(hr(eff_price), grid[0], cfg), "battery": bat, "island": island, "solar": solar,
            "alerts": alerts, "comfort_alerts": alerts, "dhw_shift": dhw_shift_out, "autonomy": autonomy,
            "sources": {"sd_bias_w": _r1(sd_b, 0), "sd_d_w": _r1(sd_d, 0),
                        "week_kwh_sd": {"T_o": src_sd.get("T_o"), "zon": src_sd.get("zon"),
                                        "internal": src_sd.get("internal"), "model": src_sd.get("model")}}}
