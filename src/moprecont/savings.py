"""What comfort costs and what HeatMind saved (moprecont 1.9).

comfort_cost(): an estimate, from the fitted model, of what a warmer or cooler setpoint costs per
week: heat loss H (W/K, transmission + ventilation) x the change x the heating hours, divided by the
heat pump's COP, times the mean price. Whole day, and evenings only (17-23 h).

Ledger: one row per day with the heating saving the plan reported (baseline minus plan, scaled to a
day), the battery's measured saving (energy out at the price it replaced, minus what it cost) and
the car's charging cost against charging at once. Kept for 400 days; weeks and months are sums.
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta

import numpy as np

STEPS_K = (-1.5, -1.0, -0.5, 0.5, 1.0)
KEEP_DAYS = 400


def comfort_cost(h_w_k, t_out, sp_mean, price_mean, cop=3.0, steps=STEPS_K):
    """[{dk, week_eur, evening_eur}] for setpoint changes dk (K). Heating hours: the share of the
    forecast with the outside below the setpoint minus 2 K (no heat is needed above it)."""
    t = np.asarray(t_out, float)
    t = t[np.isfinite(t)]
    if not len(t) or not h_w_k or not price_mean:
        return None
    frac = float(np.mean(t < float(sp_mean) - 2.0))
    cop = max(float(cop or 3.0), 1.0)
    out = []
    for dk in steps:
        kwh_week = float(h_w_k) * dk * 168.0 * frac / 1000.0 / cop
        eur = kwh_week * float(price_mean)
        out.append({"dk": dk, "week_eur": round(eur, 2), "evening_eur": round(eur * 6.0 / 24.0, 2),
                    "week_kwh": round(kwh_week, 1)})
    return {"points": out, "h_w_k": round(float(h_w_k), 1), "heating_share": round(frac, 2),
            "cop": round(cop, 2), "price": round(float(price_mean), 3)}


def record(store, now, heat_saving_day=None, battery_eur=None, ev_cost=None, ev_base=None):
    """Update today's row (the latest values win; heat is averaged over the day's cycles)."""
    day = datetime.fromtimestamp(float(now)).strftime("%Y-%m-%d")
    rows = store.setdefault("days", [])
    if not rows or rows[-1]["date"] != day:
        rows.append({"date": day, "heat_eur": 0.0, "heat_n": 0, "battery_eur": 0.0, "ev_eur": 0.0, "ev_base_eur": 0.0})
    r = rows[-1]
    if heat_saving_day is not None and np.isfinite(heat_saving_day):
        r["heat_eur"] = round((r["heat_eur"] * r["heat_n"] + float(heat_saving_day)) / (r["heat_n"] + 1), 3)
        r["heat_n"] += 1
    if battery_eur is not None:
        r["battery_eur"] = round(float(battery_eur), 3)
    if ev_cost is not None:
        r["ev_eur"] = round(float(ev_cost), 3)
    if ev_base is not None:
        r["ev_base_eur"] = round(float(ev_base), 3)
    cut = (date.fromisoformat(day) - timedelta(days=KEEP_DAYS)).isoformat()
    store["days"] = [x for x in rows if x["date"] >= cut]
    return store


def ev_step(store, now, power_w, price, dt_s=900.0):
    """Car charging cost today: energy x price, and the 'charge at once' baseline (the same energy at
    the price of the first hour of the session)."""
    day = datetime.fromtimestamp(float(now)).strftime("%Y-%m-%d")
    st = store.setdefault("ev_today", {"date": day, "kwh": 0.0, "eur": 0.0, "base_eur": 0.0, "session_price": None})
    if st["date"] != day:
        st.update(date=day, kwh=0.0, eur=0.0, base_eur=0.0)
    if power_w is None or price is None:
        return st
    if power_w > 500:
        kwh = power_w * dt_s / 3600.0 / 1000.0
        if st.get("session_price") is None:
            st["session_price"] = float(price)
        st["kwh"] += kwh
        st["eur"] += kwh * float(price)
        st["base_eur"] += kwh * float(st["session_price"])
    elif power_w < 100:
        st["session_price"] = None
    return st


def summary(store, today=None):
    """Totals per ISO week (last 12) and per month (last 12): heating, battery, car (vs at once)."""
    rows = store.get("days") or []
    weeks, months = {}, {}
    for r in rows:
        d = date.fromisoformat(r["date"])
        wk = f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}"
        mo = d.strftime("%Y-%m")
        ev = (r.get("ev_base_eur") or 0.0) - (r.get("ev_eur") or 0.0)
        for bucket, key in ((weeks, wk), (months, mo)):
            b = bucket.setdefault(key, {"heat_eur": 0.0, "battery_eur": 0.0, "ev_eur": 0.0, "days": 0})
            b["heat_eur"] += r.get("heat_eur") or 0.0
            b["battery_eur"] += r.get("battery_eur") or 0.0
            b["ev_eur"] += ev
            b["days"] += 1
    fmt = lambda b: [{"period": k, **{kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()}}
                     for k, v in sorted(b.items())][-12:]
    return {"weeks": fmt(weeks), "months": fmt(months), "days": rows[-14:]}
