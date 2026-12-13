"""EV smart charging: be done by the ready-by time, as cheaply as possible.

Replaces a separate EV charging integration: HeatMind plans the charging current (A) per quarter
hour and the integration writes it to the charger's current-limit entity.

Rules, in order:
1. Not connected, no charge level, or mode "off": 0 A.
2. Mode "now", or below the minimum charge (ev_min_pct): full current now (up to the minimum, then
   the rest is planned as usual).
3. Ready-by (ev_ready, on the days in ev_days): the energy to reach the target (ev_target_pct, capped
   at the car's own target when known) is placed in the cheapest quarters before the deadline,
   counting solar surplus at the sell price. The deadline always wins over the price cap: when the
   cheap quarters are not enough, the latest possible start is used so the car is done in time.
   Mode "solar": only surplus until the latest start; then the grid fills the rest.
4. Opportunistic: below ev_opp_pct, any quarter with a buy price at or under ev_opp_price charges.
5. Price cap (ev_price_cap): optional charging (4) never above it.

The charging speed is learned from the charger's measured power and the car's charge level:
kWh per % (losses included) and the power at full current, so "start x hours before" fits this car.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

STEP_S = 900
HORIZON_H = 36
DEFAULTS = {
    "ev_capacity_kwh": 75.0,    # usable battery of the car
    "ev_eta": 0.90,             # wall -> battery, until learned
    "ev_phases": 3, "ev_volt": 230.0, "ev_min_a": 6.0, "ev_max_a": 16.0,
    "ev_target_pct": 90.0, "ev_min_pct": 30.0, "ev_opp_pct": 70.0, "ev_opp_price": 0.16,
    "ev_price_cap": None, "ev_mode": "cheapest", "ev_ready": "07:30",
    "ev_days": [True, True, True, True, True, False, False],     # Monday .. Sunday
    "ev_margin_h": 0.5,         # be done this long before the ready-by time
}
MODES = ("cheapest", "solar", "now", "off")


def settings(cfg):
    s = dict(DEFAULTS)
    for k in DEFAULTS:
        v = (cfg or {}).get(k)
        if v is not None and v != "":
            s[k] = v
    for k in ("ev_capacity_kwh", "ev_eta", "ev_volt", "ev_min_a", "ev_max_a", "ev_target_pct", "ev_min_pct",
              "ev_opp_pct", "ev_opp_price", "ev_margin_h"):
        s[k] = float(s[k])
    s["ev_phases"] = int(float(s["ev_phases"]))
    if s["ev_price_cap"] is not None:
        s["ev_price_cap"] = float(s["ev_price_cap"])
    if s["ev_mode"] not in MODES:
        s["ev_mode"] = "cheapest"
    days = s["ev_days"]
    s["ev_days"] = [bool(d) for d in (list(days) + [False] * 7)[:7]]
    return s


def amps_to_w(a, s):
    return float(a) * s["ev_volt"] * s["ev_phases"]


def w_to_amps(w, s):
    return float(w) / (s["ev_volt"] * s["ev_phases"])


def _hm(txt, default="07:30"):
    try:
        h, m = str(txt or default).split(":")[:2]
        return int(h), int(m)
    except (TypeError, ValueError):
        h, m = default.split(":")
        return int(h), int(m)


def next_ready(now, s, tz=None):
    """Epoch of the next ready-by moment on an enabled day (within 8 days), or None."""
    h, m = _hm(s["ev_ready"])
    base = datetime.fromtimestamp(now, tz)
    for d in range(0, 8):
        day = base + timedelta(days=d)
        t = day.replace(hour=h, minute=m, second=0, microsecond=0)
        if t.timestamp() <= now:
            continue
        if s["ev_days"][t.weekday()]:
            return t.timestamp()
    return None


# ------------------------------------------------------------------------------------- learning
def learn(store, now, soc_pct, power_w, amps):
    """Update the learned charging speed from one observation (call every cycle).

    store keeps: last {t}, energy_kwh (integrated), ref {soc, energy}, kwh_per_pct (EMA) and w_per_a
    (EMA of the measured power per ampere, so full current = w_per_a x max A).
    Energy is integrated from the measured power; when the charge level rose by >= 2 %, the ratio
    kWh / % is folded into the average (losses included)."""
    now = float(now)
    last = store.get("last")
    if power_w is not None and last is not None and now > last["t"]:
        dt_h = min((now - last["t"]) / 3600.0, 0.5)
        store["energy_kwh"] = float(store.get("energy_kwh") or 0.0) + max(float(power_w), 0.0) * dt_h / 1000.0
    if soc_pct is not None:
        ref = store.get("ref")
        if ref is None or soc_pct < ref["soc"] - 0.5:          # first sample, or the car was driven
            store["ref"] = {"soc": float(soc_pct), "energy": float(store.get("energy_kwh") or 0.0)}
        elif soc_pct - ref["soc"] >= 2.0:
            e = float(store.get("energy_kwh") or 0.0) - ref["energy"]
            if e > 0.1:
                kpp = e / (soc_pct - ref["soc"])
                if 0.1 <= kpp <= 2.5:                          # 10 .. 250 kWh battery: plausible
                    old = store.get("kwh_per_pct")
                    store["kwh_per_pct"] = kpp if old is None else 0.7 * float(old) + 0.3 * kpp
                    store["n"] = int(store.get("n") or 0) + 1
            store["ref"] = {"soc": float(soc_pct), "energy": float(store.get("energy_kwh") or 0.0)}
    if power_w is not None and amps and power_w > 1000:          # W per A: phases x volts, as measured
        per_a = float(power_w) / float(amps)
        store["w_per_a"] = per_a if store.get("w_per_a") is None else 0.8 * float(store["w_per_a"]) + 0.2 * per_a
    store["last"] = {"t": now}
    return store


def speed(store, s):
    """(kWh from the wall per % of charge, W at full current) - learned, else from the settings."""
    kpp = store.get("kwh_per_pct") if store else None
    if kpp is None:
        kpp = s["ev_capacity_kwh"] / 100.0 / s["ev_eta"]
    per_a = (store or {}).get("w_per_a")
    full_w = (per_a * s["ev_max_a"]) if per_a else amps_to_w(s["ev_max_a"], s)
    return float(kpp), float(full_w)


# ----------------------------------------------------------------------------------- the plan
def plan(now, soc_pct, connected, buy_h, t0, s, learned=None, sell_h=None, surplus_w=None, car_target_pct=None,
         tz=None):
    """Charging plan per quarter hour for HORIZON_H hours.

    Args:
        now: epoch seconds.
        soc_pct: the car's charge level (%), None when unknown.
        connected: the car is plugged in.
        buy_h / sell_h: price per hour (EUR/kWh) from t0 (epoch of the first hour).
        s: settings().
        learned: learn() store.
        surplus_w: solar surplus (W) per hour from t0 (spare after the house), optional.
        car_target_pct: the car's own charge limit, when known (charging stops there anyway).
    Returns dict: amps_now, w_now, reason, steps [{t, a, w, why}], ready_t, need_kwh, start_t (latest),
    soc_at_ready, speed {kwh_per_pct, full_w, learned}.
    """
    n = int(HORIZON_H * 3600 / STEP_S)
    q0 = int(now // STEP_S * STEP_S)
    ts = q0 + np.arange(n) * STEP_S
    kpp, full_w = speed(learned or {}, s)
    out = {"steps": [], "amps_now": 0.0, "w_now": 0.0, "reason": "", "ready_t": None, "need_kwh": 0.0,
           "start_t": None, "soc_at_ready": soc_pct,
           "speed": {"kwh_per_pct": round(kpp, 3), "full_w": round(full_w),
                     "learned": bool((learned or {}).get("kwh_per_pct"))}}

    def price_at(arr, t, default):
        if arr is None or not len(arr):
            return default
        i = int((t - t0) // 3600)
        return float(arr[min(max(i, 0), len(arr) - 1)])

    buy = np.array([price_at(buy_h, t, 0.3) for t in ts])
    sell = np.array([price_at(sell_h, t, 0.0) if sell_h is not None else 0.0 for t in ts])
    sur = np.array([max(price_at(surplus_w, t, 0.0), 0.0) if surplus_w is not None else 0.0 for t in ts])
    amps = np.zeros(n)
    why = [""] * n

    def finish(reason):
        for i in range(n):
            out["steps"].append({"t": int(ts[i]), "a": round(float(amps[i]), 1),
                                 "w": round(float(amps_to_w(amps[i], s))), "why": why[i]})
        out["amps_now"] = round(float(amps[0]), 1)
        out["w_now"] = round(float(amps_to_w(amps[0], s)))
        out["reason"] = reason or why[0] or "hold"
        return out

    if not connected:
        return finish("not connected")
    if soc_pct is None:
        return finish("charge level unknown")
    if s["ev_mode"] == "off":
        return finish("EV charging off")
    target = s["ev_target_pct"] if car_target_pct is None else min(s["ev_target_pct"], float(car_target_pct))
    qe = full_w * STEP_S / 3600.0 / 1000.0            # kWh per quarter at full current
    soc = float(soc_pct)
    if s["ev_mode"] == "now":
        k = int(np.ceil(max(target - soc, 0.0) * kpp / qe)) if qe > 0 else 0
        amps[:k] = s["ev_max_a"]
        for i in range(k):
            why[i] = "mode now"
        return finish("charge now (mode now)" if k else "at target")

    # 2. below the minimum: full current now
    i_free = 0
    if soc < s["ev_min_pct"]:
        k = int(np.ceil((s["ev_min_pct"] - soc) * kpp / qe))
        k = min(k, n)
        amps[:k] = s["ev_max_a"]
        for i in range(k):
            why[i] = f"below the minimum {s['ev_min_pct']:.0f} %"
        i_free = k
        soc = s["ev_min_pct"]

    # 3. ready-by
    ready = next_ready(now, s, tz)
    out["ready_t"] = int(ready) if ready else None
    need = max(target - soc, 0.0) * kpp                 # kWh from the wall
    out["need_kwh"] = round(need, 2)
    if ready is not None and need > 0:
        deadline = ready - s["ev_margin_h"] * 3600.0
        idx = [i for i in range(i_free, n) if ts[i] + STEP_S <= deadline]
        if idx:
            k_need = need / qe                          # quarters at full current
            latest = deadline - k_need * STEP_S
            out["start_t"] = int(latest)
            remaining = need
            # solar first (cheapest and the mode 'solar' uses only these before the latest start)
            for i in sorted(idx, key=lambda i: sell[i]):
                if remaining <= 1e-6 or sur[i] < amps_to_w(s["ev_min_a"], s):
                    continue
                a = min(s["ev_max_a"], max(s["ev_min_a"], w_to_amps(sur[i], s)))
                e = amps_to_w(a, s) * STEP_S / 3600.0 / 1000.0
                amps[i] = a
                why[i] = "solar surplus"
                remaining -= e
            if remaining > 1e-6:
                if s["ev_mode"] == "solar":
                    pool = [i for i in idx if amps[i] == 0 and ts[i] >= latest - STEP_S]
                    pool.sort(key=lambda i: ts[i])
                else:
                    pool = [i for i in idx if amps[i] == 0]
                    pool.sort(key=lambda i: (buy[i], -ts[i]))   # cheapest first; ties: later
                for i in pool:
                    if remaining <= 1e-6:
                        break
                    amps[i] = s["ev_max_a"]
                    why[i] = "ready by " + datetime.fromtimestamp(ready, tz).strftime("%H:%M") + \
                             (": cheapest quarters" if s["ev_mode"] != "solar" else ": solar not enough")
                    remaining -= qe
            if remaining > 1e-6:                        # not enough time: everything up to the deadline
                for i in idx:
                    if amps[i] < s["ev_max_a"]:
                        amps[i] = s["ev_max_a"]
                        why[i] = "late: charging to make the ready-by time"
            soc = min(target, soc + need / kpp)
        else:
            k = int(np.ceil(need / qe))
            amps[i_free:i_free + k] = s["ev_max_a"]
            for i in range(i_free, min(n, i_free + k)):
                why[i] = "ready-by time is now: charging"
    out["soc_at_ready"] = round(soc, 1)

    # 4. opportunistic: cheap quarters up to the opportunistic level (or more solar)
    cap = s["ev_price_cap"]
    extra = max(s["ev_opp_pct"] - float(soc_pct), 0.0) * kpp
    for i in range(i_free, n):
        if extra <= 1e-6:
            break
        if amps[i] > 0:
            continue
        cheap = buy[i] <= s["ev_opp_price"] and (cap is None or buy[i] <= cap)
        if cheap:
            amps[i] = s["ev_max_a"]
            why[i] = f"cheap ({buy[i]:.2f} €/kWh)"
            extra -= qe
    return finish(None)


def hourly_w(p, t0, H):
    """The plan as W per hour from t0 for H hours (for the battery and the fuse limit)."""
    out = np.zeros(H)
    for st in p.get("steps") or []:
        i = int((st["t"] - t0) // 3600)
        if 0 <= i < H:
            out[i] += st["w"] * STEP_S / 3600.0
    return out

