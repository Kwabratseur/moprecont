"""Home-battery benchmark: moprecont's battery planner against a ladder of reference controllers.

The same simulated house runs one week per season under five controllers:

1. naive      - no battery: every kWh the house needs is bought, every spare kWh exported.
2. simple     - self-consumption, as most batteries do out of the box: charge from solar surplus,
                discharge to cover the house, never from or to the grid on purpose.
3. advanced   - a linear programme on the forecasts (36 h ahead), re-planned every hour, first hour
                applied (the textbook receding-horizon controller, the approach HAEO takes).
4. best       - the same linear programme over the whole week with the *real* prices, use and solar
                (perfect foresight): the most any controller could save. 100 %.
5. moprecont  - battery.optimise() exactly as HeatMind runs it: 36 h ahead on the forecasts,
                re-planned every hour, first hour applied; trading slider at 1 (arbitrage, the same
                freedom as 3 and 4). moprecont_bill: the default slider 0.5 (lower bill: no selling
                from the battery for profit), shown for reference, not gated.

Every controller gets the same forecasts (3, 5) or truth (4), the same physics (rated power, one-way
efficiency, safety floor) and the same end-of-week rule (energy left in the battery is worth the
median buy price after losses), so the costs are comparable. Score = share of the maximum saving:
(naive - x) / (naive - best).

Data: hourly Dutch day-ahead prices for four representative weeks (bench/data, public market data,
dates removed); houses, use, solar and forecast errors are synthetic and seeded, so a run is
reproducible bit for bit. No data from any real home.

    python -m bench.battery_bench --out /tmp/battery_bench.json [--gate]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

from moprecont import battery as bt

HERE = os.path.dirname(os.path.abspath(__file__))
WEEKS = ("spring", "summer", "autumn", "winter")
HORIZON = 36
ETA = 0.95
WEAR = 0.02
SAFETY_PCT = 10.0
# NL retail on top of the market price (energy tax + supplier markup, then VAT); export at market
TAX_MARKUP = 0.13
VAT = 1.21
SELL_OFFSET = -0.01
# the CI gate: moprecont must keep this share of the maximum saving on every house (mean over the
# four weeks) and never lose to the simple controller
GATE_MIN_CAPTURE = 0.85

HOUSES = {
    "no_pv": {"label": "no solar · 10 kWh", "cap": 10.0, "max_w": 5000, "pv_kwp": 0.0, "hp_kw": 0.0, "ev": False,
              "base_kwh_day": 8.0},
    "pv": {"label": "4 kWp solar · 10 kWh", "cap": 10.0, "max_w": 5000, "pv_kwp": 4.0, "hp_kw": 0.0, "ev": False,
           "base_kwh_day": 9.0},
    "pv_ev": {"label": "6 kWp · EV · 16 kWh", "cap": 16.0, "max_w": 8000, "pv_kwp": 6.0, "hp_kw": 0.0, "ev": True,
              "base_kwh_day": 9.0},
    "heat_pump": {"label": "heat pump · 3 kWp · 32 kWh", "cap": 32.0, "max_w": 10000, "pv_kwp": 3.0, "hp_kw": 2.5,
                  "ev": False, "base_kwh_day": 8.0},
}
SEASON = {  # PV yield factor, heat-pump duty (0..1, mean), outdoor-driven
    "spring": (0.85, 0.15), "summer": (1.0, 0.0), "autumn": (0.45, 0.35), "winter": (0.18, 0.7)}


def load_prices():
    with open(os.path.join(HERE, "data", "nl_dayahead_weeks.json")) as f:
        d = json.load(f)
    return {w: np.asarray(d[w], float) for w in WEEKS}


def house_week(house, week, seed):
    """Real (actual) load and PV in W for 168 h, plus the forecasts a controller sees."""
    rng = np.random.default_rng(seed)
    h = np.arange(168) % 24
    # base use: night low, morning bump, evening peak
    shape = 0.55 + 0.35 * np.exp(-((h - 8) / 1.8) ** 2) + 1.0 * np.exp(-((h - 19) / 2.5) ** 2)
    base = house["base_kwh_day"] * 1000.0 * shape / shape[:24].sum()
    base = base * rng.lognormal(0.0, 0.25, 168)
    pv_f, hp_duty = SEASON[week]
    # solar: a bell over the day, a cloudiness per day and per hour
    sun = np.clip(np.cos((h - 13) / 7.0 * np.pi / 2), 0, None) ** 1.5
    cloud_day = np.repeat(rng.uniform(0.25, 1.0, 7), 24)
    pv = house["pv_kwp"] * 1000.0 * 0.75 * pv_f * sun * cloud_day * rng.uniform(0.75, 1.0, 168)
    # heat pump: duty follows a daily cold curve (more at night/morning), cold days vary
    hp = np.zeros(168)
    if house["hp_kw"] > 0 and hp_duty > 0:
        cold_day = np.repeat(rng.uniform(0.6, 1.4, 7), 24)
        duty = np.clip(hp_duty * cold_day * (1.15 - 0.3 * np.cos((h - 3) / 24 * 2 * np.pi)), 0, 1)
        hp = house["hp_kw"] * 1000.0 * duty
    ev = np.zeros(168)
    if house["ev"]:
        for d in range(7):
            if rng.random() < 0.6:                      # plugged in that evening: 2-3 h at 7 kW
                s = d * 24 + 18 + int(rng.integers(0, 3))
                ev[s:s + int(rng.integers(2, 4))] = 7000.0
    load = base + hp + ev
    # forecasts: multiplicative errors that grow with lead time are applied per plan (see fc());
    # here only a per-hour noise seed
    return {"load": load, "pv": pv, "rng_seed": seed + 1000}


def tariff(spot):
    buy = VAT * (spot + TAX_MARKUP)
    sell = spot + SELL_OFFSET
    return buy, sell


def fc(true, t, H, rng, sigma, persist=None):
    """Forecast of `true` from hour t for H hours: lead-time-growing lognormal error; past the data
    the same hour of the last day repeats (persistence)."""
    idx = np.arange(t, t + H)
    base = np.where(idx < len(true), true[np.minimum(idx, len(true) - 1)],
                    true[np.minimum(len(true) - 24 + (idx % 24), len(true) - 1)])
    lead = np.arange(H) / 24.0
    err = rng.normal(0.0, sigma * (0.4 + lead), H)
    return np.maximum(base * np.exp(err - 0.5 * (sigma * (0.4 + lead)) ** 2), 0.0)


def price_fc(arr, t, H):
    """Day-ahead prices are known until the end of the next day after 13:00, otherwise until the end
    of today; beyond that the same hour of the last known day repeats."""
    hod = t % 24
    known_to = (t - hod) + (48 if hod >= 13 else 24)
    idx = np.arange(t, t + H)
    k = np.minimum(idx, min(known_to, len(arr)) - 1)
    rep = np.where(idx < min(known_to, len(arr)), k, min(known_to, len(arr)) - 24 + (idx % 24))
    return arr[np.clip(rep, 0, len(arr) - 1)]


# ------------------------------------------------------------------------------------------ physics
def apply(p_w, soc, cap, max_w):
    """Clip a setpoint (W, + charge) to what the battery can do this hour; returns (p, new soc)."""
    floor = cap * SAFETY_PCT / 100.0
    p = float(np.clip(p_w, -max_w, max_w))
    if p > 0:
        p = min(p, (cap - soc) / ETA * 1000.0)
        soc += p * ETA / 1000.0
    elif p < 0:
        p = max(p, -(soc - floor) * ETA * 1000.0) if soc > floor else 0.0
        soc += p / ETA / 1000.0
    return p, min(cap, max(0.0, soc))


# ----------------------------------------------------------------------------------- controllers
def lp_plan(buy, sell, load, pv, soc0, cap, max_w, end_value):
    """Linear programme: charge c, discharge x, import i, export e (kWh per hour) >= 0;
    min sum(buy*i - sell*e + wear*x) - end_value*soc_end; soc within [floor, cap]."""
    H = len(buy)
    net = (np.asarray(load) - np.asarray(pv)) / 1000.0
    pmax = max_w / 1000.0
    floor = cap * SAFETY_PCT / 100.0
    # variables: c(H) x(H) i(H) e(H)
    cst = np.concatenate([np.zeros(H), np.full(H, WEAR), buy, -sell])
    # end value: soc_end = soc0 + eta*sum c - sum x/eta
    cst[:H] -= end_value * ETA
    cst[H:2 * H] += end_value / ETA
    # balance: i - e - c + x = net
    A_eq = np.hstack([-np.eye(H), np.eye(H), np.eye(H), -np.eye(H)])
    L = np.tril(np.ones((H, H)))
    # soc_t = soc0 + eta*L c - L x / eta  in [floor, cap]
    A_ub = np.vstack([np.hstack([ETA * L, -L / ETA, np.zeros((H, 2 * H))]),
                      np.hstack([-ETA * L, L / ETA, np.zeros((H, 2 * H))])])
    b_ub = np.concatenate([np.full(H, cap - soc0), np.full(H, soc0 - floor)])
    bounds = [(0, pmax)] * (2 * H) + [(0, None)] * (2 * H)
    r = linprog(cst, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=net, bounds=bounds, method="highs")
    if not r.success:
        return np.zeros(H)
    c, x = r.x[:H], r.x[H:2 * H]
    return (c - x) * 1000.0                    # W at the battery terminals, + charge (drawn/delivered)


def lp_to_setpoint(p_kw_net):
    return p_kw_net


def run(name, house, prices, week, data, seed):
    spot = prices[week]
    buy, sell = tariff(spot)
    load, pv = data["load"], data["pv"]
    cap, max_w = house["cap"], house["max_w"]
    end_value = float(np.median(buy)) * ETA - WEAR
    soc = 0.5 * cap
    soc_start = soc
    rng = np.random.default_rng(data["rng_seed"])
    s = bt.settings({"battery_capacity_kwh": cap, "battery_max_w": max_w, "battery_eta": ETA,
                     "battery_wear_eur_kwh": WEAR, "battery_safety_pct": SAFETY_PCT,
                     "battery_trading": 0.5 if name == "moprecont_bill" else 1.0, "battery_taper_pct": 0.0})
    best = lp_plan(buy, sell, load, pv, soc, cap, max_w, end_value) if name == "best" else None
    cost = thr = 0.0
    min_soc = soc
    t_plan = 0.0
    for t in range(168):
        net = load[t] - pv[t]
        if name == "naive":
            p = 0.0
        elif name == "simple":
            p = -net
        elif name == "best":
            p = best[t]
        else:
            H = HORIZON
            b, sl = tariff(price_fc(spot, t, H))
            lf = fc(load, t, H, rng, 0.20)
            pf = fc(pv, t, H, rng, 0.30)
            t0 = time.perf_counter()
            if name == "advanced":
                p = lp_plan(b, sl, lf, pf, soc, cap, max_w, end_value)[0]
            else:
                p = bt.optimise(b, sl, lf, pf, s, soc_kwh=soc, reasons=False)["plan_w"][0]
            t_plan += time.perf_counter() - t0
        p, soc_new = apply(p, soc, cap, max_w)
        if p < 0:
            thr += -p / 1000.0
        soc = soc_new
        min_soc = min(min_soc, soc)
        g = (net + p) / 1000.0
        cost += g * buy[t] if g > 0 else g * sell[t]
        cost += (-p / 1000.0 / ETA * WEAR) if p < 0 else 0.0
    cost -= (soc - soc_start) * end_value              # energy left over (or used up) at its value
    if name == "naive":
        thr = 0.0
    avg_use_kw = float(np.mean(load)) / 1000.0
    return {"cost_eur": round(cost, 3), "throughput_kwh": round(thr, 2),
            "min_soc_pct": round(100.0 * min_soc / cap, 1),
            "backup_h_min": round(max(0.0, min_soc - 0.0) * ETA / max(avg_use_kw, 0.1), 1),
            "plan_ms": round(1000.0 * t_plan / 168, 1) if name in ("advanced", "moprecont", "moprecont_bill") else None}


STRATEGIES = ("naive", "simple", "advanced", "best", "moprecont", "moprecont_bill")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="/tmp/battery_bench.json")
    ap.add_argument("--gate", action="store_true", help="exit 1 when moprecont is below the gate")
    ap.add_argument("--houses", default=",".join(HOUSES))
    a = ap.parse_args(argv)
    prices = load_prices()
    out = {"version": __import__("moprecont").__version__, "horizon_h": HORIZON, "weeks": list(WEEKS),
           "houses": {}, "gate_min_capture": GATE_MIN_CAPTURE}
    fails = []
    for hi, key in enumerate(a.houses.split(",")):
        house = HOUSES[key]
        res = {k: [] for k in STRATEGIES}
        for wi, week in enumerate(WEEKS):
            data = house_week(house, week, seed=100 * hi + wi)
            for name in STRATEGIES:
                res[name].append(run(name, house, prices, week, data, seed=100 * hi + wi))
        tot = {k: sum(r["cost_eur"] for r in v) for k, v in res.items()}
        span = tot["naive"] - tot["best"]
        capture = {k: (tot["naive"] - tot[k]) / span if span > 1e-6 else None for k in STRATEGIES}
        out["houses"][key] = {"label": house["label"], "cost_eur": {k: round(v, 2) for k, v in tot.items()},
                              "capture": {k: (round(v, 3) if v is not None else None) for k, v in capture.items()},
                              "weeks": res,
                              "throughput_kwh": {k: round(sum(r["throughput_kwh"] for r in v), 1) for k, v in res.items()},
                              "min_soc_pct": {k: min(r["min_soc_pct"] for r in v) for k, v in res.items()},
                              "plan_ms": res["moprecont"][0]["plan_ms"]}
        c = capture["moprecont"]
        line = "  ".join(f"{k} {tot[k]:7.2f}" for k in STRATEGIES)
        print(f"{key:10s} {line}   moprecont {100 * c:5.1f} % of max" if c is not None else f"{key} {line}")
        if c is not None and (c < GATE_MIN_CAPTURE or tot["moprecont"] > tot["simple"] + 0.01):
            fails.append(f"{key}: {100 * c:.1f} % of the maximum saving (gate {100 * GATE_MIN_CAPTURE:.0f} %), "
                         f"cost {tot['moprecont']:.2f} vs simple {tot['simple']:.2f}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"results written to {a.out}")
    if a.gate:
        for x in fails:
            print("GATE FAIL", x)
        if fails:
            sys.exit(1)
        print("GATE OK")


if __name__ == "__main__":
    main()
