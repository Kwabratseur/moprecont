"""Home battery: a 7-day optimised schedule, a safety floor, reserves per goal, and the value of the
energy it holds.

Settings (``settings()`` merges the config with the live control entities)::

    battery_capacity_kwh: 10        # usable capacity
    battery_max_w: 5000             # AC charge power; battery_max_discharge_w defaults to the same
    battery_eta: 0.95               # one-way AC/DC efficiency (charge and discharge each)
    battery_wear_eur_kwh: 0.02      # wear per kWh through the battery (discharge side)
    battery_mode: bill              # own_use | bill | arbitrage
    battery_safety_pct: 20          # never planned below this (power cuts); raised on a cold snap/storm
    battery_reserve_ev_kwh: 0       # kept for the EV until its charging hours
    battery_reserve_flex_kwh: 0     # kept for flexible loads (hot water, buffer) until they run
    battery_backup_hours: 0         # >0: safety floor = the house's p90 use (heat, hot water,
                                    # essentials) over this many hours, instead of a fixed %
    battery_grid_cap_w: 0           # optional peak shaving: import above this costs a penalty (0 = off)
    battery_taper_pct: 10           # charge power tapers over the top (and discharge over the bottom) 10 %
    battery_ev_from_battery: true   # false: the EV is charged from the grid/solar only, never the battery
    (live) battery_derate           # 0..1 power factor from the battery temperature (cold = slower)

Modes:
  own_use    the battery only takes solar surplus and only covers the house's own use
  bill       also charges from the grid when that is cheaper later (no export from the battery)
  arbitrage  also sells back to the grid when the spread beats losses and wear

The schedule is a dynamic programme over the state of charge (0.1 kWh grid, hourly, 7 days) on the
buy and sell price per hour, the p50 house load (heat pump, hot water, EV included) and the p50
solar forecast. Every hour gets a short reason, so the dashboard can say what was decided and why.
"""
import numpy as np

MODES = ("own_use", "bill", "arbitrage")
DEFAULTS = {"battery_max_w": 5000.0, "battery_eta": 0.95, "battery_wear_eur_kwh": 0.02,
            "battery_mode": "bill", "battery_safety_pct": 10.0,
            "battery_reserve_ev_kwh": 0.0, "battery_reserve_flex_kwh": 0.0, "battery_grid_cap_w": 0.0,
            "battery_backup_hours": 0.0, "battery_taper_pct": 10.0, "battery_ev_from_battery": True,
            "battery_derate": 1.0, "battery_trading": None, "battery_margin": 0.5, "main_fuse_a": 0.0,
            "main_phases": 3, "main_volt": 230.0}
STEP_KWH = 0.1
ETA_LEARN_MAX = 0.97   # max realistic one-way efficiency for a home LFP system (round-trip ~0.94);
                       # higher learned values are SOC-rounding/sensor artifacts, not real gains


def _f(v, d=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def settings(cfg, live=None):
    """Battery settings from the config, overridden by live values (the control entities);
    None without a capacity."""
    cfg = dict(cfg or {})
    cap = _f(cfg.get("battery_capacity_kwh"), 0.0) or 0.0
    if cap <= 0:
        return None
    s = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    # the old outlook key battery_reserve (fraction) is the safety floor when no pct is set
    if cfg.get("battery_safety_pct") is None and cfg.get("battery_reserve") is not None:
        s["battery_safety_pct"] = 100.0 * float(cfg["battery_reserve"])
    for k, v in (live or {}).items():
        if v is not None:
            s[k] = v
    s["cap"] = cap
    s["max_c"] = _f(s["battery_max_w"], 5000.0)
    s["max_d"] = _f(cfg.get("battery_max_discharge_w"), s["max_c"])
    s["eta"] = min(1.0, max(0.5, _f(s["battery_eta"], 0.95)))
    s["wear"] = max(0.0, _f(s["battery_wear_eur_kwh"], 0.02))
    s["mode"] = s["battery_mode"] if s["battery_mode"] in MODES else "bill"
    # trading 0..1 (a slider): 0 = own use, 0.5 = lower bill, 1 = arbitrage, anything in between;
    # without it the mode sets it
    tr = _f(s.get("battery_trading"), None)
    s["trading"] = min(1.0, max(0.0, tr)) if tr is not None else {"own_use": 0.0, "bill": 0.5, "arbitrage": 1.0}[s["mode"]]
    s["mode"] = "own_use" if s["trading"] < 0.17 else "bill" if s["trading"] < 0.84 else "arbitrage"
    s["safety_kwh"] = cap * min(100.0, max(0.0, _f(s["battery_safety_pct"], 10.0))) / 100.0
    s["ev_kwh"] = max(0.0, _f(s["battery_reserve_ev_kwh"], 0.0))
    s["flex_kwh"] = max(0.0, _f(s["battery_reserve_flex_kwh"], 0.0))
    s["grid_cap_w"] = max(0.0, _f(s["battery_grid_cap_w"], 0.0) or 0.0)
    s["backup_h"] = max(0.0, _f(s["battery_backup_hours"], 0.0) or 0.0)
    s["taper"] = min(0.5, max(0.0, (_f(s["battery_taper_pct"], 10.0) or 0.0) / 100.0))
    s["ev_from_battery"] = str(s["battery_ev_from_battery"]).lower() not in ("false", "0", "off", "no")
    s["derate"] = min(1.0, max(0.1, _f(s["battery_derate"], 1.0) or 1.0))
    # forecast margin 0..1: extra floor for the uncertainty of the next 3 h (load p90 - p50, solar p50 - p10)
    s["margin"] = min(1.0, max(0.0, _f(s["battery_margin"], 0.5) or 0.0))
    s["fuse_w"] = fuse_w(s)
    return s


def fuse_w(cfg):
    """Max grid import of the house connection (W): main_fuse_a x phases x volts; 0 = not set."""
    a = _f((cfg or {}).get("main_fuse_a"), 0.0) or 0.0
    if a <= 0:
        return 0.0
    return a * (_f((cfg or {}).get("main_phases"), 3) or 3) * (_f((cfg or {}).get("main_volt"), 230.0) or 230.0)


def derate_for_temp(t_c):
    """Power factor for the battery temperature (LFP): full from 15 °C, half at 0 °C, 20 % below -10."""
    t = _f(t_c)
    if t is None:
        return 1.0
    if t >= 15:
        return 1.0
    if t <= -10:
        return 0.2
    return 0.2 + 0.8 * (t + 10) / 25.0


def step_limits(s, levels, dt_h=1.0):
    """Max charge / discharge steps (0.1 kWh) per time step (dt_h hours) from each state of charge.
    The rated limits are AC inverter power, so stored-energy steps include the one-way efficiency;
    temperature derate and tapering apply over the top (charge) and bottom (discharge)."""
    cap, tp = s["cap"], s.get("taper", 0.1)
    fc = np.ones_like(levels) if tp <= 0 else np.clip((cap - levels) / (tp * cap), 0.15, 1.0)
    fd = np.ones_like(levels) if tp <= 0 else np.clip(levels / (tp * cap), 0.15, 1.0)
    der = s.get("derate", 1.0)
    eta = s["eta"]
    c = np.floor(s["max_c"] * eta / 1000.0 * dt_h / STEP_KWH * der * fc + 1e-9).astype(int)
    d = np.floor(s["max_d"] / eta / 1000.0 * dt_h / STEP_KWH * der * fd + 1e-9).astype(int)
    return np.maximum(c, 0), np.maximum(d, 0)


def backup_floor(s, load_p90_w, dt_h=1.0):
    """Safety floor for backup_h hours of the house's p90 use ahead (kWh after discharge losses),
    capped at the capacity; None when backup hours are not set."""
    hrs = int(round((s.get("backup_h") or 0) / dt_h))
    if hrs <= 0 or load_p90_w is None:
        return None
    L = np.maximum(np.asarray(load_p90_w, float), 0.0) / 1000.0 * dt_h
    win = np.array([L[h:h + hrs].sum() for h in range(len(L))]) / s["eta"]
    return np.minimum(win, s["cap"])


def floors(s, H, ev_h=None, flex_h=None, snap_strength=0.0, backup=None):
    """Lowest planned charge per hour (kWh): the safety floor (up to +50 % of the gap to full on a
    cold snap or storm: ``snap_strength`` 0-1, one value or one per hour), plus the EV reserve until its
    next charging hour and the flex reserve until the next hour a flexible load runs (the reserve is
    released in those hours)."""
    cap = s["cap"]
    snap = np.clip(np.resize(np.asarray(snap_strength, float), H), 0.0, 1.0)
    fl = s["safety_kwh"] + snap * 0.5 * max(0.0, cap - s["safety_kwh"])
    if backup is not None and len(backup):
        fl = np.maximum(fl, np.resize(np.asarray(backup, float), H))
    for res, use in ((s["ev_kwh"], ev_h), (s["flex_kwh"], flex_h)):
        if res <= 0:
            continue
        use = np.zeros(H, bool) if use is None else (np.asarray(use, float)[:H] > 50.0)
        use = np.pad(use, (0, max(0, H - len(use))))
        fl = fl + np.where(use, 0.0, res)
    return np.minimum(fl, cap)


def economic_cost(grid_cost, soc0, socs, buy, eta, wear):
    """Grid cost plus wear and the opportunity cost/value of start and end inventory."""
    socs = np.asarray(socs, float)
    if not len(socs):
        return float(grid_cost)
    d = np.diff(np.concatenate(([float(soc0)], socs)))
    v_end = max(float(np.median(buy)) * float(eta) - float(wear), 0.0)
    return float(grid_cost + np.maximum(-d, 0.0).sum() * float(wear) + (float(soc0) - socs[-1]) * v_end)


def optimise(buy, sell, load, pv, s, soc_kwh=None, ev_h=None, flex_h=None, snap_strength=0.0, load_p90=None,
             reasons=True, end_soc_kwh=None, dt_h=1.0, margin_w=None):
    """Hourly schedule for len(buy) hours. Returns plan_w (AC W, + charge), soc_kwh (end of each hour),
    grid_w, reasons, floor_kwh and economic costs including wear and start/end inventory."""
    buy = np.asarray(buy, float)
    H = len(buy)
    sell = np.full(H, 0.0) if sell is None else np.resize(np.asarray(sell, float), H)
    load = np.maximum(np.resize(np.asarray(load, float), H), 0.0)
    pv = np.maximum(np.resize(np.asarray(pv, float), H), 0.0) if pv is not None else np.zeros(H)
    cap, eta, wear, mode = s["cap"], s["eta"], s["wear"], s["mode"]
    n = int(round(cap / STEP_KWH)) + 1
    levels = np.arange(n) * STEP_KWH
    soc0 = 0.5 * cap if soc_kwh is None else min(cap, max(0.0, float(soc_kwh)))
    fl = floors(s, H, ev_h, flex_h, snap_strength,
                backup_floor(s, load if load_p90 is None else np.resize(np.asarray(load_p90, float), H), dt_h))
    # forecast margin: the uncertainty of the next 3 h (W per step) on top of the floor, so a forecast
    # miss does not take the battery under its safety target
    if margin_w is not None and s.get("margin", 0.0) > 0:
        m = np.maximum(np.resize(np.asarray(margin_w, float), H), 0.0) / 1000.0 * dt_h / eta
        w = max(1, int(round(3.0 / dt_h)))
        roll = np.array([m[h:h + w].sum() for h in range(H)])
        fl = np.minimum(fl + s["margin"] * roll, cap)
    # below the floor now: the floor rises as fast as the battery can charge (stays feasible)
    fl = np.minimum(fl, soc0 + np.arange(1, H + 1) * s["max_c"] / 1000.0 * dt_h * eta)
    net = load - pv                                      # W the house needs (+) or has spare (-)
    # terminal value: what a kWh left over is worth later (median buy price after losses)
    v_end = float(np.median(buy)) * eta - wear
    INF = 1e18
    t = s.get("trading", 0.5)
    HURDLE = 1.0                                         # EUR/kWh at the closed end
    hurdle_c = HURDLE * max(0.0, 1.0 - 2.0 * t)
    hurdle_x = HURDLE * max(0.0, 1.0 - max(0.0, 2.0 * t - 1.0))
    V = np.where(levels >= fl[-1] - 1e-9, levels * max(v_end, 0.0) * -1.0, INF)   # cost-to-go
    if end_soc_kwh is not None:
        # a short re-plan ends where the 7-day plan wants to be (soft: missing it costs the peak price)
        V = V + np.maximum(float(end_soc_kwh) - levels, 0.0) * float(np.max(buy))
    lim_c, lim_d = step_limits(s, levels, dt_h)
    # the floor can only rise as fast as the battery really charges (cold derate, taper near full):
    # a floor out of reach makes every plan infeasible (Cende 2026-12-13: 24 h backup on a 32 kWh
    # battery at 9 %, derate 0.67 -> no plan, and a nonsense first step)
    i_r = min(n - 1, int(round(soc0 / STEP_KWH)))
    reach = np.zeros(H)
    for h in range(H):
        i_r = min(n - 1, i_r + int(lim_c[i_r]))
        reach[h] = levels[i_r]
    if np.any(fl > reach + 1e-9):
        fl = np.minimum(fl, reach)
        V = np.where(levels >= fl[-1] - 1e-9, levels * max(v_end, 0.0) * -1.0, INF)
        if end_soc_kwh is not None:
            V = V + np.maximum(float(end_soc_kwh) - levels, 0.0) * float(np.max(buy))
    Vs = np.zeros((H + 1, n))
    Vs[H] = V
    best = np.zeros((H, n), dtype=np.int32)
    evw = np.zeros(H) if ev_h is None else np.resize(np.maximum(np.asarray(ev_h, float), 0.0), H)
    js = np.arange(n)[None, :]
    for h in range(H - 1, -1, -1):
        Vn = np.full(n, INF)
        bn = np.zeros(n, dtype=np.int32)
        surplus_kwh = max(0.0, -net[h]) / 1000.0 * dt_h
        need_kwh = max(0.0, net[h]) / 1000.0 * dt_h
        if not s.get("ev_from_battery", True):
            need_kwh = max(0.0, net[h] - evw[h]) / 1000.0 * dt_h      # the battery does not feed the car
        for i0 in range(0, n, 128):
            i1 = min(n, i0 + 128)
            i = np.arange(i0, i1)[:, None]
            d = (js - i) * STEP_KWH
            ch = np.maximum(d, 0.0) / eta
            dis = np.maximum(-d, 0.0) * eta
            reachable = ((js >= i - lim_d[i0:i1, None])
                         & (js <= i + lim_c[i0:i1, None]))
            ok = levels[js] >= fl[h] - 1e-9
            g = net[h] / 1000.0 * dt_h + ch - dis
            cost = np.where(g > 0, g * buy[h], g * sell[h]) + dis / eta * wear
            # trading slider: charging from the grid and exporting from the battery get a hurdle
            # that falls to zero as trading rises (0..0.5 opens grid charging, 0.5..1 exporting)
            cost = cost + np.maximum(ch - surplus_kwh, 0.0) * hurdle_c + np.maximum(dis - need_kwh, 0.0) * hurdle_x
            if s.get("grid_cap_w"):
                # peak shaving: every kWh imported above the cap costs 1 EUR (soft: stays feasible)
                cost = cost + np.maximum(g - s["grid_cap_w"] / 1000.0 * dt_h, 0.0) * 1.0
            if s.get("fuse_w"):
                # the main fuse: charging may never push the import over it (10 EUR/kWh: practically
                # forbidden, but a house that alone is over the fuse still gets a plan)
                over = np.maximum(g - s["fuse_w"] / 1000.0 * dt_h, 0.0) - max(net[h] / 1000.0 * dt_h - s["fuse_w"] / 1000.0 * dt_h, 0.0)
                cost = cost + np.maximum(over, 0.0) * 10.0
            tot = np.where(ok, cost + V[None, :], INF)
            tot = np.where(reachable, tot, np.inf)
            rows = np.arange(i1 - i0)
            choice = np.argmin(tot, axis=1)
            first = np.argmax(reachable, axis=1)
            choice = np.where(reachable[rows, choice], choice, first)
            Vn[i0:i1] = tot[rows, choice]
            bn[i0:i1] = choice
        V = Vn
        Vs[h] = Vn
        best[h] = bn
    i = min(n - 1, int(round(soc0 / STEP_KWH)))
    plan = np.zeros(H)
    socs = np.zeros(H)
    grid = np.zeros(H)
    shadow = np.zeros(H)
    heat_price = np.zeros(H)
    reasons_out = []
    for h in range(H):
        j = int(best[h, i])
        d = (j - i) * STEP_KWH
        p = (d / eta * 1000.0 if d > 0 else d * eta * 1000.0) / dt_h
        plan[h], socs[h] = p, levels[j]
        grid[h] = net[h] + p
        # shadow price: what one more kWh in the battery after this hour is worth (the slope of the
        # cost-to-go at the planned charge), and from it the marginal price of an extra kWh used
        # now (#1, joint planning): served by the grid (buy, or the export given up) or by
        # discharging a bit more (shadow / eta + wear), whichever is cheaper while there is room
        jm, jp = max(j - 1, 0), min(j + 1, n - 1)
        vl, vr = Vs[h + 1][jm], Vs[h + 1][jp]
        if vl < INF and vr < INF and jp > jm:
            lam = (vl - vr) / ((jp - jm) * STEP_KWH)
        elif vl < INF and j > jm:
            lam = (vl - Vs[h + 1][j]) / STEP_KWH
        else:
            lam = float(buy[h])
        lam = float(np.clip(lam, min(0.0, float(np.min(sell))), float(np.max(buy)) * 1.5))
        shadow[h] = lam
        grid_marg = buy[h] if grid[h] > 0 else sell[h]
        room = levels[j] > fl[h] + STEP_KWH and p > -s["max_d"] * s.get("derate", 1.0) + 50
        if grid[h] <= 50 and p > 50 and net[h] < 0:
            # solar surplus that the battery is storing: a kWh used for heat is a kWh the battery does
            # not get, worth the shadow price after charging losses - heat and battery compete for it
            heat_price[h] = max(sell[h], lam * eta)
        else:
            heat_price[h] = min(grid_marg, lam / eta + wear) if room else grid_marg
        if not reasons:
            reasons_out.append("")
            i = j
            continue
        reasons_out.append("charge: back up to the safety/reserve floor" if p > 50 and levels[i] < fl[h] - 1e-6
                       and not (net[h] < -50 and p <= -net[h] + 50)
                       else _reason(h, p, net[h], buy, sell, levels[j], fl[h], mode, s.get("grid_cap_w", 0.0),
                                    int(round(24 / dt_h))))
        i = j
    reasons = reasons_out
    base_cost = float(np.sum(np.where(net > 0, net * buy, net * sell)) / 1000.0 * dt_h)
    grid_cost = float(np.sum(np.where(grid > 0, grid * buy, grid * sell)) / 1000.0 * dt_h)
    with_cost = economic_cost(grid_cost, soc0, socs, buy, eta, wear)
    return {"plan_w": [round(float(x)) for x in plan], "soc_kwh": [round(float(x), 2) for x in socs],
            "grid_w": [round(float(x)) for x in grid], "floor_kwh": [round(float(x), 2) for x in fl],
            "reasons": reasons, "cost_without_eur": round(base_cost, 2), "cost_with_eur": round(with_cost, 2),
            "week_saving_eur": round(base_cost - with_cost, 2), "end_soc_kwh": round(float(socs[-1]), 1),
            "cap_kwh": s["cap"], "max_w": s["max_c"], "mode": mode, "safety_kwh": round(s["safety_kwh"], 2),
            "reserve_ev_kwh": s["ev_kwh"], "reserve_flex_kwh": s["flex_kwh"], "backup_hours": s["backup_h"], "grid_cap_w": s["grid_cap_w"],
            "trading": round(s.get("trading", 0.5), 2),
            "shadow_eur_kwh": [round(float(x), 3) for x in shadow],
            "heat_price_h": [round(float(x), 3) for x in heat_price],
            "derate": round(s.get("derate", 1.0), 2)}


def _reason(h, p, net, buy, sell, soc, floor, mode, cap_w=0.0, day_steps=24):
    """Short reason for step h (English; the dashboard translates)."""
    nxt = buy[h:h + day_steps]
    peak = float(nxt.max()) if len(nxt) else buy[h]
    if p > 50:
        if net < -50 and p <= -net + 50:
            return "charge: solar surplus"
        return f"charge: {buy[h]:.2f} €/kWh now, up to {peak:.2f} later"
    if p < -50 and cap_w and net > cap_w:
        return "discharge: keeps the grid import under the cap"
    if p < -50:
        if net + p < -50:
            return f"sell: {sell[h]:.2f} €/kWh"
        return f"discharge: covers the house at {buy[h]:.2f} €/kWh"
    if soc <= floor + 0.05:
        return "hold: at the safety/reserve floor"
    return "hold: no price gain after losses" if mode != "own_use" else "hold: no surplus to store"


def ledger_step(led, d_kwh, source, price_buy, price_sell):
    """Value of the stored energy: running energy and cost basis. ``d_kwh`` is the change of the
    stored energy since the last step (+ charge); ``source`` 'solar' (valued at the sell price given
    up) or 'grid' (the buy price paid). Discharge removes energy at the average cost."""
    led = dict(led or {"kwh": 0.0, "eur": 0.0, "solar_kwh": 0.0, "grid_kwh": 0.0})
    if d_kwh > 0:
        price = price_sell if source == "solar" else price_buy
        led["kwh"] += d_kwh
        led["eur"] += d_kwh * float(price or 0.0)
        led[f"{source}_kwh"] = led.get(f"{source}_kwh", 0.0) + d_kwh
    elif d_kwh < 0 and led["kwh"] > 0:
        f = max(0.0, (led["kwh"] + d_kwh) / led["kwh"])
        for k in ("kwh", "eur", "solar_kwh", "grid_kwh"):
            led[k] = led.get(k, 0.0) * f
    return led


def value_summary(led, soc_kwh, buy_next, sell_now, eta=0.95, wear=0.02):
    """What the stored energy cost, is worth sold now, and saves at the next expensive moment."""
    if soc_kwh is None:
        return None
    led = led or {}
    kwh = float(soc_kwh)
    avg = (led.get("eur", 0.0) / led["kwh"]) if led.get("kwh") else None
    peak = float(np.max(buy_next)) if buy_next is not None and len(buy_next) else None
    tot = led.get("solar_kwh", 0.0) + led.get("grid_kwh", 0.0)
    return {"kwh": round(kwh, 2),
            "avg_cost_eur_kwh": None if avg is None else round(avg, 3),
            "value_sell_eur": None if sell_now is None else round(kwh * eta * float(sell_now), 2),
            "value_peak_eur": None if peak is None else round(kwh * (eta * peak - wear), 2),
            "solar_share": None if not tot else round(led.get("solar_kwh", 0.0) / tot, 2)}


def flex_windows(price_eff_h, hours=(2, 3), horizon=24):
    """Best start for a flexible appliance (dryer, washer, oven) in the next horizon hours on the
    effective price (solar surplus at its export value): {hours: {start_h, avg_price}}."""
    p = np.asarray(price_eff_h, float)[:horizon]
    out = {}
    for d in hours:
        if len(p) < d:
            continue
        avg = np.convolve(p, np.ones(d) / d, mode="valid")
        k = int(np.argmin(avg))
        out[int(d)] = {"start_h": k, "avg_price": round(float(avg[k]), 3)}
    return out


def tradeoff(buy, sell, load, pv, s, soc_kwh=None, trading=(0.0, 0.25, 0.5, 0.75, 1.0),
             safety_pct=(10, 30, 60, 80), **kw):
    """The trade-off behind the sliders: the week's saving and the energy always kept for a power cut,
    for a grid of trading x safety settings (each one a full 7-day plan). Returns points
    [{trading, safety_pct, saving_eur, kept_kwh, backup_h, cycles}] and the current setting.
    safety_pct goes to 80 so the cost of a high reserve is visible (Cende 2026-12-18: at 80% only
    ~20% of capacity is tradable, which made the week negative)."""
    pts = []
    load_kw = float(np.mean(np.maximum(np.asarray(load, float) - np.asarray(pv, float), 0.0))) / 1000.0 or 0.3
    for t in trading:
        for sp in safety_pct:
            s2 = dict(s, trading=float(t), safety_kwh=s["cap"] * float(sp) / 100.0, backup_h=0.0)
            r = optimise(buy, sell, load, pv, s2, soc_kwh, **kw)
            thr = float(np.sum(np.abs(np.diff([soc_kwh or 0.0] + r["soc_kwh"])))) / 2.0
            pts.append({"trading": float(t), "safety_pct": float(sp), "saving_eur": r["week_saving_eur"],
                        "kept_kwh": round(min(r["soc_kwh"]), 1), "backup_h": round(min(r["soc_kwh"]) * s["eta"] / load_kw, 1),
                        "cycles": round(thr / s["cap"], 1)})
    return {"points": pts, "current": {"trading": round(s.get("trading", 0.5), 2),
                                       "safety_pct": round(100.0 * s["safety_kwh"] / s["cap"], 1)}}


# ------------------------------------------------------------------ learning the battery itself
def learn(store, now, soc_pct, actual_w, cap_kwh):
    """Learn the real one-way efficiency and usable capacity from the measured battery power (W, +
    charge) and the charge level (%). Energy in and out is integrated per run in one direction;
    when a run has moved the charge level by >= 5 %, kWh per % is folded into an average for
    charging (energy drawn per %) and discharging (energy delivered per %).
    Estimates: usable capacity = 100 x sqrt(in x out), efficiency = sqrt(out / in) per way."""
    now = float(now)
    last = store.get("last")
    if actual_w is None or soc_pct is None:
        store["last"] = None
        return store
    d = "charge" if actual_w > 100 else "discharge" if actual_w < -100 else None
    run = store.get("run")
    if last is not None and 0 < now - last["t"] <= 1800:
        dt_h = (now - last["t"]) / 3600.0
        if run is not None and run["dir"] == d:
            run["kwh"] += abs(0.5 * (actual_w + last["w"])) * dt_h / 1000.0
        else:
            run = None
    if run is not None and (d != run["dir"] or d is None):
        run = None
    if run is None and d is not None:
        run = {"dir": d, "soc0": float(soc_pct), "kwh": 0.0}
    if run is not None:
        moved = abs(float(soc_pct) - run["soc0"])
        if moved >= 5.0 and run["kwh"] > 0.1:
            kpp = run["kwh"] / moved
            if 0.02 * cap_kwh <= 100 * kpp <= 2.0 * cap_kwh:
                key = "kwh_per_pct_in" if run["dir"] == "charge" else "kwh_per_pct_out"
                old = store.get(key)
                store[key] = kpp if old is None else 0.8 * float(old) + 0.2 * kpp
                store["n_" + run["dir"]] = int(store.get("n_" + run["dir"]) or 0) + 1
            run = {"dir": d, "soc0": float(soc_pct), "kwh": 0.0}
    store["run"] = run
    store["last"] = {"t": now, "w": float(actual_w)}
    return store


def learned(store):
    """{eta, cap_kwh, n} when both directions were seen at least 5 times, else None.

    The one-way eta is capped at ETA_LEARN_MAX: SOC% rounding and sensor offsets make the measured
    ratio optimistically biased (Cende 2026-12-18: learned 0.994 on a real ~0.93 system, which made
    the planner take unprofitable arbitrage trades). A real LFP system never exceeds ~0.97 one-way,
    so a higher measurement is capped rather than trusted."""
    ci, co = store.get("kwh_per_pct_in"), store.get("kwh_per_pct_out")
    n = min(int(store.get("n_charge") or 0), int(store.get("n_discharge") or 0))
    if not ci or not co or n < 5:
        return None
    eta = min(float(np.sqrt(co / ci)), ETA_LEARN_MAX)
    if not 0.7 <= eta <= ETA_LEARN_MAX:
        return None
    return {"eta": round(eta, 3), "cap_kwh": round(100.0 * float(np.sqrt(ci * co)), 1), "n": n}


# ------------------------------------------------------------------ negative prices: cap the export
def export_cap(sell_now, grid_w, threshold=0.0):
    """Cap the export while selling costs money (sell price below ``threshold``, default 0).
    Returns (cap_on, reason)."""
    if sell_now is None:
        return False, "no sell price"
    if float(sell_now) < float(threshold):
        return True, f"sell price {float(sell_now):.3f} €/kWh: exporting costs money"
    return False, "sell price positive"
