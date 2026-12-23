"""Pure port of the AppDaemon price-aware DHW/boiler logic (mpc_price.py BoilerMixin):
comfort floor after a big tap-water draw, price-rank bands over a window, very-cheap
override, min_move_minutes write throttle. No Home Assistant imports.
"""
import numpy as np

DHW_DEFAULTS = {
    "entity": None,            # number.* boiler setpoint
    "toggle": None,            # input_boolean; MPC writes only when on (and marker on)
    "min": 45.0,
    "max": 60.0,
    "tank": None,              # tank temperature sensor
    "comfort_floor_c": 50.0,
    "comfort_after_h": 2.0,
    "comfort_drop_k": 10.0,
    "comfort_watch_h": 1.0,
    "bands": [[0.15, 60.0], [0.35, 55.0], [0.65, 50.0], [0.85, 47.0], [1.01, 45.0]],
    "very_cheap": 0.05,
    "window_h": 24,
    "min_move_minutes": 60,
}


def merge_dhw(user):
    if user is None:
        return None
    cfg = dict(DHW_DEFAULTS, **(user or {}))
    if not cfg.get("entity"):
        return None
    return cfg


def comfort_until(tank_grid, tank_vals, cfg, now, prev_until=0.0):
    """Comfort floor deadline after a big tap-water draw.

    tank_grid/tank_vals: samples in the last comfort_watch_h hours. Returns (until, drop):
    the biggest peak-to-trough fall >= comfort_drop_k sets until = t_of_trough + comfort_after_h.
    Port of BoilerMixin.dhw_comfort (recorder replaced by caller-supplied samples).
    """
    until = float(prev_until or 0.0)
    drop = 0.0
    g = np.asarray(tank_grid, float)
    v = np.asarray(tank_vals, float)
    v = np.where((v >= 5.0) & (v <= 95.0), v, np.nan)   # sensor glitches out
    good = np.isfinite(v)
    if good.sum() >= 6:
        g, v = g[good], v[good]
        drops = np.maximum.accumulate(v) - v
        j = int(np.argmax(drops))
        drop = float(drops[j])
        if drop >= float(cfg["comfort_drop_k"]):
            until = max(until, float(g[j]) + 900 + float(cfg["comfort_after_h"]) * 3600)
    return until, drop


def boiler_plan(grid, price, cfg, comfort_until_ts=0.0):
    """Boiler setpoint per hour for the coming 24 h: (epoch_s, setpoint, rank) per hour.

    rank = share of the following window_h hours that is cheaper than now; the bands map
    rank -> temperature; at/below very_cheap always the max. The comfort floor lifts the
    setpoint while it applies. Port of BoilerMixin.dhw_plan.
    """
    price = np.asarray(price, float)
    n_win = int(float(cfg["window_h"]) * 4)
    out = []
    for k in range(0, min(len(grid), 96), 4):
        win = price[k:k + n_win]
        if len(win) < 48:
            break
        p = float(np.mean(price[k:k + 4]))
        rank = float(np.mean(win < p - 1e-6))
        sp = float(cfg["min"])
        for lim, val in cfg["bands"]:
            if rank < lim:
                sp = float(val)
                break
        if p <= float(cfg["very_cheap"]):
            sp = float(cfg["max"])
        out.append((int(grid[k]), float(np.clip(sp, float(cfg["min"]), float(cfg["max"]))), round(rank, 2)))
    if out and comfort_until_ts > float(out[0][0]):
        floor_c = float(cfg["comfort_floor_c"])
        out = [(t, max(s, floor_c) if t < comfort_until_ts else s, r) for t, s, r in out]
    return out


def boiler_write(plan, cfg, *, now, last_write=0.0, comfort_until_ts=0.0, cur=None, urgent=False):
    """Decide the boiler write for this cycle.

    Returns (sp|None, reason, allowed). No write when the change is < 0.5 K; at most one
    write per min_move_minutes — except the comfort floor and an ``urgent`` raise (the hot-water
    deadline starts its preload), which may write immediately.
    """
    if not plan:
        return None, "geen plan", False
    t, sp, rank = plan[0]
    if cur is not None and abs(float(cur) - sp) < 0.5:
        return None, "verschil < 0.5 K", False
    comfort = comfort_until_ts > now
    raise_now = bool(urgent) and (cur is None or sp > float(cur))
    if not comfort and not raise_now and now - float(last_write) < float(cfg["min_move_minutes"]) * 60:
        return None, "min_move_minutes", False
    price_why = (f"nu goedkoper dan {round((1 - rank) * 100)}% van de komende "
                 f"{int(float(cfg['window_h']))}u" if rank < 0.5 else
                 f"nu duurder dan {round(rank * 100)}% van de komende {int(float(cfg['window_h']))}u")
    if comfort:
        why = f"comfortvloer {float(cfg['comfort_floor_c']):.0f} C na tapwater ({price_why})"
    else:
        why = price_why
    return sp, why, True


def tank_profile(week):
    """Learned boiler behaviour from the 8-day dataset: per hour of the day the mean temperature drop
    per 15 min while not loading (tap water + standing loss), the rise per 15 min while loading, and
    the hysteresis (setpoint minus tank temperature at which the heat pump starts loading)."""
    import time as _t
    out = {"drop": [0.15] * 24, "rise": 2.5, "hyst": 5.0, "n": 0}
    if not week or "tank" not in week:
        return out
    g = np.asarray(week["grid"], float)
    T = np.asarray(week["tank"], float)
    frac = np.asarray(week.get("dhw_frac", week.get("dhw", np.zeros(len(g)))), float)
    frac = np.nan_to_num(frac)
    d = np.diff(T)
    ok = np.isfinite(d)
    idle = ok & (frac[1:] < 0.1) & (frac[:-1] < 0.1)
    load = ok & (frac[1:] > 0.5)
    hrs = np.array([_t.localtime(float(t)).tm_hour for t in g[1:]])
    drop = []
    for h in range(24):
        m = idle & (hrs == h)
        drop.append(round(float(max(0.0, -np.mean(d[m]))), 3) if m.sum() >= 4 else None)
    known = [v for v in drop if v is not None]
    base = float(np.median(known)) if known else 0.15
    out["drop"] = [v if v is not None else base for v in drop]
    if load.sum() >= 3:
        r = d[load]
        r = r[r > 0]
        if len(r):
            out["rise"] = round(float(np.median(r)), 2)
    sp = week.get("tank_sp")
    if sp is not None:
        starts = np.where((frac[1:] > 0.5) & (frac[:-1] < 0.1))[0]
        gaps = [float(sp[i] - T[i]) for i in starts if np.isfinite(sp[i]) and np.isfinite(T[i])]
        gaps = [v for v in gaps if 0.0 < v < 20.0]
        if gaps:
            out["hyst"] = round(float(np.median(gaps)), 1)
    out["n"] = int(idle.sum())
    return out


def tank_forecast(grid, tank_now, sp_series, prof):
    """Expected boiler temperature per step: it cools by the learned drop for that hour, and the heat
    pump reloads it to the setpoint (at the learned rise) once it falls ``hyst`` below the setpoint."""
    import time as _t
    if tank_now is None or not np.isfinite(tank_now):
        return None
    T = float(tank_now)
    loading = False
    out = []
    for k, t in enumerate(grid):
        sp = float(sp_series[min(k, len(sp_series) - 1)])
        if not loading and T < sp - prof["hyst"]:
            loading = True
        if loading:
            T = min(sp, T + prof["rise"])
            if T >= sp - 1e-6:
                loading = False
        else:
            T -= prof["drop"][_t.localtime(float(t)).tm_hour]
        out.append(round(T, 1))
    return out


# ------------------------------------------------------------------ deadline plan (hot water ready by)
DEADLINE_DEFAULTS = {
    "ready_by": "18:30",        # hot water ready for the evening showers at
    "until": "21:30",           # ... and enough of it until
    "ready_by_we": None,        # Saturday/Sunday (None: same as weekdays)
    "until_we": None,
    "floor_c": 42.0,            # tank sensor below this: the shower turns lukewarm
    "hp_max_c": 55.0,           # hottest the heat pump makes the tank without its electric element
    "lead_h": 10.0,             # start loading at the earliest this long before ready_by
    "cop": 3.0,                 # heat pump COP for DHW at 45 °C (relative cost only)
    "cop_per_k": 0.025,         # COP loss per K above 45 °C
}


def merge_deadline(user):
    cfg = dict(DEADLINE_DEFAULTS, **{k: v for k, v in (user or {}).items() if v is not None})
    return cfg


def _hm(s, default):
    try:
        h, m = str(s or default)[:5].split(":")
        return int(h) + int(m) / 60.0
    except (TypeError, ValueError):
        h, m = default.split(":")
        return int(h) + int(m) / 60.0


def window_hours(cfg, weekday):
    """(ready_h, until_h) in local hours for a weekday (0 = Monday)."""
    we = weekday >= 5
    r = _hm(cfg.get("ready_by_we") if we and cfg.get("ready_by_we") else cfg.get("ready_by"), "18:30")
    u = _hm(cfg.get("until_we") if we and cfg.get("until_we") else cfg.get("until"), "21:30")
    if u <= r:
        u += 24.0                     # the window runs past midnight (22:00 - 00:30)
    return r, u


def next_window(now, cfg):
    """(t_ready, t_until) epoch of the coming evening window: today's while it has not ended yet
    (t_ready may lie in the past while it runs), else tomorrow's."""
    import datetime as _dt
    for d in (-1, 0, 1, 2):            # -1: yesterday's window may still run past midnight
        day = _dt.datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0) + _dt.timedelta(days=d)
        r, u = window_hours(cfg, day.weekday())
        t_r = (day + _dt.timedelta(hours=r)).timestamp()
        t_u = (day + _dt.timedelta(hours=u)).timestamp()
        if t_u > now:
            return t_r, t_u
    return None, None


def demand_steps(grid, t_ready, t_until, total_k, profile=None):
    """Expected tank drop (K) per step inside the window: ``total_k`` spread like the learned shower
    profile (W per quarter of the day), or evenly when the profile has nothing in the window."""
    grid = np.asarray(grid, float)
    inw = (grid >= t_ready) & (grid < t_until)
    out = np.zeros(len(grid))
    if not inw.any() or total_k <= 0:
        return out
    w = np.ones(len(grid))
    if profile is not None and len(profile) == 96:
        q = ((grid // 900) % 96).astype(int)
        w = np.asarray(profile, float)[q]
    w = np.where(inw, w, 0.0)
    if w.sum() <= 0:
        w = inw.astype(float)
    return total_k * w / w.sum()


def simulate(grid, tank_now, sp_steps, prof, demand_k=None, boost=1.0, cold_c=10.0):
    """Tank temperature per step with explicit shower draws: standing loss (the quiet hours of the
    learned profile), the draws in ``demand_k``, and the heat pump reloading at the learned rise
    once the tank falls ``hyst`` below the setpoint. The standing loss scales with the tank's excess
    over 20 °C (the learned quiet-hour drop is taken as the loss at 50 °C). Also returns the K
    loaded per step. ``sp_steps`` may hold several plans (plan, step): they are simulated together
    and the results have the same shape."""
    sp_steps = np.asarray(sp_steps, float)
    plans = sp_steps.shape[:-1]
    T = np.full(plans, float(tank_now))
    loss_q = float(np.percentile(prof["drop"], 25)) if prof.get("drop") else 0.15
    rise = float(prof.get("rise") or 2.5) * float(boost)
    hyst = float(prof.get("hyst") or 5.0)
    out, loaded = np.empty(plans + (len(grid),)), np.empty(plans + (len(grid),))
    loading = np.zeros(plans, bool)
    for k in range(len(grid)):
        sp = sp_steps[..., min(k, sp_steps.shape[-1] - 1)]
        # standing loss grows with the tank's excess over the room (learned at ~50 °C)
        T = T - (loss_q * np.maximum(T - 20.0, 0.0) / 30.0 + (float(demand_k[k]) if demand_k is not None else 0.0))
        T = np.maximum(T, float(cold_c))     # an empty tank holds cold inlet water, not less
        loading = loading | (T < sp - hyst)
        add = np.where(loading, np.maximum(0.0, np.minimum(rise, sp - T)), 0.0)
        T = T + add
        loading = loading & (T < sp - 1e-6)
        out[..., k] = T
        loaded[..., k] = add
    return out, loaded


def deadline_plan(grid, price, tank_now, prof, demand, cfg, base_sp, now=None, min_c=45.0, max_c=60.0,
                  tank_l=200.0):
    """Cheapest way to have the evening's hot water: how hot to preload, when, and how much to
    reheat during the evening.

    grid/price: the plan's 15-min steps and price per step. tank_now: tank sensor (°C).
    prof: tank_profile() (rise, hyst, standing loss). demand: showers.stats() (drop per evening,
    optionally "profile": the learned shower profile per quarter). base_sp: the price-band setpoint
    per step (what the boiler does outside this plan).

    Three choices are searched: the preload temperature (min_c .. max_c), the moment the preload
    starts (in the lead_h hours before ready_by), and the setpoint during the window (what the heat
    pump reheats to between showers). The tank is simulated with the evening's expected draws (the
    high percentile); the cost is the heat loaded times price / COP, with COP 1 above hp_max_c (the
    electric element). The cheapest plan that keeps the tank above floor_c through the window wins,
    so a hot preload in cheap hours wins when evening reheating is expensive, and a modest one when
    it is not. Without any feasible plan the one with the smallest shortfall is taken and
    ``boost_needed`` is set.
    """
    import time as _t
    now = _t.time() if now is None else float(now)
    grid = np.asarray(grid, float)
    price = np.asarray(price, float)[:len(grid)]
    if tank_now is None or not np.isfinite(tank_now) or len(grid) < 8:
        return None
    t_ready, t_until = next_window(now, cfg)
    if t_ready is None or t_until > grid[-1]:
        return None
    n = int(np.searchsorted(grid, t_until)) + 1          # nothing after the window matters here
    grid, price = grid[:n], price[:n]
    total = float(demand.get("drop_evening_hi_k") or 0.0)
    dem = demand_steps(grid, t_ready, t_until, total, demand.get("profile"))
    inw = (grid >= t_ready) & (grid < t_until)
    pre = grid < t_ready
    upto = grid < t_until
    base_sp = np.asarray(base_sp, float)[:n]
    floor = float(cfg["floor_c"])
    hp_max = float(cfg["hp_max_c"])
    hyst = float(prof.get("hyst") or 5.0)
    lead = float(cfg["lead_h"]) * 3600.0
    in_window_now = t_ready <= now < t_until
    if in_window_now:
        starts = [None]
    else:
        starts = [k for k in range(0, len(grid), 2) if t_ready - lead <= grid[k] < t_ready] or [0]
    lo = int(np.ceil(min_c))
    hi = max(lo, int(np.floor(max_c)))          # a maximum below the boiler's minimum: plan at the minimum
    pre_opts = [None] if in_window_now else list(range(lo, hi + 1))
    win_opts = sorted(set(int(np.ceil(v)) for v in np.arange(max(lo, floor + hyst), hi + 1, 1.0)) | {lo})
    cop0, cpk = float(cfg["cop"]), float(cfg["cop_per_k"])
    p_avg = float(np.mean(price))
    # every combination is one plan; the tank is simulated for all of them at once
    plans = [(Tw, Tp, k) for Tw in win_opts for Tp in pre_opts for k in starts]
    sps = np.tile(base_sp, (len(plans), 1))
    if not in_window_now:
        preload = pre & (np.arange(n) >= np.array([k for _, _, k in plans])[:, None])
        sps = np.where(preload, np.maximum(sps, np.array([Tp for _, Tp, _ in plans], float)[:, None]), sps)
    sps = np.where(inw, np.maximum(sps, np.array([Tw for Tw, _, _ in plans], float)[:, None]), sps)
    sims, loads = simulate(grid, tank_now, sps, prof, dem)
    shorts = np.maximum(0.0, floor - sims[:, inw].min(axis=1)) if inw.any() else np.zeros(len(plans))
    cop = np.where(sims > hp_max, 1.0, np.maximum(1.0, cop0 - cpk * cop0 * np.maximum(sims - 45.0, 0.0)))
    # heat still in the tank after the window is not lost: credit it at the average price,
    # so a plan that simply ends the evening colder does not look cheaper
    costs = np.sum((loads * price / cop)[:, upto], axis=1) - np.maximum(sims[:, -1] - floor, 0.0) * p_avg / cop0

    def rank(i):
        # feasible: cheapest, then coolest. Not feasible: smallest shortfall, then reheat as
        # hard as allowed (the hottest window setpoint), cost last
        (Tw, Tp, _), short, cost = plans[i], float(shorts[i]), round(float(costs[i]), 4)
        return (True, round(short, 1), -Tw, -(Tp or 0), cost) if short > 0.05 else (False, 0.0, cost, Tw, Tp or 0)

    i = min(range(len(plans)), key=rank)
    Tw, Tp, s = plans[i]
    sp, sim, loaded, short, cost = sps[i], sims[i], loads[i], float(shorts[i]), float(costs[i])
    k_ready = min(int(np.searchsorted(grid, max(t_ready, now))), len(sim) - 1)
    t_at_ready = float(sim[k_ready - 1] if k_ready > 0 and not in_window_now else tank_now if in_window_now else sim[0])
    load_idx = np.where((loaded > 0) & pre)[0]
    win_idx = np.where((loaded > 0) & inw)[0]
    per = float(demand.get("drop_k") or 0.0)
    kwh_k = float(tank_l) * 4.186 / 3600.0
    return {"t_ready": t_ready, "t_until": t_until,
            "target": float(Tp) if Tp is not None else float(Tw), "preload_c": None if Tp is None else float(Tp),
            "window_c": float(Tw), "load_start": None if s is None else float(grid[s]),
            "load_from": float(grid[load_idx[0]]) if len(load_idx) else None,
            "load_to": float(grid[load_idx[-1]] + 900) if len(load_idx) else None,
            "reheat_kwh": round(float(loaded[win_idx].sum()) * kwh_k, 2),
            "sp_steps": sp, "tank_pred": sim, "tank_at_ready": round(t_at_ready, 1),
            "min_in_window": round(float(sim[inw].min()), 1) if inw.any() else None,
            "shortfall_k": round(short, 1), "boost_needed": short > 0.05,
            "showers_ready": int(max(0.0, t_at_ready - floor) // per) if per > 0 else None,
            "demand_k": round(total, 1), "cost": round(cost * kwh_k, 3),
            "in_window": in_window_now}


def boost_decision(plan, tank_now, prof, demand_left_k, now, cfg):
    """Turn the heat pump's boost ('powerful') mode on only inside the window, and only when the
    remaining expected draws would take the tank below the floor at the normal reheat rate.

    Returns (on, reason)."""
    if not plan or not plan.get("in_window") or tank_now is None:
        return False, "buiten het douchevenster"
    floor = float(cfg["floor_c"])
    left_steps = max(1, int((plan["t_until"] - now) // 900))
    grid = now + 900.0 * np.arange(left_steps)
    dem = np.full(left_steps, float(demand_left_k) / left_steps)
    sp = np.full(left_steps, plan.get("window_c") or plan["target"])
    sim, _ = simulate(grid, tank_now, sp, prof, dem)
    if sim.min() < floor:
        return True, f"tank zakt naar {sim.min():.0f} °C bij de verwachte douches (grens {floor:.0f} °C)"
    if tank_now < floor + 1.0:
        return True, f"tank {tank_now:.0f} °C, bijna te koud om te douchen"
    return False, "genoeg warm water voor de rest van de avond"
