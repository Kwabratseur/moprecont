"""Learning mode of the HACS integration (port of AppDaemon mpc_learn.LearnMixin) — pure logic.

Why: under normal operation the data are poorly exciting. Setpoints repeat every day, the supply
setpoint hardly moves and the master thermostat is always far above its own temperature, so the fit
cannot separate emitter capacity from building capacity, or the stooklijn slope from its offset.
Identification needs inputs that vary independently ("persistent excitation").

Two ways to learn:

* a **session** (``learn_on`` with 0.5-14 days, ``learn_off`` to stop): full amplitude
    supply setpoint  -4 / 0 / +4 K per 2 h block           -> stooklijn, emitter capacity, COP
    zone setpoints   -0.4 / 0 / +0.4 K, own rhythm per zone   -> capacities, couplings between rooms
    master offset    0.3 / 0.6 / 1.0 / 1.5 K per block until  -> when the master thermostat really
                     its release curve (x90) is learned          releases the heat pump
    thermostat probe a setpoint held 2 h at about the room's own temperature in quiet night hours, for
                     zones whose switching point is not known yet (< 40 cycling quarters in the fit)
  at the end a refit runs.
* **auto-learning** (switch ``mpc_heating_leermodus_auto``): the same pattern at a low amplitude
  (``number.mpc_heating_leermodus_schaal``, default 0.25), permanently while MPC actively controls,
  until a daily budget (``number.mpc_heating_leermodus_budget``, default € 0.15) is spent.

Every variation is simulated first: it is kept only when it costs at most 0.5 K·h extra under the band
and 0.25 K·h extra "too warm" over the horizon; otherwise half amplitude, then setpoints only, else the
step is skipped. The amplitude per zone and step follows the predicted room to the comfort band, so a
zone near its band does not vary while the others do. The extra electricity is counted as the price of
learning.

The engine owns the state (``track["learn"]`` for a session, ``track["learn_auto"]`` for today's
auto-learning counters) and calls :func:`apply` once per cycle on the optimised plan.
"""
import time as _time

import numpy as np

DT = 900
DAY_STEPS = 86400 // DT
BLOCK = 2 * 3600
PROBE_BLOCK = 2 * 3600          # a thermostat-probe setpoint is held this long
PROBE_TARGET = 40               # cycling quarters a zone needs in the fit before its switching point counts
AUTO_SCALE = 0.25
AUTO_BUDGET = 0.15
MASTER_LEVELS = (0.3, 0.6, 1.0, 1.5)


def level(seed, channel, block, levels):
    """Deterministic pseudo-random level per block and channel (stable across the cycles of a block)."""
    h = (int(seed) * 2654435761 + int(channel) * 40503 + int(block) * 9176) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 1274126177) & 0xFFFFFFFF
    return levels[h % len(levels)]


# ------------------------------------------------------------------ session bookkeeping
def start_session(days, now=None):
    """New learning session dict (days clipped to 0.5..14)."""
    now = _time.time() if now is None else float(now)
    days = float(np.clip(float(days if days is not None else 3), 0.5, 14))
    return {"start": now, "until": now + days * 86400, "days": days, "seed": int(now) % 100000,
            "cost_eur": 0.0, "kwh": 0.0, "steps": 0, "scaled": 0, "dropped": 0, "probe": {}}


def finish_session(track, why, now=None):
    """End the session in ``track``: keep a summary in learn_history. Returns the summary or None."""
    now = _time.time() if now is None else float(now)
    L = track.pop("learn", None)
    if not L:
        return None
    rec = {k: L.get(k) for k in ("start", "days", "cost_eur", "kwh", "steps", "scaled", "dropped")}
    rec.update({"end": int(now), "why": why})
    hist = track.setdefault("learn_history", [])
    hist.append(rec)
    del hist[:-10]
    return rec


def session_expired(track, now=None):
    """True when a session exists and its time is up (the engine then finishes it and refits)."""
    L = track.get("learn")
    now = _time.time() if now is None else float(now)
    return bool(L) and now > float(L.get("until", 0))


def auto_acc(track, now=None):
    """Today's auto-learning counters (reset per calendar day)."""
    now = _time.time() if now is None else float(now)
    day = int(now // 86400)
    acc = track.setdefault("learn_auto", {})
    if acc.get("day") != day:
        acc.update({"day": day, "cost_eur": 0.0, "kwh": 0.0, "steps": 0, "scaled": 0, "dropped": 0})
    return acc


def probe_zones(fit_last, fixed, nc, target=PROBE_TARGET):
    """Zones whose thermostat switching point is still unknown: fewer than ``target`` cycling quarters
    in the last fit (and not fixed)."""
    n = ((fit_last or {}).get("plant_info") or {}).get("th_offset_n") or []
    return {z for z in range(nc) if not fixed[z] and (z >= len(n) or (n[z] or 0) < target)}


def price_factor(price, lo=0.2, hi=1.6):
    """Amplitude factor per step from the price: cheap hours learn more, expensive hours less.

    The rank of each step's price within the horizon maps linearly from ``hi`` (cheapest) to ``lo``
    (dearest); a negative price always gets ``hi``. A flat or missing price gives 1 everywhere.
    """
    pr = np.asarray(price, float).ravel()
    if pr.size == 0 or not np.isfinite(pr).any():
        return np.ones(max(pr.size, 1))
    pr = np.where(np.isfinite(pr), pr, np.nanmedian(pr))
    if np.ptp(pr) < 1e-6:
        return np.ones(pr.size)
    rank = np.argsort(np.argsort(pr)) / max(pr.size - 1, 1)
    f = hi - (hi - lo) * rank
    return np.where(pr < 0, hi, f)


# which parameter groups each channel informs (mpc_core PARAM_SPEC names)
CHANNEL_PARAMS = {
    "supply": ("Hm", "Cm", "H_slab", "k_env"),        # heat path from the water into the mass
    "setpoint": ("Cz", "K", "Kv", "b"),              # room air capacity, couplings between rooms
    "slow": ("Cm", "Hm", "H_floor", "k_env"),        # heavy mass and the envelope (time constants of days)
}
W_MIN = 0.15                    # a learned channel keeps a little excitation (the house can change)
SLOW_LEVELS = (-0.3, 0.0, 0.3)  # K, one level per zone per day


def channel_weights(unc):
    """Amplitude weight per channel from the last fit's learned ratio per parameter group.

    ``unc`` is {param name: posterior/prior std} (mpc_core.learned_ratio): a channel whose parameters
    are still prior-dominated keeps full amplitude, a well-determined one drops towards W_MIN. Without
    fit information every channel gets 1 (the old behaviour).
    """
    if not unc:
        return {c: 1.0 for c in CHANNEL_PARAMS}
    out = {}
    for c, names in CHANNEL_PARAMS.items():
        v = [float(unc[n]) for n in names if unc.get(n) is not None]
        out[c] = round(float(np.clip(max(v) if v else 1.0, W_MIN, 1.0)), 3)
    return out


def night(grid):
    """Quiet night hours (local 1-6): probes and the master sweep run only then in auto mode."""
    h = _local_hours(grid)
    return (h >= 1) & (h < 6)


# ------------------------------------------------------------------ excitation
def _local_hours(grid):
    return np.array([_time.localtime(float(t)).tm_hour for t in grid])


def excitation(grid, sp_plan, sup_plan, ctx, fixed, *, nc, th_offset, default_offset, scale=1.0,
               T_pred=None, session=None, use_sup=True, supply_control=True, sup_limits=(28.0, 50.0),
               probe=(), held=None, step_scale=None, weights=None):
    """Deliberate variations on top of the plan for the whole horizon (AppDaemon excitation()).

    Supply -4/0/+4 K per 2 h block; zone setpoints -0.4/0/+0.4 K with a 2, 3 or 4 h rhythm per zone,
    kept inside the comfort band. Amplitudes are scaled per zone and step by the predicted room to the
    band (0.25 K kept free). In auto mode (no session) blocks count from the epoch and the pattern
    shifts per calendar day. Thermostat probes run in the night hours 1-6 (session and auto) for the
    zones in ``probe``; ``held`` stores the probe setpoints (default: the session dict).
    ``step_scale`` (N,) multiplies the amplitude per step (price-aware auto-learning).
    ``weights`` {supply, setpoint, slow}: per-channel amplitude from :func:`channel_weights`.
    The slow channel adds -0.3/0/+0.3 K per zone per day for the heavy mass (time constants of days).

    Returns:
        (setpoints (N, NC), supply (N,)).
    """
    L = session
    seed = L["seed"] if L else 100003 + int(grid[0] // 86400)
    t_start = float(L["start"]) if L else 0.0
    sp = np.array(sp_plan, float, copy=True)
    sup = np.array(sup_plan, float, copy=True)
    lo, hi = sup_limits
    lower, upper = np.asarray(ctx["lower"], float), np.asarray(ctx["upper"], float)
    warm = ctx.get("warm")
    warm = None if warm is None else np.asarray(warm, float)
    sunny = ctx.get("sunny")
    cap = ctx.get("sp_cap")
    quiet = ctx.get("night")
    if quiet is None:
        h = _local_hours(grid)
        quiet = (h >= 1) & (h < 6)
    if held is None:
        held = L.setdefault("probe", {}) if L else {}
    fac = np.ones(len(grid)) if step_scale is None else np.asarray(step_scale, float)
    wts = dict({c: 1.0 for c in CHANNEL_PARAMS}, **(weights or {}))
    offs = list(th_offset or [default_offset] * nc)
    offs += [default_offset] * (nc - len(offs))
    free = np.asarray(fixed, bool)[:nc]
    margin, span = 0.25, 0.4
    for k, t in enumerate(grid):
        b = int((t - t_start) // BLOCK)
        up_ok = not (sunny is not None and bool(sunny[k]))
        if T_pred is not None:
            tp = np.asarray(T_pred[k], float)[:nc]
            up_line = warm[k][:nc] if warm is not None else upper[k][:nc]
            down_amp = np.clip((tp - lower[k][:nc] - margin) / span, 0.0, 1.0)
            up_amp = np.clip((up_line - tp - margin) / span, 0.0, 1.0)
            m_down = float(np.mean(down_amp[~free])) if (~free).any() else 0.0
            m_up = float(np.mean(up_amp[~free])) if (~free).any() else 0.0
        else:
            down_amp = up_amp = np.ones(nc)
            m_down = m_up = 1.0
        if supply_control and use_sup:
            ds = scale * fac[k] * wts["supply"] * level(seed, 99, b, (-4.0, 0.0, 4.0))
            if not up_ok:
                ds = min(ds, 0.0)
            ds *= m_down if ds < 0 else m_up
            sup[k] = float(np.clip(sup_plan[k] + ds, lo, hi))
        for z in range(nc):
            if free[z]:
                continue
            period = (2 + z % 3) * 3600
            d = scale * fac[k] * (wts["setpoint"] * level(seed, z, int((t - t_start) // period), (-0.4, 0.0, 0.4))
                                  + wts["slow"] * level(seed, 200 + z, int((t - t_start) // 86400), SLOW_LEVELS))
            if not up_ok:
                d = min(d, 0.0)
            d *= float(down_amp[z] if d < 0 else up_amp[z])
            hi_z = upper[k, z] + default_offset
            if cap is not None:
                hi_z = min(hi_z, cap[k, z] + 0.4)
            sp[k, z] = float(np.clip(sp_plan[k, z] + d, lower[k, z] + default_offset, max(hi_z, sp_plan[k, z])))
            if z in probe and bool(quiet[k]) and T_pred is not None:
                pb = f"{z}:{int(t // PROBE_BLOCK)}"
                if pb not in held:
                    bias = level(seed, 50 + z, int(t // PROBE_BLOCK), (0.0, 0.2, -0.1))
                    edge = round(float(T_pred[k][z]) + float(offs[z]) + bias, 1)
                    if cap is not None and edge > cap[:, z].max() + 0.4:
                        continue                         # warmer than anyone asks all day: no night to ask for heat
                    held[pb] = edge
                sp[k, z] = float(np.clip(held[pb], lower[k, z] + default_offset,
                                         max(upper[k, z] + default_offset, held[pb])))
    for key in [k_ for k_ in held if (int(k_.split(":")[1]) + 1) * PROBE_BLOCK < grid[0]]:
        del held[key]
    return sp, sup


def _apply(mc, opt, ctx, grid, inp, fixed, price, *, sysd, p, plant, x0, d0, track, auto_cfg, active,
          master_gate=None, has_master=False, supply_control=True, sup_limits=(28.0, 50.0), now=None):
    """Replace the plan by an excited plan when that costs no comfort (AppDaemon apply_learning).

    Args:
        mc: configured core module.
        opt: optimised plan (sp, sup, res, terms).
        fixed: per controlled zone, True = do not vary (override, no reading, no preference).
        price: per-step price (EUR/kWh).
        sysd, p, plant, x0, d0: model for the re-simulation.
        track: engine track (session in track["learn"], counters in track["learn_auto"]).
        auto_cfg: {"on": bool, "scale": float, "budget": float}.
        active: True while MPC writes to the heating (learning only then).
        master_gate: the fitted master release curve (x90 known -> no more master sweep).

    Returns:
        (opt, info, master_offset): the (possibly) excited plan, a status dict for the dashboard and the
        master thermostat offset of the sweep (None = normal gate).
    """
    now = _time.time() if now is None else float(now)
    L = track.get("learn")
    auto = (not L) and bool(auto_cfg.get("on"))
    if not L and not auto:
        return opt, None, None
    if not active:
        return opt, {"state": "wacht", "result": "wait", "text": "Leermodus wacht: MPC stuurt nog niet (schaduwmodus)"}, None
    acc = L if L else auto_acc(track, now)
    amp = 1.0 if L else float(auto_cfg.get("scale", AUTO_SCALE))
    boost = 1.0 if L else boost_factor(track, now)
    amp = min(1.0, amp * boost)
    budget = None if L else float(auto_cfg.get("budget", AUTO_BUDGET))
    if budget is not None and float(acc.get("cost_eur", 0.0)) >= budget:
        return opt, {"state": "pauze", "result": "budget", "text": f"Autoleermodus gepauzeerd: dagbudget € {budget:.2f} bereikt "
                                              f"(€ {float(acc.get('cost_eur', 0.0)):.2f} geleerd vandaag)"}, None
    nc = mc.NC
    probe = probe_zones(track.get("fit_last"), fixed, nc)          # session and auto (night only)
    held = L.setdefault("probe", {}) if L else acc.setdefault("probe", {})
    N = len(grid)
    pr = np.resize(np.asarray(price, float).ravel(), N) if np.size(price) else np.zeros(N)
    step_scale = None if L else price_factor(pr)
    weights = channel_weights(((track.get("fit_last") or {}).get("plant_info") or {}).get("unc"))
    base_kh = float(opt["terms"].get("kh_onder", 0.0))
    base_warm = float(opt["terms"].get("kh_warm", 0.0))
    # learning varies inside the band, but it must not make the plan noticeably colder than the plan it
    # varies nor make the heat pump start much more often (1.9.1: auto-learning with a raised scale took a
    # plan from 1 to 12 starts and 0.7 to 33 Kh under the setpoints)
    base_pref = float(opt["terms"].get("kh_voorkeur", 0.0))
    base_starts = opt["terms"].get("starts")
    hours = len(grid) * DT / 3600.0
    pref_room = max(1.0, 0.15 * base_pref)
    starts_room = max(2, int(round(2 * hours / 24.0)))
    found = None
    for frac, use_sup in ((1.0, True), (0.5, True), (1.0, False)):
        sp, sup = excitation(grid, opt["sp"], opt["sup"], ctx, fixed, nc=nc, th_offset=plant.get("th_offset"),
                             default_offset=mc.THERMOSTAT_OFFSET, scale=amp * frac,
                             T_pred=np.asarray(opt["res"]["T"])[:-1], session=L, use_sup=use_sup,
                             supply_control=supply_control, sup_limits=sup_limits, probe=probe,
                             held=held, step_scale=step_scale, weights=weights)
        res, terms = mc.evaluate_plan(sysd, p, plant, x0, d0, inp, sp, sup, ctx)
        if (terms["kh_onder"] <= base_kh + 0.5 and terms.get("kh_warm", 0.0) <= base_warm + 0.25
                and terms.get("kh_voorkeur", 0.0) <= base_pref + pref_room
                and (base_starts is None or terms.get("starts", 0) <= base_starts + starts_room)):
            found = (sp, sup, res, terms, frac, use_sup)
            break
    if found is None:
        acc["dropped"] = int(acc.get("dropped", 0)) + 1
        return opt, {"state": "pauze", "result": "drop", "text": "Leermodus pauzeert dit kwartier: variatie zou comfort kosten"}, None
    sp, sup, res, terms, frac, use_sup = found
    result = "ok" if frac >= 1 and use_sup else ("half" if frac < 1 else "nosup")
    if frac < 1:
        acc["scaled"] = int(acc.get("scaled", 0)) + 1
    pf_new = float(np.atleast_1d(res.get("Pfan", 0.0))[0])
    pf_old = float(np.atleast_1d(opt["res"].get("Pfan", 0.0))[0])
    dP = float(res["P"][0] + pf_new - opt["res"]["P"][0] - pf_old)
    if res.get("F") is not None and ctx.get("price_gas") is not None:      # a boiler: what varies is its gas or heat
        dP, pr = float(res["F"][0] - opt["res"]["F"][0]), np.asarray(ctx["price_gas"], float)[:N]
    # what it costs to make this heat now and not later in the day: heat left out now is only put off, it is not a saving
    cost = dP * float(pr[0] - np.mean(pr[:DAY_STEPS])) * DT / 3.6e6
    acc["cost_eur"] = round(float(acc.get("cost_eur", 0.0)) + cost, 3)
    acc["kwh"] = round(float(acc.get("kwh", 0.0)) + dP * DT / 3.6e6, 3)
    acc["steps"] = int(acc.get("steps", 0)) + 1
    master_off = None
    if has_master and (master_gate or {}).get("x90") is None:
        if L:
            master_off = level(L["seed"], 77, int((now - L["start"]) // BLOCK), MASTER_LEVELS)
        elif bool(night(np.array([now]))[0]):                     # auto: the sweep only at night
            master_off = level(100003 + int(now // 86400), 77, int(now // BLOCK), MASTER_LEVELS)
    new = dict(opt, sp=sp, sup=sup, res=res, terms=terms)
    reason = "setpoint + aanvoer" if use_sup and supply_control else "alleen setpoints (aanvoer vast)"
    var = (f"aanvoer {sup[0] - opt['sup'][0]:+.0f} K, " if supply_control else "") + \
        "setpoints " + ", ".join(f"{d:+.1f}" for d in np.asarray(sp[0]) - np.asarray(opt["sp"][0])) + " K"
    if L:
        left = (float(L["until"]) - now) / 3600
        text = (f"Leermodus actief, nog {left:.0f} u ({reason}): {var}"
                + (f", master thermostat-offset {master_off:.1f} K" if master_off else "")
                + (f"; thermostaatproef in zone {', '.join(str(z) for z in sorted(probe))}" if probe else ""))
        info = {"state": "actief", "scale": amp * frac, "text": text, "probe": sorted(probe), "weights": weights}
    else:
        pf = float(step_scale[0]) if step_scale is not None else 1.0
        night_probe = sorted(probe) if bool(night(np.array([now]))[0]) else []
        info = {"state": "auto", "scale": amp * frac * pf, "price_factor": round(pf, 2), "probe": night_probe,
                "weights": weights,
                "text": f"Autoleermodus ({reason}, prijsfactor {pf:.1f}): {var}; vandaag € {float(acc['cost_eur']):.2f} van € {budget:.2f}"
                        + (f", master thermostat-offset {master_off:.1f} K" if master_off else "")
                        + (f"; thermostaatproef in zone {', '.join(str(z) for z in night_probe)}" if night_probe else "")}
    info.update({"result": result, "boost": round(boost, 2), "cost_step": round(cost, 4),
                 "planned": planned(grid, opt, new)})
    return new, info, master_off


# ------------------------------------------------------------------ log, feedback, status (review item 8)
LOG_KEEP_S = 7 * 86400
BOOST = 1.5                  # auto amplitude boost when almost nothing was applied for days
BOOST_BELOW = 0.03           # K: mean |setpoint variation| per applied quarter that counts as "almost nothing"
BOOST_DAYS = 2


def planned(grid, opt, new):
    """Planned variation over the horizon (new plan − optimised plan) for the learning timeline."""
    try:
        ds = np.round(np.asarray(new["sup"], float) - np.asarray(opt["sup"], float), 1)
        dz = np.round(np.asarray(new["sp"], float) - np.asarray(opt["sp"], float), 2)
        return {"t0": int(grid[0]), "dt": DT, "ds": ds.tolist(), "dz": dz.tolist()}
    except Exception:
        return None


def log_step(track, now, info, opt, new, price=None, master_off=None):
    """Append this quarter's learning outcome to track['learn_log'] (7 days kept).

    Record: t, m (mode s=session a=auto), r (result ok/half/nosup/drop/budget/wait), ds (supply K),
    dz (setpoint K per zone), c (EUR), pf (price factor), mo (master offset), pr (probed zones).
    """
    if not info:
        return None
    rec = {"t": int(now), "m": "s" if info.get("state") == "actief" else "a", "r": info.get("result") or "?"}
    try:
        if new is not opt and new.get("sp") is not None:
            rec["ds"] = round(float(np.asarray(new["sup"])[0] - np.asarray(opt["sup"])[0]), 1)
            rec["dz"] = [round(float(v), 2) for v in np.asarray(new["sp"])[0] - np.asarray(opt["sp"])[0]]
    except Exception:
        pass
    for k_in, k_out in (("cost_step", "c"), ("price_factor", "pf"), ("probe", "pr")):
        if info.get(k_in) not in (None, [], 1.0) or (k_in == "price_factor" and info.get(k_in) is not None):
            rec[k_out] = info[k_in]
    if master_off:
        rec["mo"] = master_off
    log = track.setdefault("learn_log", [])
    log.append(rec)
    cut = now - LOG_KEEP_S
    while log and log[0]["t"] < cut:
        log.pop(0)
    return rec


def realised(track, now, days=1):
    """Mean |variation| actually applied per quarter over the last ``days`` (auto + session)."""
    log = [r for r in track.get("learn_log") or [] if r["t"] >= now - days * 86400]
    dz = [abs(v) for r in log for v in (r.get("dz") or [])]
    ds = [abs(r["ds"]) for r in log if r.get("ds") is not None]
    applied = sum(1 for r in log if r.get("r") in ("ok", "half", "nosup"))
    return {"quarters": len(log), "applied": applied,
            "dz_mean": round(float(np.mean(dz)), 3) if dz else 0.0,
            "ds_mean": round(float(np.mean(ds)), 2) if ds else 0.0,
            "cost": round(sum(float(r.get("c") or 0) for r in log), 3)}


def boost_factor(track, now):
    """Auto-learning amplitude boost: ×BOOST when the last BOOST_DAYS days had a log but almost no
    applied setpoint variation (the comfort guard / slack scaling ate it all)."""
    log = track.get("learn_log") or []
    if not log or now - log[0]["t"] < BOOST_DAYS * 86400:
        return 1.0
    r = realised(track, now, BOOST_DAYS)
    return BOOST if r["quarters"] > 48 and r["dz_mean"] < BOOST_BELOW else 1.0


LEARNED, LEARNING = 0.3, 0.6       # learned-ratio thresholds


def status(unc, th_n=None, target=PROBE_TARGET):
    """Learned / learning / unknown per parameter group (and per thermostat switching point)."""
    names = {"Cz": "luchtcapaciteit kamers", "Cm": "thermische massa", "Hm": "massa ↔ lucht",
             "k_env": "schil (gevel/ramen)", "H_floor": "vloer", "Hc": "dak/zolder", "H_slab": "vloerplaat",
             "K": "tussen verdiepingen", "Kv": "tussen kamers", "g": "zon per kamer", "kI": "interne winst",
             "b": "restwarmte per kamer"}
    out = []
    for k, v in (unc or {}).items():
        st = "geleerd" if v < LEARNED else ("leert" if v < LEARNING else "onbekend")
        out.append({"key": k, "name": names.get(k, k), "ratio": v, "state": st})
    for z, n in enumerate(th_n or []):
        v = round(max(0.0, 1.0 - float(n or 0) / target), 3)
        st = "geleerd" if v <= 0 else ("leert" if v < 0.75 else "onbekend")
        out.append({"key": f"th{z}", "name": f"thermostaat zone {z}", "ratio": v, "state": st, "n": n})
    return out


def apply(mc, opt, ctx, grid, inp, fixed, price, **kw):
    """Learning on the optimised plan (see :func:`_apply`), plus the per-quarter log entry."""
    now = kw.get("now")
    now = _time.time() if now is None else float(now)
    new, info, moff = _apply(mc, opt, ctx, grid, inp, fixed, price, **kw)
    if info:
        try:
            log_step(kw["track"], now, info, opt, new, master_off=moff)
        except Exception:
            pass
    return new, info, moff


def master_margin(gate, default=0.8):
    """Gate margin above max(master T, house average): max(x90, 0.5) + 0.3 once the release curve is
    known (AppDaemon master_value), else the configured offset."""
    x90 = (gate or {}).get("x90")
    if x90 is None:
        return float(default)
    return round(max(float(x90), 0.5) + 0.3, 2)


def payload(track, info, auto_cfg, active, plant=None, prev_model_time=None):
    """Learning block of mpc.json (AppDaemon learning_json + _auto_json)."""
    track = track or {}
    L = track.get("learn")
    acc = track.get("learn_auto") or {}
    on = bool(auto_cfg.get("on")) and not L
    fl = track.get("fit_last") or {}
    return {"active": bool(L), "until": int(L["until"]) if L else None, "days": L.get("days") if L else None,
            "cost_eur": L.get("cost_eur") if L else None, "kwh": L.get("kwh") if L else None,
            "steps": L.get("steps") if L else None, "scaled": L.get("scaled") if L else None,
            "dropped": L.get("dropped") if L else None, "info": info,
            "history": (track.get("learn_history") or [])[-3:],
            "auto": {"active": on and bool(active), "scale": auto_cfg.get("scale"), "budget": auto_cfg.get("budget"),
                     "source": "integratie", "today_eur": acc.get("cost_eur"), "today_kwh": acc.get("kwh"),
                     "steps": acc.get("steps"), "scaled": acc.get("scaled"), "dropped": acc.get("dropped")},
            "prev_model": prev_model_time, "last_command": track.get("last_command"),
            "master_gate": track.get("master_gate"), "fan_fit": track.get("fan_fit"),
            "th_offset": (plant or {}).get("th_offset"),
            "th_offset_n": (fl.get("plant_info") or {}).get("th_offset_n"),
            "learn_hist": list(track.get("learn_hist") or [])[-60:],
            "rmse_1h_mean": track.get("rmse_1h_mean"), "rmse_1h_n": track.get("rmse_1h_n"),
            "log": list(track.get("learn_log") or []),
            "realised": {"day": realised(track, _time.time(), 1), "week": realised(track, _time.time(), 7)},
            "status": status((fl.get("plant_info") or {}).get("unc"), (fl.get("plant_info") or {}).get("th_offset_n")),
            "fits": [{k: f.get(k) for k in ("t", "accepted", "val_new", "val_old", "reason")}
                     for f in (track.get("refits") or [])[-14:]]}


# ------------------------------------------------------------------ what has been learned (UI)
def _ts(t):
    try:
        import time as _t
        return _t.strftime("%Y-%m-%dT%H:%M", _t.localtime(float(t)))
    except (TypeError, ValueError):
        return t


def learned_overview(track, plant=None, p=None, act=None, rooms=None, zones=None, price_model=None,
                     links=None, cal=None):
    """One row per thing HeatMind learns: what, the value, learned from which data, when, how much
    data, and a state (learned / learning / unknown / off). For the Learning tab.

    Every argument is optional; a module without data gives a row with state 'unknown' (or none
    when the feature is not configured), so users see what is still missing.
    """
    track, plant, act = track or {}, plant or {}, act or {}
    fl = track.get("fit_last") or {}
    pi = fl.get("plant_info") or {}
    fit_t = fl.get("time") or (track.get("refits") or [{}])[-1].get("t")
    unc = pi.get("unc") or {}
    rows = []

    def row(module, what, value, src, when, n=None, state=None, ratio=None):
        if state is None:
            state = ("geleerd" if ratio < LEARNED else "leert" if ratio < LEARNING else "onbekend") \
                if ratio is not None else ("geleerd" if value not in (None, "", "–") else "onbekend")
        rows.append({"module": module, "what": what, "value": value, "from": src, "when": _ts(when) if when else None,
                     "n": n, "state": state, "ratio": ratio})

    zn = [z.get("name") for z in zones or []]
    rn = [r.get("name") for r in rooms or []]
    val = (track.get("fit_val") or {}).get("rmse_6h") or []
    fin = [v for v in val if v is not None and v == v]
    row("Huismodel", "warmtecapaciteit, schil, koppelingen tussen kamers",
        f"validatie 6 u {sum(fin) / len(fin):.2f} K" if fin else None,
        "8 dagen kamertemperaturen, buiten, warmte van de bron, zon, ventilatie (nachtelijke fit)",
        fit_t, pi.get("usable") or pi.get("steps"),
        ratio=max([v for k, v in unc.items() if k in ("Cz", "Cm", "Hm", "K", "Kv", "k_env")] or [None]) if unc else None)
    if plant.get("UA"):
        row("Radiatoren", "afgifte per kamer (W/K)", ", ".join(f"{n} {v:.0f}" for n, v in zip(zn, plant["UA"])),
            "gemeten warmte × kamer die om warmte vraagt (closed-loop zoekactie)", fit_t, pi.get("emitter_n"),
            state="geleerd" if pi.get("emitter_used") else "leert")
    up = plant.get("UA_p") or []
    passive = [r for r in (rooms or []) if not r.get("controlled", True) and r.get("passive")]
    if passive:
        row("Radiatoren zonder thermostaat", "afgifte (W/K)",
            ", ".join(f"{r.get('name')} {v:.0f}" for r, v in zip(passive, [v for v in up if v] or up)),
            "gemeten warmte terwijl het CV-water stroomt, beoordeeld op de kamer en haar buren", fit_t, None,
            state="leert")
    if pi.get("cop_median") is not None or pi.get("stooklijn_n"):
        row("Warmtebron", "COP en stooklijn" if pi.get("cop_median") is not None else "stooklijn",
            f"COP mediaan {pi['cop_median']:.1f}" if pi.get("cop_median") is not None else None,
            f"warmte van de bron + aanvoer ({pi.get('heat_source') or '?'}), buitentemperatuur", fit_t,
            pi.get("stooklijn_n"))
    th, thn = plant.get("th_offset") or [], pi.get("th_offset_n") or track.get("th_offset_n") or []
    for i, n in enumerate(zn):
        cnt = thn[i] if i < len(thn) else None
        row("Thermostaten", f"schakelpunt {n}", f"{th[i]:.2f} K onder setpoint" if i < len(th) else None,
            "kwartieren waarin de thermostaat schakelt (nachtproeven)", fit_t, cnt,
            ratio=1.0 if cnt is None else max(0.0, 1 - float(cnt) / PROBE_TARGET))
    if p is not None and p.get("g") is not None:
        g = p["g"]
        row("Zon", "zonnewinst per kamer", ", ".join(f"{n} {100 * float(v):.0f} %" for n, v in zip(rn, g)),
            "zonnestraling / PV als maat voor de zon, per kamer gefit", fit_t, None, ratio=unc.get("g"))
    if p is not None and p.get("kI") is not None:
        row("Interne warmte", "deel van het apparatenvermogen dat de kamers verwarmt",
            f"{100 * float(p['kI'][0]):.0f} %", "interne-winstsensor (afgekapte kwartieren tellen voor 30 %)", fit_t,
            None, ratio=unc.get("kI"))
    if p is not None and p.get("b") is not None and rn:
        row("Restwarmte", "constante warmte per kamer (W)",
            ", ".join(f"{n} {float(v):+.0f}" for n, v in zip(rn, p["b"])), "wat de rest van het model niet verklaart",
            fit_t, None, ratio=unc.get("b"))
    fc = pi.get("fan_curve") or {}
    if fc:
        row("Ventilatie", "ventilatorstand → luchtdebiet", f"R² {fc.get('r2', 0):.2f}",
            "ventilatorstand en ventilatiedebiet-sensor", fit_t, fc.get("n"),
            state="geleerd" if (fc.get("r2") or 0) > 0.6 else "leert")
    mg = track.get("master_gate") or {}
    if mg:
        row("Master-thermostaat", "wanneer hij de warmtebron vrijgeeft",
            f"50 % bij {mg['x50']:+.1f} K, 90 % bij {mg['x90']:+.1f} K" if mg.get("x90") is not None else None,
            "offset-sweep (nacht) en schakelmomenten", None, mg.get("n"),
            state="geleerd" if mg.get("x90") is not None else "leert")
    sh = act.get("shower_log")
    if act.get("shower_day") is not None or sh:
        home = [d for d in sh or [] if d.get("home")]
        row("Douche", "aandeel warm water dat de doucheruimte verwarmt, douchetijden",
            f"{100 * float(np.atleast_1d(p['kS'])[0]):.0f} %" if p is not None and p.get("kS") is not None else None,
            "daling boilervattemperatuur + stijging vocht in de doucheruimte", fit_t, len(home),
            state="geleerd" if len(home) >= 14 else ("leert" if home or act.get("shower_profile") else "onbekend"))
    pr = next((r for r in rooms or [] if (r or {}).get("plant")), None)
    if pr is not None:
        kp = float(np.atleast_1d(p["kP"])[0]) if p is not None and p.get("kP") is not None else None
        row("Installatieruimte", f"warmte van boilervat en buffer in {pr.get('name') or pr.get('id')}",
            f"{kp:.1f} W/K (≈ {kp * 60:.0f} W bij een vat van 80 °C)" if kp is not None else None,
            "temperatuur boilervat/buffer × temperatuur van de installatieruimte en buren (nachtelijke fit)",
            fit_t, None, state="geleerd" if fit_t and kp is not None else "onbekend")
    if price_model:
        row("Prijsvoorspeller", "prijs na de bekende uren", f"R² {price_model.get('r2', 0):.2f}",
            "prijshistorie per uur en dag", price_model.get("t"), price_model.get("n"),
            state="geleerd" if (price_model.get("r2") or 0) > 0.3 else "leert")
    if links is not None:
        row("Apparaten", "apparaat → kamer koppelingen", f"{len(links)} gekoppeld" if links else None,
            "stroomverbruik per apparaat × temperatuurreactie per kamer", None, len(links) if links else 0,
            state="geleerd" if links else "onbekend")
    if cal is not None:
        n = cal.get("n") or {}
        row("Vooruitblik", "betrouwbaarheid per vooruitkijkdag", ", ".join(f"{k} d: {v}×" for k, v in sorted(n.items()))
            or None, "voorspelde vs gemeten warmte per dag", None, sum(n.values()) if n else 0,
            state="geleerd" if n and min(n.values()) >= 3 else ("leert" if n else "onbekend"))
    return rows
