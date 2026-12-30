"""Shadow planning for the HACS integration (fase 3) — pure python, no Home Assistant imports.

Wraps the vendored core (core/mpc_core.py): build the thermal network from the wizard rooms,
run the Kalman estimator on live measurements and optimise setpoints + supply temperature over
a horizon. Shadow mode only — the plan is published via the coordinator/sensors, never written
to climate entities (that is a later fase-3 step; until then the marker switch protocol in
docs/HACS.md keeps the AppDaemon app in control).
"""
import numpy as np

from .core import mpc_core as mc

STEPS_PER_H = mc.STEPS_PER_H
DEFAULT_SUPPLY = 35.0
SUPPLY_LIMITS = (28.0, 50.0)


def build_model(house, floor_envelope=3.0, calibration=1.0):
    """house dict (house.build_house output) -> (params p, plant dict)."""
    b = {"zones": house["rooms"], "floor_envelope": float(floor_envelope),
         "calibration": float(calibration), "attic": bool(house.get("attic_sensors"))}
    for k in ("construction_year", "typology", "sun_to_mass"):
        if house.get(k) not in (None, ""):
            b[k] = house[k]
    mc.configure(b)
    return mc.default_params(), dict(mc.DEFAULT_PLANT)


def make_inputs(n, t_out, t_att, solar=0.0, internal=0.0, ventilation=0.0):
    """Constant-over-horizon disturbance inputs (N steps). Real forecasts plug in here later."""
    return {"T_o": np.full(n, float(t_out)), "T_att": np.full(n, float(t_att)),
            "S": np.full(n, float(solar)), "I": np.full(n, float(internal)),
            "Qv": np.full(n, float(ventilation)), "Iz": np.zeros((n, mc.NZ))}


def build_ctx(n, setpoints, band=1.0, price=0.30, warm_k=1.0):
    """Optimiser context: comfort band around the current setpoints + effective price (scalar or per-step)."""
    sp = np.asarray(setpoints, float)[:mc.NC]
    price = np.asarray(price, float)
    price_eff = price if price.ndim and len(price) == n else np.full(n, float(price))
    return {"pref": np.tile(sp, (n, 1)), "lower": np.tile(sp - band, (n, 1)),
            "upper": np.tile(sp + band, (n, 1)), "warm": np.tile(sp + warm_k, (n, 1)),
            "price_eff": price_eff}


def run_shadow_plan(house, floor_envelope, calibration, zone_temps, zone_setpoints,
                    t_out, t_att, price=0.30, horizon_h=24, est=None, p=None, plant=None,
                    inp=None, grid=None, sup_base=None, d_slow=None, init=None, supply_control=True,
                    ctx=None, weights=None, fixed_zones=None, q_known=None, q_sun=None, passes=3):
    """One shadow cycle: estimator step + MPC optimisation. Pure; keeps state via est/p/plant.

    ``inp`` (per-step forecast inputs, see forecast.make_forecast_inputs) and ``grid`` override
    the constant-input default; ``sup_base`` is the per-step supply baseline (the weather-compensated
    stooklijn sensor, see engine) — defaults to the constant DEFAULT_SUPPLY.
    ``q_known`` (NZ,) is the heat into each room over the last step that the model knows about
    (radiators incl. passive ones, sun, internal gains, ventilation; engine._kalman_inputs). Without it
    the Kalman disturbance absorbs all of that, and the plan counts it twice in its first hours.
    ``q_sun`` (NZ,) is the part of it that is sunlight, for houses with ``sun_to_mass``.
    Returns {"est", "p", "plant", "n", "plan"} where plan is the raw optimise() result, or a
    baseline simulation with "optimised": False on failure.
    """
    if p is None or plant is None:
        p, plant = build_model(house, floor_envelope, calibration)
    if est is None:
        est = mc.Estimator(p)
    n = max(1, int(horizon_h * STEPS_PER_H))
    tz = np.asarray(zone_temps, float)
    if est.x is None:
        est.init(tz[:mc.NZ])
    else:
        qk = np.zeros(mc.NZ) if q_known is None else np.nan_to_num(np.asarray(q_known, float)[:mc.NZ])
        est.step(float(t_out), float(t_att), qk, tz[:mc.NZ], sun=q_sun)
    if inp is None:
        inp = make_inputs(n, t_out, t_att)
    price_arr = inp.get("price") if inp else None
    sp_base = np.tile(np.asarray(zone_setpoints, float)[:mc.NC], (n, 1))
    if sup_base is None:
        sup_base = np.full(n, DEFAULT_SUPPLY)
    else:
        sup_base = np.asarray(sup_base, float)
        sup_base = sup_base[:n] if len(sup_base) >= n else np.pad(sup_base, (0, n - len(sup_base)), mode="edge")
    if ctx is None:
        ctx = build_ctx(n, zone_setpoints, price=price_arr if price_arr is not None else price)
    sysd = est.system
    # the lasting part of the Kalman disturbance (24 h mean, d_slow) stays in the prediction as a
    # constant heat input; only the deviation from it fades out (tau 6 h). Without this the model
    # forgets heat it structurally misses and plans too much (AppDaemon persistent_disturbance).
    p_pred, d0 = p, est.d
    if d_slow is not None:
        d_slow = np.asarray(d_slow, float)[:mc.NZ]
        p_pred = dict(p, b=np.asarray(p["b"], float) + d_slow)
        d0 = np.asarray(est.d, float) - d_slow
    try:
        opt = mc.optimise(sysd, p_pred, plant, est.T, d0, inp, sp_base, sup_base, ctx,
                          sup_limits=SUPPLY_LIMITS, init=init, weights=weights, fixed_zones=fixed_zones,
                          passes=passes, **({} if supply_control else {"sup_delta": (0,)}))
        opt = dict(opt)
        opt["optimised"] = True
    except Exception:
        res = mc.simulate(sysd, p_pred, plant, est.T, d0, inp, sp_base, sup_base)
        opt = {"res": res, "terms": mc.plan_terms(res, ctx, dict(mc.DEFAULT_WEIGHTS, **(weights or {}))),
               "sp": sp_base, "sup": sup_base, "optimised": False}
    return {"est": est, "p": p, "plant": plant, "n": n, "plan": opt, "ctx": ctx, "p_pred": p_pred, "d0": d0}


def plan_summary(out, zone_names, grid=None):
    """Coordinator/sensor-friendly summary of a run_shadow_plan result.

    With ``grid`` (epoch per step) the summary also carries ``series``: the planned setpoints,
    supply temperature, predicted zone temperatures and forecast inputs over the whole horizon —
    the data the dashboard's plan graphs draw (published as mpc.json by publish.py).
    """
    plan = out["plan"]
    res = plan.get("res", {})
    sp = plan.get("sp", res.get("sp"))
    zones = {}
    for i, name in enumerate(zone_names[:mc.NC]):
        zones[name] = {"sp_now": None if sp is None or len(sp) == 0 else round(float(sp[0][i]), 2),
                       "sp_end": None if sp is None or len(sp) == 0 else round(float(sp[-1][i]), 2)}
    terms = plan.get("terms", {})
    sup = plan.get("sup")
    q = res.get("Q")
    need_w = round(float(q[:2].sum()), 0) if q is not None and len(q) else None   # heat need next 30 min
    summary = {"optimised": bool(plan.get("optimised", False)), "steps": out["n"],
               "kwh": terms.get("kwh"), "cost": terms.get("energie"), "zones": zones,
               "sup_now": None if sup is None or len(sup) == 0 else round(float(sup[0]), 1),
               "need_w": need_w}
    # KPI chips (AppDaemon mpc.json 'kpi'): plan vs the baseline simulation of the optimiser
    bt = plan.get("base_terms") or {}
    base_res = plan.get("base_res")
    hours = out["n"] / STEPS_PER_H
    kpi = {"cost_plan": terms.get("energie"), "cost_base": bt.get("energie"),
           "kwh_plan": terms.get("kwh"), "kwh_base": bt.get("kwh"),
           "starts_plan_day": None if terms.get("starts") is None else round(terms["starts"] * 24.0 / hours, 1),
           "starts_base_day": None if bt.get("starts") is None else round(bt["starts"] * 24.0 / hours, 1),
           "terminal": None if plan.get("terminal") is None else round(float(plan["terminal"]), 2)}
    sp_ref = (out.get("ctx") or {}).get("pref")
    if sp_ref is not None and res.get("T") is not None:
        try:
            kpi["under_kh_plan"] = round(mc.under_kh(res, np.asarray(sp_ref)), 1)
            if base_res is not None:
                kpi["under_kh_base"] = round(mc.under_kh(base_res, np.asarray(sp_ref)), 1)
        except Exception:
            pass
    summary["kpi"] = {k: (round(float(v), 2) if isinstance(v, float) else v) for k, v in kpi.items()}
    if grid is not None:
        n = out["n"]
        series = {"t0": float(grid[0]), "step_s": float(mc.DT),
                  "sp": [[round(float(sp[k][i]), 2) for k in range(n)] for i in range(mc.NC)]
                          if sp is not None and len(sp) >= n else None,
                  "sup": [round(float(v), 1) for v in sup[:n]] if sup is not None and len(sup) >= n else None}
        T = res.get("T")
        if T is not None and len(T) > n:
            series["T"] = [[round(float(T[k][i]), 2) for k in range(n)] for i in range(len(T[0]))]   # alle NZ kolommen (incl. ongestuurde kamers)
        P = res.get("P")
        if P is not None and len(P) >= n:
            series["P"] = [round(float(v), 0) for v in P[:n]]
        for key in ("F", "Qh"):                      # gas or heat that goes in, heat that comes out (W)
            if res.get(key) is not None and len(res[key]) >= n:
                series[key] = [round(float(v), 0) for v in res[key][:n]]
                if base_res is not None and base_res.get(key) is not None and len(base_res[key]) >= n:
                    series[key + "_base"] = [round(float(v), 0) for v in base_res[key][:n]]
        Tw = res.get("Tw")
        if Tw is not None and len(Tw) >= n:
            series["Tw"] = [round(float(v), 1) for v in Tw[:n]]
        Q = res.get("Q")
        if Q is not None and len(Q) >= n:
            series["heating"] = [bool(q > 1) for q in np.asarray(Q)[:n].sum(axis=1)]
        if base_res is not None:
            bT = base_res.get("T")
            if bT is not None and len(bT) > n:
                series["T_base"] = [[round(float(bT[k][i]), 2) for k in range(n)] for i in range(len(bT[0]))]
            if base_res.get("P") is not None and len(base_res["P"]) >= n:
                series["P_base"] = [round(float(v), 0) for v in base_res["P"][:n]]
        ctx = out.get("ctx") or {}
        for key in ("lower", "upper"):
            a = ctx.get(key)
            if a is not None and len(a) >= n:
                series[key] = [[round(float(a[k][i]), 1) for k in range(n)] for i in range(np.asarray(a).shape[1])]
        if ctx.get("price_eff") is not None and len(ctx["price_eff"]) >= n:
            series["price_eff"] = [round(float(v), 3) for v in ctx["price_eff"][:n]]
        if plan.get("base") is not None and isinstance(plan["base"], dict) and plan["base"].get("sup") is not None:
            series["sup_base"] = [round(float(v), 1) for v in np.asarray(plan["base"]["sup"])[:n]]
        summary["series"] = series
    return summary
