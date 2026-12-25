"""Profile trade-off (pareto front) for the HACS integration — pure port of the AppDaemon
ActuatorMixin.compute_pareto/_pareto_job (mpc_actuators.py).

Once per outlook run the plan is re-optimised once per optimiser profile (warm start from the
active plan), keeping the measures per profile, so the dashboard can show what each choice would
cost and deliver. Pure python: the engine feeds the last plan's pieces in.
"""
import time

import numpy as np

from .core import mpc_core as mc

TERM_KEYS = ("kwh", "energie", "kh_onder", "kh_voorkeur", "kh_boven", "ppmh", "co2_max", "starts")


def compute_pareto_rows(sysd, p, plant, x0, d0, inp, sp_base, sup_base, ctx, *,
                        active_profile, active_terms, weights_override=None,
                        sup_limits=(28.0, 50.0), fixed=None, supply_control=True,
                        passes=1, now=None):
    """Re-optimise the horizon once per profile; return {"t", "rows", "horizon_h", "seconds"}.

    Args:
        sysd/p/plant/x0/d0/inp/sp_base/sup_base/ctx: the last plan's pieces (see plan.run_shadow_plan).
        active_profile: name of the currently active profile (its row reuses active_terms).
        active_terms: the active plan's terms dict.
        weights_override: per-weight overrides from config ({"w_under": 6.0}).
        sup_limits: (min, max) supply setpoint.
        fixed: fixed_zones mask for optimise.
        supply_control: False limits the supply to its current value (sup_delta=(0,)).
        passes: optimiser passes per profile (1 = quick comparison).
    """
    now = time.time() if now is None else float(now)
    t0 = now
    rows = []
    for name in list(mc.PROFILES) + (["Eigen"] if active_profile == "Eigen" else []):
        if name == active_profile:
            terms = active_terms or {}
        else:
            w = dict(mc.DEFAULT_WEIGHTS, **mc.PROFILES[name])
            w.update({k: v for k, v in (weights_override or {}).items() if k in w})
            o = mc.optimise(sysd, p, plant, x0, d0, inp, sp_base, sup_base, ctx,
                            sup_limits=tuple(sup_limits), fixed_zones=fixed, weights=w,
                            passes=passes,
                            **({} if supply_control else {"sup_delta": (0,)}))
            terms = o.get("terms", {})
        rows.append({"profile": name, "active": name == active_profile,
                     **{k: (None if terms.get(k) is None else round(float(terms[k]), 2))
                        for k in TERM_KEYS}})
    return {"t": int(now), "rows": rows, "horizon_h": horizon(sp_base), "seconds": round(time.time() - t0, 1)}


def horizon(sp_base):
    """Hours a plan covers: the comparison only says something when every profile covers the same."""
    return round(len(sp_base) * mc.DT / 3600.0, 2)


def reuse_rows(prev, active_profile, active_terms, now, max_age_s=4 * 3600.0, horizon_h=None):
    """The previous comparison with only the active row refreshed, while it is younger than max_age_s
    and the active profile and the length of the plan (longer before a cold spell) are the same; None = compute anew. Re-optimising five profiles took about
    half a minute on a small host every hour, for rows that move little between runs."""
    if not isinstance(prev, dict) or prev.get("error") or not prev.get("rows") or active_profile is None:
        return None
    if now - float(prev.get("t") or 0) >= max_age_s or prev.get("horizon_h") != horizon_h:
        return None
    rows = prev["rows"]
    act = [r for r in rows if r.get("active")]
    if len(act) != 1 or act[0].get("profile") != active_profile:
        return None
    terms = active_terms or {}
    new_rows = [dict(r, **{k: (None if terms.get(k) is None else round(float(terms[k]), 2)) for k in TERM_KEYS})
                if r.get("active") else dict(r) for r in rows]
    return {"t": prev["t"], "rows": new_rows, "horizon_h": horizon_h, "seconds": 0.0, "reused": True}
