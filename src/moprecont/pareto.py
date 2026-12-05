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
    """Re-optimise the horizon once per profile; return {"t", "rows", "seconds"}.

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
    return {"t": int(now), "rows": rows, "seconds": round(time.time() - t0, 1)}
