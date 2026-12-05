"""Trust-gating + fallback safety-net for the HACS integration (fase 3 port of mpc_trust).

Pure python (numpy only) so the offline tests cover it. Model (same as the AppDaemon app):
- per-zone authority alpha from the 1 h prediction error rmse_1h, clipped into [0,1] over
  trust_rmse=[lo,hi]; a zone with alpha 0 (or "cold while MPC gave less heat") gets a
  zone_hold for zone_hold_hours;
- the plan is blended towards the baseline by g*alpha (blend_sp);
- safety_hard() stops control altogether when there is no fitted model, the fit quality is
  too bad, or rmse_1h exceeded fallback_rmse for fallback_cycles cycles in a row.
"""
import numpy as np

TRUST_DEFAULTS = {"trust_rmse": [0.4, 1.0], "quality_rmse": [0.6, 1.0], "quality_rmse_stop": 1.5,
                  "fallback_rmse": 1.5, "fallback_cycles": 3, "zone_hold_hours": 2, "fallback_cold": 1.0}


def tcfg(cfg, key):
    return cfg.get(key, TRUST_DEFAULTS[key])


def alpha_from_rmse(r1, n, lo, hi):
    """Per-zone authority from the 1 h rmse list; full trust until 8 samples exist."""
    alpha = np.ones(len(r1), float)
    if n >= 8:
        for z, r in enumerate(r1):
            if r is not None:
                alpha[z] = float(np.clip((hi - r) / max(hi - lo, 1e-6), 0.0, 1.0))
    return alpha


def authority(track, zone_ids, now, cfg):
    """Port of TrustMixin.authority(): alpha per zone + zone holds (mutates holds dict)."""
    lo, hi = tcfg(cfg, "trust_rmse")
    r1 = track.get("rmse_1h") or [None] * len(zone_ids)
    n1 = track.get("rmse_1h_n", 0)
    cold = track.get("cold") or [0.0] * len(zone_ids)
    holds = track.setdefault("holds", {})
    for k in [k for k, v in holds.items() if v["until"] <= now]:
        del holds[k]
    alpha = alpha_from_rmse(r1, n1, lo, hi)
    notes = [None] * len(zone_ids)
    hold_h = float(tcfg(cfg, "zone_hold_hours")) * 3600
    for z, zid in enumerate(zone_ids):
        reason = None
        if cold[z] > float(cfg.get("fallback_cold", TRUST_DEFAULTS["fallback_cold"])):
            reason = f"{cold[z]:.1f} K te koud terwijl MPC minder warmte gaf"
        elif alpha[z] <= 0:
            reason = f"voorspelfout {r1[z]:.2f} K" if r1[z] is not None else "voorspelfout"
        if reason and zid not in holds:
            holds[zid] = {"until": now + hold_h, "reason": reason}
            notes[z] = reason
        if r1[z] is not None and n1 >= 8 and alpha[z] < 1:
            notes[z] = notes[z] or f"voorspelfout {r1[z]:.2f} K"
    held = np.array([zid in holds for zid in zone_ids])
    alpha = np.where(held, 0.0, alpha)
    q = [v for v in ((track.get("fit_val") or {}).get("rmse_6h") or [])[:len(zone_ids)] if v is not None]
    qm = float(np.mean(q)) if q else None
    qlo, qhi = tcfg(cfg, "quality_rmse")
    g = 1.0 if qm is None else float(np.clip(1.0 - 0.7 * (qm - qlo) / max(qhi - qlo, 1e-6), 0.3, 1.0))
    free = ~held
    a_sup = g * (float(np.mean(alpha[free])) if free.any() else 0.0)
    return {"alpha": alpha, "g": g, "a_sup": a_sup, "held": held, "notes": notes, "quality": qm}


def safety_hard(track, cfg, bad_cycles):
    """Reasons that stop MPC control altogether; None = safe to control."""
    if not track.get("fitted"):
        return "Nog geen gefit model"
    q = [v for v in (track.get("fit_val") or {}).get("rmse_6h") or [] if v is not None]
    if q and float(np.mean(q)) > tcfg(cfg, "quality_rmse_stop"):
        return f"Model niet goed genoeg (6 u-fout {float(np.mean(q)):.2f} K)"
    r1 = track.get("rmse_1h_mean")
    if r1 is not None and track.get("rmse_1h_n", 0) >= 8 and r1 > float(cfg.get("fallback_rmse", 1.5)):
        if bad_cycles >= int(tcfg(cfg, "fallback_cycles")):
            return f"Voorspelfout 1 u {bad_cycles} kwartieren achter elkaar te groot ({r1:.2f} K)"
    return None


def blend_sp(sp_plan, sp_base, alpha, g):
    """Scale the planned setpoints towards the baseline by g*alpha (per zone)."""
    a = g * np.asarray(alpha, float)
    sp_plan = np.asarray(sp_plan, float)
    sp_base = np.asarray(sp_base, float)
    if sp_plan.ndim == 1:
        sp_plan = np.tile(sp_plan, (len(sp_base), 1)) if sp_base.ndim > 1 else sp_plan
    return sp_base + (sp_plan - sp_base) * a[None, :]
