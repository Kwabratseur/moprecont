"""Goals of the plan: profile weights, comfort band, ATG limits, night setback and the actuator models
(port of AppDaemon MPCEngine.criteria / running_mean / night_mask / build_ctx) — pure python.

The Doelen page's controls (profile, own weights, air quality, comfort class, night window) are read
from the integration's own entities and turned into the optimiser's weights and context:

  pref / lower / upper   per step and zone: preferred temperature, the band below it (never under the
                         adaptive ATG limit for a room kept warmer than that), the ATG upper limit;
                         inside the night window the lower limit drops to "niet kouder dan"
  sp_cap, warm, sunny    how far MPC may raise a thermostat (nothing when the windows get a lot of sun),
                         the "too warm" line, sunny steps
  price_eff              the price the optimiser counts (alpha mixes dynamic price and its mean, w_pv
                         counts PV surplus at the export price)
  co2 / fan / blind      the actuator models (fan.py, blinds.py) so ventilation and blinds are planned
                         together with heating and supply
"""
from datetime import datetime, timedelta

import numpy as np


def criteria(mc, state, num, ents, weights_override=None):
    """Weights and comfort settings from the integration's entities (missing: Balans defaults).

    state(entity) -> state string or None; num(entity) -> float or None; ents: entity ids by role.
    """
    prof = state(ents.get("profile")) or "Balans"
    if prof in mc.PROFILES:
        w = dict(mc.DEFAULT_WEIGHTS, **mc.PROFILES[prof])
    else:                                       # "Eigen": the sliders, Balans for whatever is missing
        base = mc.PROFILES["Balans"]
        w = dict(mc.DEFAULT_WEIGHTS, **base)
        g = lambda k, d: (lambda v: d if v is None else v)(num(ents.get(k)))
        w.update({"w_under": g("w_comfort", base["w_under"]), "w_iaq": g("w_air", base["w_iaq"]),
                  "alpha": g("w_price", base["alpha"]), "w_cycle": g("w_calm", base["w_cycle"]),
                  "w_pv": g("w_sun", base["w_pv"]), "band": g("band", base["band"])})
        w["w_track"] = track_weight(w["band"], w["w_under"])
        prof = "Eigen"
    w.update({k: v for k, v in (weights_override or {}).items() if k in w})
    air = state(ents.get("air")) or "Normaal"
    air = air if air in mc.AIR_TARGETS else "Normaal"
    target, cmax = mc.AIR_TARGETS[air]
    cls = state(ents.get("comfort_class")) or "II"
    cls = cls.replace("klasse", "").strip() if isinstance(cls, str) else "II"
    nm = num(ents.get("night_min"))
    return {"profile": prof, "w": w, "air": air, "co2_target": target, "co2_max": cmax,
            "cls": cls if cls in mc.ATG_CLASSES else "II",
            "night": state(ents.get("night")) == "on",
            "night_start": state(ents.get("night_start")) or "23:00:00",
            "night_end": state(ents.get("night_end")) or "06:30:00",
            "night_min": 17.0 if nm is None else nm}


# (band K, w_track EUR/Kh) of the Comfort, Balans and Zuinig profiles: the own-weights mapping follows them
_TRACK_POINTS = ((0.3, 0.20), (0.6, 0.05), (1.0, 0.005))


def track_weight(band, w_under):
    """w_track for own weights: the profiles' value at this band (log-interpolated), scaled by the
    comfort slider against Balans (6). Before 1.9.1 a wide band gave 0.002 EUR/Kh whatever the comfort
    slider said, so a plan with comfort 8.5 still rode the bottom of the band."""
    b = [x for x, _ in _TRACK_POINTS]
    lw = [np.log(y) for _, y in _TRACK_POINTS]
    base = float(np.exp(np.interp(float(band), b, lw)))
    return max(0.002, base * max(0.0, float(w_under)) / 6.0)


def safe_band(band, rmse=None, fallback_cold=1.0, floor=0.25):
    """Per zone the band the plan may use: never so deep that ordinary prediction error trips the safety
    net (which acts at fallback_cold K under the preference). The zone's 1 h prediction error (or 0.25 K)
    is kept free under the band's floor."""
    out = []
    for r in (rmse or []):
        m = floor if r is None else max(floor, float(r))
        out.append(max(0.1, min(float(band), float(fallback_cold) - m)))
    return out


def running_mean(mc, grid, week=None, fc_To=None):
    """Running mean outdoor temperature per step (EN 16798-1) from measured and forecast daily means."""
    days = {}
    if week and week.get("T_o") is not None:
        for t, v in zip(week["grid"], week["T_o"]):
            if np.isfinite(v):
                days.setdefault(datetime.fromtimestamp(float(t)).date(), []).append(float(v))
    if fc_To is not None:
        for t, v in zip(grid, fc_To):
            d = datetime.fromtimestamp(float(t)).date()
            if d not in days or len(days[d]) < 48:
                days.setdefault(d, []).append(float(v))
    means = {d: float(np.mean(v)) for d, v in days.items()}
    out = np.zeros(len(grid))
    cache = {}
    for k, t in enumerate(grid):
        d = datetime.fromtimestamp(float(t)).date()
        if d not in cache:
            r = mc.running_mean_outdoor([means.get(d - timedelta(days=i)) for i in range(7, 0, -1)])
            cache[d] = r if r is not None else 10.0
        out[k] = cache[d]
    return out


def _tod(s):
    try:
        hh, mm = str(s).split(":")[:2]
        return int(hh) * 60 + int(mm)
    except (ValueError, AttributeError):
        return None


def night_mask(grid, cr):
    """Steps inside the night-setback window, or None when it is off or empty."""
    if not cr.get("night"):
        return None
    a, b = _tod(cr["night_start"]), _tod(cr["night_end"])
    if a is None or b is None or a == b:
        return None
    m = np.array([(lambda x: x.hour * 60 + x.minute)(datetime.fromtimestamp(float(t))) for t in grid])
    return (m >= a) | (m < b) if a > b else (m >= a) & (m < b)


def build_ctx(mc, grid, sp_base, inp, price, cr, trm, night_min_zone=None, pv=None,
              base_load=400.0, export=0.05, band_zone=None, cooled=False):
    """The optimiser context (AppDaemon build_ctx without the actuator models; add co2/fan/blind after).

    The upper limit rises with the weather outside. The standard means that for homes without cooling; one that is ``cooled``
    has a fixed limit as well, or the cooling would wait until it is 28 C inside."""
    w = cr["w"]
    n = len(grid)
    sp_base = np.asarray(sp_base, float)[:n]
    lims = np.array([mc.atg_limits(r, cr["cls"]) for r in trm])
    if cooled:
        lims[:, 1] = np.minimum(lims[:, 1], mc.COOLED_LIMITS.get(cr["cls"], mc.COOLED_LIMITS["II"]))
    night = night_mask(grid, cr)
    nmin = np.asarray(night_min_zone if night_min_zone is not None else [cr["night_min"]] * sp_base.shape[1], float)
    band = w["band"]
    if band_zone is not None and len(band_zone) == sp_base.shape[1]:
        band = np.minimum(float(w["band"]), np.asarray(band_zone, float))[None, :]   # per zone (safe_band)
    pref, lower, upper = mc.comfort_band(sp_base, band, lims[:, 0], lims[:, 1], night, nmin)
    sun = np.asarray(inp["S"], float)[:n]
    raise_k = np.where(sun >= w.get("sun_w", 1000.0), 0.0, w.get("raise_max", 0.5))
    ctx = {"pref": pref, "lower": lower, "upper": upper,
           "sp_cap": sp_base + raise_k[:, None],
           "warm": sp_base - mc.THERMOSTAT_OFFSET + w.get("warm_k", 1.0),
           "sunny": sun >= w.get("sun_w", 1000.0),
           "price_eff": mc.effective_price(np.asarray(price, float)[:n], w, pv, base_load, export),
           "co2_target": cr["co2_target"], "co2_max": cr["co2_max"], "trm": trm, "night": night}
    return ctx
