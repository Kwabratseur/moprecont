"""Lowest supply temperature: the water temperature the most demanding heated room needs, learned
from the house itself, as the supply baseline (moprecont 1.9).

Per room, while its valve is open and it holds its setpoint, the emitter delivers what the room
loses: UA_emit (Tw - Tz) = H (Tz - T_o), so (Tw - Tz) / (Tz - T_o) = H / UA_emit = k. The median of
that ratio over the last 8 days is the room's k. The water a room needs to hold setpoint sp at an
outdoor temperature T_o is then sp + k (sp - T_o); the supply follows the room that needs the most,
plus a margin. Rooms whose valve is closed (they do not ask for heat) do not count.

The weather curve stays the upper limit: the baseline only goes lower than the curve, never higher,
so the optimiser's own decisions (pre-heating in cheap hours) work on top of it as before.
"""
from __future__ import annotations

import numpy as np

MIN_SAMPLES = 16          # quarter hours per room (4 h) before its k counts
MARGIN_K = 1.5            # K on top of the most demanding room
LOWEST_C = 22.0           # never plan a supply below this


def learn_k(data, nc, min_samples=MIN_SAMPLES):
    """k per controlled zone from a fit dataset (Tz, sp, valve, T_o, Tw_meas); None where too few
    clean samples. Returns (k list, samples per zone)."""
    Tz = np.asarray(data.get("Tz"), float)[:, :nc]
    sp = np.asarray(data.get("sp"), float)[:, :nc]
    valve = np.asarray(data.get("valve"), float)[:, :nc]
    T_o = np.asarray(data.get("T_o"), float)
    Tw = np.asarray(data.get("Tw_meas"), float)
    ks, ns = [], []
    for z in range(nc):
        dz = Tz[:, z] - T_o
        m = (np.nan_to_num(valve[:, z]) > 0.5) & np.isfinite(Tw) & np.isfinite(Tz[:, z]) & np.isfinite(T_o) \
            & (np.abs(np.nan_to_num(Tz[:, z] - sp[:, z], nan=9.0)) < 0.4) & (dz > 5.0) & (Tw > Tz[:, z] + 1.0)
        n = int(m.sum())
        ns.append(n)
        if n < min_samples:
            ks.append(None)
            continue
        r = (Tw[m] - Tz[m, z]) / dz[m]
        k = float(np.median(r))
        ks.append(round(k, 3) if 0.05 <= k <= 5.0 else None)
    return ks, ns


def needed_water(sp, t_out, k, active=None, margin=MARGIN_K):
    """Water temperature per step that the most demanding (active) room needs; None without any k.

    sp: setpoint per zone (constant) or (steps, zones); t_out: outdoor temperature per step;
    active: bool per zone (valve open / asks for heat), default all."""
    t_out = np.atleast_1d(np.asarray(t_out, float))
    sp = np.asarray(sp, float)
    if sp.ndim == 1:
        sp = np.repeat(sp[None, :], len(t_out), axis=0)
    need = None
    for z, kz in enumerate(k or []):
        if kz is None or z >= sp.shape[1] or (active is not None and not active[z]):
            continue
        w = sp[:, z] + kz * np.maximum(sp[:, z] - t_out, 0.0)
        need = w if need is None else np.maximum(need, w)
    return None if need is None else need + margin


def to_setpoint(water, plant, t_out):
    """The supply setpoint that gives this water temperature (inverse of the fitted curve
    Tw = c0 + c1 sup + c2 T_o); the water temperature itself without a usable fit."""
    sl = (plant or {}).get("stooklijn")
    water = np.asarray(water, float)
    if not sl or len(sl) < 3 or not sl[1] or float(sl[1]) < 0.3:
        return water
    c0, c1, c2 = (float(x) for x in sl[:3])
    return (water - c0 - c2 * np.asarray(t_out, float)) / c1


def baseline(curve, needed_sup, lowest=LOWEST_C, above_k=0.0):
    """The supply baseline: the needed supply, never below ``lowest`` and never more than ``above_k``
    above the weather curve (0 = never above it; 1.9.2: a room that needs warmer water than the curve
    gives may get it up to that margin)."""
    if needed_sup is None:
        return curve
    nd = np.maximum(np.asarray(needed_sup, float), lowest)
    if curve is None:
        return nd
    return np.minimum(np.asarray(curve, float) + max(0.0, float(above_k or 0.0)), nd)
