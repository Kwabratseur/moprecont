"""The 48 h 'past' ring of the HACS integration (mpc.json past arrays, tracking).

The ring is a plain dict ``{key: [[t, v], ...]}`` with ascending t, persisted in the engine store.
Keys are entity-like series (``To``, ``P``, ``price``, ``sup``, ...) and per-room series
``"<room name>|T"``, ``"|sp"``, ``"|sp_plan"``, ``"|sp_base"``, ``"|d"``, ``"|pred1"``, ``"|pred6"``.

Predictions are stamped at the time they *predict* (t0 + 1 h, t0 + 6 h), like the AppDaemon
app's ring rows, so a past point holds "what was predicted for this moment 1 h / 6 h earlier"
and tracking compares it with what was measured at that moment.

Pure python + numpy, no Home Assistant imports.
"""
import math

KEEP_S = 50 * 3600          # keep 50 h of the past (mpc.json shows 48 h)
FUTURE_S = 7 * 3600         # predictions may be stamped up to 6 h ahead
MAX_POINTS = 600            # hard cap per key (60 s live keys: 50 h would be 3000 points)
MATCH_S = 450               # a measurement counts for a prediction within ±7.5 min


def _finite(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def append(ring, key, t, v, now=None):
    """Add one sample (replaces a sample at the same t), keep the list sorted and pruned."""
    pts = ring.setdefault(key, [])
    t = int(t)
    if pts and pts[-1][0] == t:
        pts[-1][1] = v
    elif not pts or pts[-1][0] < t:
        pts.append([t, v])
    else:                                    # out of order (a prediction stamped earlier than the last one)
        i = len(pts) - 1
        while i >= 0 and pts[i][0] > t:
            i -= 1
        if i >= 0 and pts[i][0] == t:
            pts[i][1] = v
        else:
            pts.insert(i + 1, [t, v])
    prune(pts, t if now is None else now)


def prune(pts, now):
    """Drop points older than KEEP_S before ``now`` and beyond the cap."""
    lo = now - KEEP_S
    k = 0
    while k < len(pts) and pts[k][0] < lo:
        k += 1
    if k:
        del pts[:k]
    if len(pts) > MAX_POINTS:
        del pts[:len(pts) - MAX_POINTS]


def value_at(pts, t, tol=MATCH_S):
    """Sample nearest to t within ±tol (None when there is none)."""
    if not pts:
        return None
    lo, hi = 0, len(pts)
    while lo < hi:                           # first index with pts[i][0] >= t
        mid = (lo + hi) // 2
        if pts[mid][0] < t:
            lo = mid + 1
        else:
            hi = mid
    best, bd = None, tol + 1
    for i in (lo - 1, lo):
        if 0 <= i < len(pts) and _finite(pts[i][1]):
            d = abs(pts[i][0] - t)
            if d < bd:
                best, bd = pts[i][1], d
    return float(best) if best is not None and bd <= tol else None


def stamp_predictions(ring, names, T, t0, steps_per_h=4, now=None):
    """Store the 1 h and 6 h ahead predictions of every room at the time they predict.

    T: predicted temperatures, rows = steps from t0 (row 0 = now), columns = rooms (``names`` order).
    """
    out = 0
    for lead_h, key in ((1, "pred1"), (6, "pred6")):
        k = lead_h * steps_per_h
        if T is None or len(T) <= k:
            continue
        row = T[k]
        for i, nm in enumerate(names):
            if i < len(row) and _finite(row[i]):
                append(ring, f"{nm}|{key}", int(t0 + lead_h * 3600), round(float(row[i]), 2),
                       now=t0 if now is None else now)
                out += 1
    return out


def tracking(ring, names, n_controlled, now, window_s=48 * 3600):
    """Prediction errors per room over the last ``window_s`` (AppDaemon MPCEngine.tracking).

    Args:
        names: room names, controlled zones first (the order of engine zones + uncontrolled).
        n_controlled: number of controlled zones (the mean and trust judge only those).

    Returns:
        {"rmse_1h": [...], "rmse_6h": [...], "rmse_1h_mean", "rmse_6h_mean", "rmse_1h_n", "rmse_6h_n",
         "rmse_1h_unc", "rmse_6h_unc"} — per-room lists in ``names`` order (None without data).
    """
    out = {}
    for key, name in (("pred1", "rmse_1h"), ("pred6", "rmse_6h")):
        per, n_rows, ctl_sq, unc_sq = [], 0, [], []
        for i, nm in enumerate(names):
            meas = ring.get(f"{nm}|T") or []
            sq = []
            for t, p in ring.get(f"{nm}|{key}") or []:
                if not (now - window_s <= t <= now) or not _finite(p):
                    continue
                m = value_at(meas, t)
                if m is not None:
                    sq.append((float(p) - m) ** 2)
            per.append(round(math.sqrt(sum(sq) / len(sq)), 3) if sq else None)
            (ctl_sq if i < n_controlled else unc_sq).extend(sq)
            if i < n_controlled:
                n_rows = max(n_rows, len(sq))
        out[name] = per
        out[name + "_mean"] = round(math.sqrt(sum(ctl_sq) / len(ctl_sq)), 3) if ctl_sq else None
        out[name + "_unc"] = round(math.sqrt(sum(unc_sq) / len(unc_sq)), 3) if unc_sq else None
        out[name + "_n"] = n_rows
    return out


def merge_backfill(ring, series, now, step_s=900):
    """Fill gaps in the ring from a measured history (series: {key: [(t, v), ...]}).

    Only points where the ring has no sample within ±step_s/2 are added, so values the
    integration logged itself always win. Returns the number of points added.
    """
    added = 0
    for key, pts in series.items():
        cur = ring.get(key) or []
        have = [p[0] for p in cur]
        new = []
        for t, v in pts:
            if not _finite(v) or t < now - KEEP_S or t > now:
                continue
            # nearest existing sample
            lo, hi = 0, len(have)
            while lo < hi:
                mid = (lo + hi) // 2
                if have[mid] < t:
                    lo = mid + 1
                else:
                    hi = mid
            near = any(0 <= i < len(have) and abs(have[i] - t) <= step_s // 2 for i in (lo - 1, lo))
            if not near:
                new.append([int(t), round(float(v), 3)])
        if new:
            merged = sorted(cur + new, key=lambda p: p[0])
            ring[key] = merged
            prune(merged, now)
            added += len(new)
    return added


def cold_check(ring, zone_names, now, offset=0.0, window_s=2 * 3600):
    """Per controlled zone the largest shortfall (K) under the preference in the last 2 h, counted
    only where MPC held heat back: the cycle was applied and the plan setpoint was below the
    preference (or the plan supply below the normal supply), outside tap-water runs. A room that is
    also too cold under normal control is no reason to fall back (AppDaemon MPCEngine.tracking).

    Returns (cold, cold_all): lists in zone order.
    """
    def at(key, t):
        return value_at(ring.get(key) or [], t)

    times = sorted({t for t, _v in (ring.get("applied") or []) if now - window_s <= t <= now})
    cold = [0.0] * len(zone_names)
    cold_all = [0.0] * len(zone_names)
    for t in times:
        applied = at("applied", t)
        sup_p, sup_b = at("sup_plan", t), at("sup_base", t)
        dhw_busy = (at("dhw", t) or 0.0) > 0.5
        sup_less = bool(applied and sup_p is not None and sup_b is not None and sup_p < sup_b - 0.5)
        for z, nm in enumerate(zone_names):
            T, base = at(f"{nm}|T", t), at(f"{nm}|sp_base", t)
            if T is None or base is None:
                continue
            short = base - offset - T
            cold_all[z] = max(cold_all[z], short)
            plan = at(f"{nm}|sp_plan", t)
            sp_less = bool(applied and plan is not None and plan < base - 0.05)
            if (sp_less or sup_less) and not dhw_busy:
                cold[z] = max(cold[z], short)
    return [round(v, 2) for v in cold], [round(v, 2) for v in cold_all]
