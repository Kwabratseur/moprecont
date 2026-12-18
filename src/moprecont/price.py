"""Ridge price model for the HACS integration (pure port of the AppDaemon PriceMixin, mpc_price.py).

Day-ahead prices are known until the end of today (or tomorrow after ~13:00). Beyond that this model
predicts the all-in price from hour-of-day profiles (weekday/weekend), wind, sun (PV proxy) and outdoor
temperature:

    price ~= hour profile (48 columns) + a*wind + b*wind^2 + c*sun + d*T_out

It is a ridge regression on the last ``train_days`` of hourly history, refitted with the nightly fit
(engine.run_fit). Where a forecast input is missing (wind beyond the weather forecast) the training mean
is used, so that day falls back on the hour profile. The prediction is shifted by the mean difference
between the planner's (marginal) price and the all-in prediction over the last known 24 h.

No Home Assistant imports: the engine feeds series in and stores the fitted model via HA Store.
"""
import math
from datetime import datetime

import numpy as np

H = 3600.0

PRICE_DEFAULTS = {
    "train_days": 21,                   # days of hourly history (limited by what the recorder keeps)
    "ridge": 2.0,                       # regularisation
    "flat_tail_h": 6,                   # a forecast that stays exactly flat this long is a fill, not a price
    "min_train_hours": 72,              # fewer usable hours -> no model
}


def price_features(ts, wind, sun_kw, temp):
    """Design matrix: 24 hour columns per day type (weekday/weekend) + wind, wind^2, sun, temperature."""
    ts = np.asarray(ts, float)
    n = len(ts)
    lt = [datetime.fromtimestamp(float(t)) for t in ts]
    hour = np.array([x.hour for x in lt])
    wkend = np.array([x.weekday() >= 5 for x in lt])
    X = np.zeros((n, 48 + 4))
    X[np.arange(n), hour + 24 * wkend] = 1.0
    wind = np.asarray(wind, float) / 10.0
    X[:, 48] = wind
    X[:, 49] = wind ** 2
    X[:, 50] = np.asarray(sun_kw, float)
    X[:, 51] = np.asarray(temp, float) / 10.0
    return X


def fit_price_model(ts, price, wind, sun_kw, temp, ridge=2.0, min_hours=72):
    """Fit the ridge regression on hourly history.

    Args:
        ts: hourly grid (epoch s, one point per hour).
        price: all-in price per hour (EUR/kWh); NaN where unknown.
        wind: wind speed (km/h) per hour; NaN filled with the training mean.
        sun_kw: PV forecast/solcast per hour in kW (0 when absent).
        temp: outdoor temperature per hour; NaN filled with the training mean.
        ridge: regularisation strength.
        min_hours: minimum usable samples.

    Returns:
        The model dict ({"coef", "means", "sigma", "n", "r2", ...}), or None when there is too little data.
    """
    ts = np.asarray(ts, float)
    y = np.asarray(price, float)
    wind = np.asarray(wind, float) if wind is not None else np.full(len(ts), np.nan)
    sun = np.asarray(sun_kw, float) if sun_kw is not None else np.zeros(len(ts))
    temp = np.asarray(temp, float) if temp is not None else np.full(len(ts), np.nan)
    means = {"wind": float(np.nanmean(wind)) if np.isfinite(wind).any() else 10.0,
             "sun": float(np.nanmean(sun)) if np.isfinite(sun).any() else 0.0,
             "temp": float(np.nanmean(temp)) if np.isfinite(temp).any() else 8.0}
    wind = np.where(np.isfinite(wind), wind, means["wind"])
    sun = np.where(np.isfinite(sun), sun, 0.0)
    temp = np.where(np.isfinite(temp), temp, means["temp"])
    ok = np.isfinite(y)
    if int(ok.sum()) < min_hours:
        return None
    X = price_features(ts[ok], wind[ok], sun[ok], temp[ok])
    yy = y[ok]
    lam = ridge * np.eye(X.shape[1])
    lam[:48, :48] *= 0.1                               # hour profile: little shrinkage
    coef = np.linalg.solve(X.T @ X + lam, X.T @ yy)
    res = yy - X @ coef
    r2 = 1 - float(np.var(res)) / max(float(np.var(yy)), 1e-9)
    X0 = X[:, :48]
    c0 = np.linalg.solve(X0.T @ X0 + 0.1 * ridge * np.eye(48), X0.T @ yy)
    r2_hour = 1 - float(np.var(yy - X0 @ c0)) / max(float(np.var(yy)), 1e-9)
    return {"t": int(ts[-1]), "coef": [round(float(v), 5) for v in coef], "means": means,
            "sigma": round(float(np.std(res)), 4), "n": int(ok.sum()), "r2": round(r2, 3),
            "r2_hour_only": round(r2_hour, 3),
            "wind_eur_per_10kmh": round(float(coef[48] + 2 * coef[49] * means["wind"] / 10.0), 4),
            "sun_eur_per_kw": round(float(coef[50]), 4), "temp_eur_per_10k": round(float(coef[51]), 4),
            "y_mean": round(float(np.mean(yy)), 4)}


def wind_series(hourly_pts, daily_pts, grid):
    """Wind speed (km/h) per step from the hourly weather forecast, then the daily forecast; NaN beyond.

    hourly_pts/daily_pts: [(epoch_s, km/h)]. Daily values are spread over their 24 h (00:00-23:00),
    only for hours beyond the last hourly point.
    """
    pts = [(float(t), float(v)) for t, v in (hourly_pts or [])]
    last = max((p[0] for p in pts), default=None)
    for t, v in (daily_pts or []):
        try:
            day0 = datetime.fromtimestamp(float(t)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        except (TypeError, ValueError, OverflowError, OSError):
            continue
        for h in range(24):
            th = day0 + h * H
            if last is None or th > last:
                pts.append((th, float(v)))
    if not pts:
        return np.full(len(grid), np.nan)
    pts.sort()
    grid = np.asarray(grid, float)
    T = np.interp(grid, [p[0] for p in pts], [p[1] for p in pts])
    return np.where(grid > pts[-1][0] + H, np.nan, T)


def known_until(base_pts, market_until=None, flat_tail_h=6):
    """End of the published prices: the end of the market list when it matches ``base_pts``; otherwise, in
    the planner's forecast, a tail that stays exactly flat for ``flat_tail_h`` hours or more is a fill."""
    if market_until and base_pts and abs(base_pts[-1][0] + H - market_until) < 1:
        return market_until
    if not base_pts:
        return None
    ts = [p[0] for p in base_pts]
    vs = [p[1] for p in base_pts]
    last_change = ts[0]
    for i in range(1, len(vs)):
        if abs(vs[i] - vs[i - 1]) > 1e-9:
            last_change = ts[i]
    if ts[-1] - last_change >= flat_tail_h * H:
        return last_change + H
    return ts[-1] + H


def predict_price(model, ts, wind, sun_kw, temp):
    """(p50, sigma) per step from the fitted model, or (None, None) without a model. Sigma grows with lead."""
    if not model or not model.get("coef"):
        return None, None
    ts = np.asarray(ts, float)
    means = model["means"]
    wind = np.asarray(wind, float)
    wind = np.where(np.isfinite(wind), wind, means["wind"])
    sun = np.asarray(sun_kw, float) if sun_kw is not None else np.zeros(len(ts))
    temp = np.asarray(temp, float) if temp is not None else np.full(len(ts), means["temp"])
    temp = np.where(np.isfinite(temp), temp, means["temp"])
    X = price_features(ts + H / 2, wind, sun, temp)
    p50 = X @ np.asarray(model["coef"], float)
    lead_d = (ts - ts[0]) / 86400.0
    sigma = model["sigma"] * (1.0 + 0.08 * lead_d)
    return p50, sigma


def price_fill(grid, price, model=None, base_pts=None, market_until=None, flat_tail_h=6,
               wind=None, sun_kw=None, temp=None, known_mask=None):
    """Replace the price beyond the published day-ahead prices by the ridge prediction.

    Args:
        grid: interval starts (epoch s).
        price: price per step as the planner has it (known part + its own fill).
        model: fitted model (fit_price_model); without it the input comes back unchanged.
        base_pts: the planner's raw forecast points [(t, value)], to find where the published prices end.
        market_until: end of the published market prices, when a separate market entity exists.
        wind/sun_kw/temp: per-step exogenous inputs for the prediction (NaN -> training mean).
        known_mask: optional per-step mask restricting the published-price intervals.

    Returns:
        (price, p10, p90, known mask, known_until).
    """
    grid = np.asarray(grid, float)
    price = np.asarray(price, float).copy()
    ku = known_until(base_pts or [], market_until, flat_tail_h)
    known = grid < ku if ku else np.ones(len(grid), bool)
    if known_mask is not None:
        known &= np.asarray(known_mask, bool)
    p50, sigma = predict_price(model, grid, wind, sun_kw, temp)
    if p50 is None:
        return price, price.copy(), price.copy(), known, ku
    k_last = np.where(known)[0]
    off = 0.0
    if len(k_last):
        sel = k_last[-96:]
        off = float(np.clip(np.mean(price[sel] - p50[sel]), -0.15, 0.15))
    pred = p50 + off
    out = np.where(known, price, pred)
    p10 = np.where(known, price, pred - 1.28 * sigma)
    p90 = np.where(known, price, pred + 1.28 * sigma)
    return out, p10, p90, known, ku


def market_points(rows):
    """Published day-ahead prices [(epoch_s, EUR/kWh)] from a 'prices' attribute (list of [t, v] or
    dicts with start/timestamp + price), sorted; unparseable rows are skipped."""
    out = []
    for r in rows or []:
        try:
            if isinstance(r, (list, tuple)):
                t, v = r[0], r[1]
            else:
                t = r.get("start") or r.get("timestamp")
                v = r.get("price")
            t = _ts(t)
            v = float(v)
        except (TypeError, ValueError, AttributeError, IndexError):
            continue
        if t is not None and math.isfinite(v):
            out.append((t, v))
    return sorted(out)


def market_series(rows, grid):
    """Step-wise day-ahead market prices, their coverage mask and parsed points."""
    pts = market_points(rows)
    grid = np.asarray(grid, float)
    if not pts:
        return np.full(len(grid), np.nan), np.zeros(len(grid), bool), pts
    ts = np.asarray([p[0] for p in pts], float)
    vs = np.asarray([p[1] for p in pts], float)
    idx = np.searchsorted(ts, grid, side="right") - 1
    known = (idx >= 0) & (grid < ts[-1] + H)
    values = np.full(len(grid), np.nan)
    values[known] = vs[idx[known]]
    return values, known, pts


def _ts(s):
    """Epoch seconds of a number, datetime or ISO string, or None."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    if hasattr(s, "timestamp"):
        return s.timestamp()
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
