"""Where the electricity goes (moprecont 1.12).

Every cycle the engine measures the grid (+ = import), own solar, the battery (+ = charging), the
car and the heat pump; the rest of the house follows from the balance:

    house = grid - battery + solar
    rest  = house - heat pump - car

``links`` splits one moment into flows from a source (grid, solar, battery) to a use (rest of the
house, heat pump, car, battery, export). The meter only sees net power, so each source feeds every
use in proportion: a fair split, not a wiring diagram. ``record`` adds the moment to

- ``today``: kWh per link since midnight (the Sankey on the dashboard);
- ``hist``: 15-minute averages of every flow over 48 h, with what the battery plan asked for and
  the charge the plan expected (planned against what happened).
"""
import time

from .ring import value_at

SRC = ("grid", "solar", "battery")
USE = ("rest", "heat_pump", "car", "battery", "export")
HIST_KEYS = ("grid", "solar", "battery", "car", "heat_pump", "rest", "house",
             "plan_w", "soc", "soc_plan", "floor")
BUCKET_S = 900
KEEP_S = 48 * 3600
MAX_GAP_S = 900          # a longer gap between cycles is not integrated (restart, outage of HA)


def flows(grid_w, battery_w=0.0, solar_w=0.0, hp_w=0.0, car_w=0.0):
    """The flows of one moment (W). None without a grid meter."""
    if grid_w is None:
        return None
    g, b, s = float(grid_w), float(battery_w or 0.0), max(0.0, float(solar_w or 0.0))
    house = max(0.0, g - b + s)
    hp, car = max(0.0, float(hp_w or 0.0)), max(0.0, float(car_w or 0.0))
    # a heat pump or car meter that reads more than the whole house (lag between meters) is scaled
    if hp + car > house and hp + car > 0:
        k = house / (hp + car)
        hp, car = hp * k, car * k
    return {"grid": g, "solar": s, "battery": b, "house": house, "heat_pump": hp, "car": car,
            "rest": max(0.0, house - hp - car)}


def links(f):
    """{"source>use": W}: every source feeds every use in proportion to its share."""
    if not f:
        return {}
    src = {"grid": max(0.0, f["grid"]), "solar": f["solar"], "battery": max(0.0, -f["battery"])}
    use = {"rest": f["rest"], "heat_pump": f["heat_pump"], "car": f["car"],
           "battery": max(0.0, f["battery"]), "export": max(0.0, -f["grid"])}
    tot_s, tot_u = sum(src.values()), sum(use.values())
    if tot_s <= 0 or tot_u <= 0:
        return {}
    out = {}
    for s, ws in src.items():
        for u, wu in use.items():
            # net meters: import and export (or charge and discharge) never happen at once
            if ws > 0 and wu > 0:
                out[f"{s}>{u}"] = ws * wu / tot_u
    return out


def record(track, f, extra=None, now=None):
    """Add one moment to ``track`` (kept across restarts by the host). ``extra``: plan_w, soc,
    soc_plan, floor (any may be None)."""
    if f is None:
        return
    now = time.time() if now is None else float(now)
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    td = track.get("today") or {}
    if td.get("date") != day:
        td = {"date": day, "kwh": {}, "t": now}
    last = track.get("last") or {}
    dt = now - float(last.get("t") or now)
    if 0 < dt <= MAX_GAP_S and last.get("links"):
        for key, w in last["links"].items():     # the previous moment held until now
            td["kwh"][key] = td["kwh"].get(key, 0.0) + w * dt / 3.6e6
    lk = links(f)
    track["last"] = {"t": now, "links": lk}
    track["today"] = td
    # 15-minute averages
    h = track.setdefault("hist", {"t": [], **{k: [] for k in HIST_KEYS}})
    for k in HIST_KEYS:
        h.setdefault(k, [])
    vals = dict(f, **(extra or {}))
    b0 = int(now // BUCKET_S * BUCKET_S)
    acc = track.get("acc")
    if acc and acc.get("t") != b0:
        _close(h, acc)
        acc = None
    if acc is None:
        acc = {"t": b0, "n": {}, "sum": {}}
    for k in HIST_KEYS:
        v = vals.get(k)
        if v is None:
            continue
        acc["sum"][k] = acc["sum"].get(k, 0.0) + float(v)
        acc["n"][k] = acc["n"].get(k, 0) + 1
    track["acc"] = acc
    cut = now - KEEP_S
    while h["t"] and h["t"][0] < cut:
        for k in ["t", *HIST_KEYS]:
            if h[k]:
                h[k].pop(0)


def _close(h, acc):
    h["t"].append(int(acc["t"]))
    for k in HIST_KEYS:
        n = acc["n"].get(k)
        v = acc["sum"][k] / n if n else None
        h[k].append(None if v is None else round(v, 1) if k in ("soc", "soc_plan", "floor") else round(v))


def block(track):
    """What the dashboard shows: the flows now (W), today's kWh per link and the 48 h history (the
    running quarter included)."""
    tr = track or {}
    last = tr.get("last") or {}
    h = tr.get("hist") or {}
    hist = {k: list(h.get(k) or []) for k in ["t", *HIST_KEYS]}
    acc = tr.get("acc")
    if acc:
        _close(hist, acc)
    today = tr.get("today") or {}
    return {"now": {k: round(v) for k, v in (last.get("links") or {}).items()},
            "flows": {k: (None if v is None else round(v)) for k, v in (tr.get("flows") or {}).items()},
            "today": {"date": today.get("date"),
                      "kwh": {k: round(v, 3) for k, v in (today.get("kwh") or {}).items()}},
            "hist": hist}


def keep_schedule(sched, soc_pct, now):
    """The first 12 h of the battery schedule (engine cmd.schedule: t, dt, p, soc at the end of each
    step, floor), with the charge at its start; kept until the next cycle to compare with."""
    if not sched or not sched.get("t") or soc_pct is None:
        return None
    n = 0
    t = list(sched["t"])
    while n < len(t) and t[n] < now + 12 * 3600:
        n += 1
    return {"t0": float(now), "soc0": float(soc_pct), "t": t[:n], "dt": list(sched.get("dt") or [])[:n],
            "soc": list(sched.get("soc") or [])[:n], "floor": list(sched.get("floor") or [])[:n]}


def expected_soc(kept, now):
    """(charge %, floor %) the kept schedule expected at ``now`` (linear within a step); None when
    nothing is kept or ``now`` is outside it."""
    if not kept or not kept.get("t"):
        return None
    prev = kept["soc0"]
    for i, ti in enumerate(kept["t"]):
        dt = float(kept["dt"][i]) if i < len(kept["dt"]) else 900.0
        end = kept["soc"][i] if i < len(kept["soc"]) else prev
        if ti <= now < ti + dt:
            x = (now - ti) / dt if dt > 0 else 1.0
            fl = kept["floor"][i] if i < len(kept["floor"]) else None
            return prev + (end - prev) * x, fl
        prev = end
    return None


# ------------------------------------------------------------------ what the electricity cost
BUYERS = ("heat_pump", "car", "rest")


def bought(hist, prices, now, hours=24, cap_kwh=0.0, eta=0.95):
    """What each use paid for its electricity over the last ``hours``, against the average price (1.36).

    ``hist``: the quarters of ``block``; ``prices``: [[t, price], ...]. Electricity straight from the grid costs the price of
    its own quarter. Electricity from the battery costs what was paid when it was charged, losses included: the battery is
    followed from the start of the history, and what was in it then counts at the average price. Own solar power is not
    bought: it is left out of the price and told apart.

    Returns {hours, price, uses: {use: {kwh, bought_kwh, solar_kwh, battery_kwh, paid, ratio, moment}}} with ``total`` for the
    three together, or None without enough data. ``ratio``: paid per bought kWh / average price. ``moment``: the same as if
    there were no battery and no solar power, so only when it ran.
    """
    h, t = hist or {}, (hist or {}).get("t") or []
    known = [float(p) for ts, p in prices or [] if p is not None and now - hours * 3600 <= ts <= now]
    if not t or len(known) < 8:
        return None
    avg = sum(known) / len(known)
    if avg <= 0.001:                               # (almost) free or negative on average: a ratio says nothing
        return None
    eta = min(1.0, max(0.5, float(eta or 0.95)))
    at = lambda key, i: float((h.get(key) or [])[i] or 0.0) if i < len(h.get(key) or []) else 0.0
    soc = next((v for v in h.get("soc") or [] if v is not None), None)
    grid = float(cap_kwh or 0.0) * float(soc or 0.0) / 100.0      # kWh in the battery that were bought, what they cost, and from the sun
    sun, eur = 0.0, grid * avg
    uses = {u: dict.fromkeys(("kwh", "bought_kwh", "solar_kwh", "battery_kwh", "eur", "moment_eur"), 0.0) for u in BUYERS}
    n = 0
    for i, ts in enumerate(t):
        price = value_at(prices, ts + BUCKET_S / 2, tol=3600)
        if (h.get("grid") or [None] * len(t))[i] is None or price is None:
            continue
        f = {k: at(k, i) for k in ("grid", "solar", "battery", "house", "heat_pump", "car", "rest")}
        kwh = {k: w * BUCKET_S / 3.6e6 for k, w in links(f).items()}
        out = sum(v for k, v in kwh.items() if k.startswith("battery>"))
        held = grid + sun
        share = grid / held if held > 1e-6 else 1.0                # of what leaves the battery: bought
        each = eur / grid / eta if grid > 1e-6 else avg            # one bought kWh out of the battery
        if ts >= now - hours * 3600:
            n += 1
            for u, x in uses.items():
                g, s, b = (kwh.get(f"{src}>{u}", 0.0) for src in SRC)
                x["kwh"] += g + s + b
                x["solar_kwh"] += s + b * (1.0 - share)
                x["battery_kwh"] += b
                x["bought_kwh"] += g + b * share
                x["eur"] += g * price + b * share * each
                x["moment_eur"] += (g + s + b) * price
        take = min(held, out / eta)
        if held > 1e-6:
            left = 1.0 - take / held
            grid, sun, eur = grid * left, sun * left, eur * left
        g_in = kwh.get("grid>battery", 0.0)
        grid, sun, eur = grid + g_in * eta, sun + kwh.get("solar>battery", 0.0) * eta, eur + g_in * price
        if cap_kwh and grid + sun > cap_kwh:                       # it never holds more than fits: the meters drift
            k = cap_kwh / (grid + sun)
            grid, sun, eur = grid * k, sun * k, eur * k
    if n < 8:
        return None
    uses["total"] = {k: sum(uses[u][k] for u in BUYERS) for k in uses["rest"]}
    told = {}
    for u, x in uses.items():
        if x["kwh"] < 0.05:
            continue
        paid = x["eur"] / x["bought_kwh"] if x["bought_kwh"] >= 0.05 else None
        told[u] = {**{k: round(x[k], 2) for k in ("kwh", "bought_kwh", "solar_kwh", "battery_kwh")},
                   "paid": None if paid is None else round(paid, 4), "ratio": None if paid is None else round(paid / avg, 3),
                   "moment": round(x["moment_eur"] / x["kwh"] / avg, 3)}
    return {"hours": round(n * BUCKET_S / 3600, 1), "price": round(avg, 4), "uses": told} if "total" in told else None
