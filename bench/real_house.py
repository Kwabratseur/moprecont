"""The real house as the starting point of a simulation.

HeatMind publishes the last two days of a house and what it expects of the coming week. ``start_point`` turns that
into one document a simulation can go on from: the house with the model HeatMind learned of it, the weather, prices,
sun and household on a grid of quarters, the temperatures and setpoints of every room, and how HeatMind is set.
From there a simulated copy can live on from now ("what if"), or live the past days again with something changed.

Everything is read; nothing here can reach the real house. The document holds room names, so it stays in the data
folder of the app, readable for its user only.
"""
import hashlib
import json
import math
import time

import numpy as np

from bench import houses

SCHEMA, STEP, DAY = 1, 900, 96
AHEAD = 7                          # days the forecast reaches
TAIL = 2 * DAY                     # and what the plan at the end of it still wants to see


class StartError(ValueError):
    """What HeatMind published is not enough to start from."""


def number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def line(values, n):
    """A list of numbers and None as ``n`` floats, NaN where nothing is known."""
    out = np.full(n, np.nan)
    for i, v in enumerate((values or [])[:n]):
        v = number(v)
        if v is not None:
            out[i] = v
    return out


def fill(a, otherwise=None):
    """Gaps bridged with a straight line, the ends held; ``otherwise`` everywhere when nothing was measured."""
    known = np.flatnonzero(np.isfinite(a))
    if not len(known):
        return None if otherwise is None else np.full(len(a), float(otherwise))
    return np.interp(np.arange(len(a)), known, a[known])


def known(a):
    """Which part of a series was measured."""
    return 0.0 if a is None or not len(a) else float(np.isfinite(a).mean())


def hourly(values, t0, t):
    """An hourly series that begins at ``t0``, on the moments ``t``; NaN outside it."""
    a = line(values, len(values or []))
    out = np.full(len(t), np.nan)
    if len(a) and number(t0) is not None:
        at = np.floor((t - t0) / 3600.0 + 1e-6).astype(int)
        inside = (at >= 0) & (at < len(a))
        out[inside] = a[at[inside]]
    return out


def first_known(*series):
    out = series[0].copy()
    for s in series[1:]:
        out = np.where(np.isfinite(out), out, s)
    return out


def repeat_day(a, begin=0):
    """Fill what is unknown after the last known value with the same quarter of the days before it."""
    a = a.copy()
    for i in np.flatnonzero(~np.isfinite(a)):
        if i - DAY >= begin and np.isfinite(a[i - DAY]):
            a[i] = a[i - DAY]
    return a


def usual_day(a, quarter):
    """The mean per quarter of the day of what was measured, over the hour around it."""
    out = np.full(DAY, np.nan)
    for q in range(DAY):
        near = np.isin((quarter - q) % DAY, (DAY - 2, DAY - 1, 0, 1, 2)) & np.isfinite(a)
        if near.any():
            out[q] = a[near].mean()
    if not np.isfinite(out).any():
        return None
    return fill(np.tile(out, 3))[DAY:2 * DAY]


def quarters(t):
    """The quarter of the local day (0..95) of every moment."""
    return np.array([(lambda c: c.tm_hour * 4 + c.tm_min // 15)(time.localtime(float(s))) for s in t])


# ------------------------------------------------------------------ what HeatMind itself remembers: two days
def two_days(mpc, names):
    """The past of ``mpc.json`` on its grid of quarters: (t of every step, series, rooms)."""
    n, t0 = int(mpc.get("n_past") or 0), number(mpc.get("t_past0"))
    if n < 2 or t0 is None:
        raise StartError("HeatMind has not kept a past yet: try again in a day")
    past = mpc.get("past") or {}
    t = round(t0 / STEP) * STEP + STEP * np.arange(n, dtype=float)
    out = {"t_out": line(past.get("To"), n), "price": line(past.get("price"), n), "supply": line(past.get("sup"), n),
           "heat_pump": line(past.get("P"), n), "battery_soc": line(past.get("bat_soc"), n), "car_soc": line(past.get("ev_soc"), n)}
    hist = (mpc.get("energy") or {}).get("hist") or {}
    at = [int(round((v - t[0]) / STEP)) if number(v) is not None else -1 for v in hist.get("t") or []]

    def measured(key):
        a = np.full(n, np.nan)
        for i, v in zip(at, hist.get(key) or []):
            if 0 <= i < n and number(v) is not None:
                a[i] = float(v)
        return a
    out["base"], out["grid"], sun = measured("rest"), measured("grid"), measured("solar")
    out["pv"] = sun if known(sun) > .5 else line(past.get("pv"), n)
    water = line(past.get("dhw"), n) > .5                  # hot water is not simulated: its power counts, but warms no room
    out["water"] = np.where(water, np.nan_to_num(out["heat_pump"], nan=0.0), 0.0)
    out["heat_pump"] = np.where(water, np.nan, out["heat_pump"])
    rooms = {}
    for z in [*(mpc.get("zones") or []), *(mpc.get("uncontrolled") or [])]:
        name = names.get(z.get("id") or z.get("name"))
        if name:
            wish = line(z.get("sp_base_past"), n)
            rooms[name] = {"T": line(z.get("T"), n), "sp": line(z.get("sp"), n), "wish": first_known(wish, line(z.get("sp"), n))}
    return t, out, rooms


# ------------------------------------------------------------------ further back: the history of Home Assistant
LONGEST = 8                                      # days: a week, and half a day for the copy to settle


def wanted(model):
    """The sensors whose history makes the past longer: {what: [entity, attribute]}."""
    found = (model or {}).get("entities") or {}
    return {k: v for k, v in found.items() if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and (
        k in ("To", "P", "price", "sup", "outlet", "dhw", "bat_soc", "ev", "ev_soc") or k.endswith(("|T", "|sp"))
        or k.rstrip("0123456789") in ("grid_power", "grid_export", "pv_actual", "battery_actual"))}


def on_grid(rows, attribute, t, mean=False):
    """The value at every moment of ``t``, or its mean over the quarter that begins there."""
    out, points = np.full(len(t), np.nan), []
    for at, value in rows or []:
        if attribute:
            value = value.get(attribute) if isinstance(value, dict) else None
        points.append((float(at), np.nan if number(value) is None else float(value)))
    if not points:
        return out
    at, v = np.array(points).T
    if not mean:
        k = np.searchsorted(at, t + 1.0, side="right") - 1
        return np.where(k >= 0, v[np.clip(k, 0, None)], np.nan)
    edges = np.append(t, t[-1] + STEP)
    every = np.unique(np.concatenate([edges, at[(at > edges[0]) & (at < edges[-1])]]))
    k = np.searchsorted(at, every[:-1] + 1e-6, side="right") - 1
    held, width = np.where(k >= 0, v[np.clip(k, 0, None)], np.nan), np.diff(every)
    good, slot = np.isfinite(held), np.searchsorted(edges, every[:-1] + 1e-6, side="right") - 1
    total = np.bincount(slot[good], held[good] * width[good], minlength=len(t))
    spent = np.bincount(slot[good], width[good], minlength=len(t))
    return np.where(spent > STEP / 2, total / np.maximum(spent, 1e-9), np.nan)


def look_back(mpc, model, history):
    """The past of ``two_days`` with the history of Home Assistant before it."""
    names = houses.room_names(mpc)
    t2, seen, rooms = two_days(mpc, names)
    source = wanted(model)
    begins = [rows[0][0] for k, (e, _) in source.items() if k.endswith("|T") and (rows := history.get(e))]
    if not begins:
        return None
    n = int((t2[0] - max(min(begins), t2[-1] - LONGEST * DAY * STEP)) // STEP)
    if n < DAY // 4:                                                       # nothing worth having
        return None
    t = np.concatenate([t2[0] - STEP * np.arange(n, 0, -1), t2])
    get = lambda key, mean=False: on_grid(history.get(source[key][0]), source[key][1], t, mean) if key in source else np.full(len(t), np.nan)
    joined = lambda old, new: np.concatenate([old[:n], np.where(np.isfinite(new), new, old[n:])])

    def total(kind):
        parts = [get(k, True) for k in source if k.rstrip("0123456789") == kind]
        return np.sum(parts, axis=0) if parts else None
    hp, supply = get("P", True), first_known(get("sup"), get("outlet"))
    out = {"t_out": joined(get("To"), seen["t_out"]), "price": joined(get("price"), seen["price"]), "supply": joined(supply, seen["supply"]),
           "battery_soc": joined(get("bat_soc"), seen["battery_soc"]), "car_soc": joined(get("ev_soc"), seen["car_soc"])}
    water = np.nan_to_num(get("dhw")) > .5
    out["water"] = np.concatenate([np.where(water, np.nan_to_num(hp), 0.0)[:n], seen["water"]])
    out["heat_pump"] = np.concatenate([np.where(water, np.nan, hp)[:n], seen["heat_pump"]])
    grid, given, pv, battery = (total(k) for k in ("grid_power", "grid_export", "pv_actual", "battery_actual"))
    if grid is not None and given is not None:
        grid = grid - given
    empty = np.full(len(t), np.nan)
    out["grid"] = joined(empty if grid is None else grid, seen["grid"])
    out["pv"] = joined(empty if pv is None else np.abs(pv), seen["pv"])
    base = empty
    if grid is not None:
        # the household is what is left; which way the battery meter counts shows in the two days HeatMind worked it out itself
        left = grid + (0 if pv is None else np.abs(pv)) - np.nan_to_num(hp) - np.nan_to_num(get("ev", True))
        ways = [left] if battery is None else [left - battery, left + battery]
        both = np.isfinite(seen["base"]) & np.all([np.isfinite(w[n:]) for w in ways], axis=0)
        if both.sum() >= DAY // 2:
            miss, w = min(((float(np.abs(w[n:][both] - seen["base"][both]).mean()), i) for i, w in enumerate(ways)))
            if miss < max(100.0, .4 * float(np.abs(seen["base"][both]).mean())):
                base = np.clip(ways[w], 0, None)
    out["base"] = joined(base, seen["base"])
    longer = {}
    for z in [*(mpc.get("zones") or []), *(mpc.get("uncontrolled") or [])]:
        name = names.get(z.get("id") or z.get("name"))
        if name not in rooms:
            continue
        old, key = rooms[name], z.get("name")
        usual = usual_day(old["wish"], quarters(t2))                        # HeatMind keeps the wishes for two days only
        wish = np.full(len(t), np.nan) if usual is None else usual[quarters(t)]
        longer[name] = {"T": joined(get(f"{key}|T"), old["T"]), "sp": joined(get(f"{key}|sp"), old["sp"]), "wish": joined(wish, old["wish"])}
    return t, out, longer


def expected(mpc, t):
    """What HeatMind expects for the moments ``t``: weather, sun and prices, NaN beyond its forecast."""
    future, outlook = mpc.get("future") or {}, mpc.get("outlook") or {}
    battery = ((mpc.get("battery") or {}) if isinstance(mpc.get("battery"), dict) else {})
    plan, n = battery.get("plan") or {}, len(t)
    middle = lambda key: hourly((outlook.get(key) or {}).get("p50"), outlook.get("t0"), t)
    return {"t_out": first_known(line(future.get("To"), n), middle("T_o")),
            "pv": first_known(line(future.get("pv"), n), middle("pv")),
            # with a battery the plan's own price is what heat costs, so the prices of the battery plan come first
            "price": first_known(hourly(plan.get("buy_h"), battery.get("plan_t0"), t), middle("price"), line(future.get("price"), n)),
            "sell": hourly(plan.get("sell_h"), battery.get("plan_t0"), t),
            "supply": line(future.get("sup_base"), n)}


def selling(buy, buy_ahead, sell_ahead, now):
    """What delivering back paid in the past: HeatMind only publishes that ahead, so its relation to the buying price
    of the coming days is used. Returns (series, known)."""
    both = np.isfinite(buy_ahead) & np.isfinite(sell_ahead)
    if both.sum() < 8:
        return np.full(len(buy), .05 if number(now) is None else float(now)), False
    b, s = buy_ahead[both], sell_ahead[both]
    slope = float(np.clip(np.polyfit(b, s, 1)[0], 0, 1.2)) if b.std() > .01 else 0.0
    return s.mean() + slope * (buy - b.mean()), True


def start_point(mpc, states=None, model=None, name="My house", history=None):
    """The document to start from. ``history``: what Home Assistant remembers of the sensors in ``wanted``, for a
    past that reaches further back than the two days HeatMind keeps."""
    if not isinstance(mpc, dict) or number(mpc.get("t_now")) is None:
        raise StartError("HeatMind has not published a plan yet")
    if isinstance(model, dict) and (not isinstance(model.get("t"), (int, float)) or abs(model["t"] - mpc["t_now"]) > 6 * 3600):
        model = None                                                   # of an older HeatMind that is gone since
    house, notes = houses.from_heatmind(mpc, name, model)
    names = houses.room_names(mpc)
    t, seen, rooms = history and look_back(mpc, model, history) or two_days(mpc, names)
    now = len(t) - 1
    if known(np.concatenate([r["T"] for n, r in rooms.items() if any(h["name"] == n and h["heated"] for h in house["rooms"])] or [t * np.nan])) < .2 \
            or known(seen["t_out"]) < .2:
        raise StartError("HeatMind has not kept enough of the past yet: try again in a day")
    ahead = expected(mpc, t[-1] + STEP * np.arange(AHEAD * DAY + TAIL, dtype=float))
    all_t = np.concatenate([t[:-1], t[-1] + STEP * np.arange(AHEAD * DAY + TAIL, dtype=float)])
    quarter, m = quarters(all_t), len(all_t)

    def whole(key, otherwise=None):
        a = np.full(m, np.nan)
        a[:now + 1] = seen[key]
        if key in ahead:
            a[now + 1:] = ahead[key][1:]
            if not np.isfinite(a[now]):
                a[now] = ahead[key][0]
        return fill(repeat_day(a, begin=max(0, now - DAY)), otherwise)
    series = {"t_out": whole("t_out"), "price": whole("price"), "pv": np.clip(whole("pv", 0.0), 0, None)}
    if series["price"] is None:
        notes.append("price")
        series["price"] = np.full(m, .30)
    usual = usual_day(seen["base"], quarter[:now + 1])
    if known(seen["base"]) < .5 or usual is None:
        notes.append("use")
        base = np.full(m, house["use_kwh"] / 8.76)
    else:
        base = np.where(np.isfinite(a := np.pad(seen["base"], (0, m - now - 1), constant_values=np.nan)), a, usual[quarter])
    series["base"] = np.clip(base, 0, None)
    water = usual_day(seen["water"], quarter[:now + 1])
    series["water"] = np.concatenate([np.nan_to_num(seen["water"], nan=0.0), np.zeros(m - now - 1) if water is None else water[quarter[now + 1:]]])
    battery = mpc.get("battery") if isinstance(mpc.get("battery"), dict) else {}
    sell, sure = selling(series["price"], ahead["price"], ahead["sell"], battery.get("sell_now"))
    if not sure:
        notes.append("sell")
    sell[now + 1:] = np.where(np.isfinite(ahead["sell"][1:]), ahead["sell"][1:], sell[now + 1:])
    series["sell"] = sell
    supply = fill(seen["supply"])
    if supply is None:
        notes.append("supply")
    normal = fill(ahead["supply"])
    doc = {"schema": SCHEMA, "taken": int(mpc["t_now"]), "step_s": STEP, "t0": int(t[0]), "now": now, "house": house, "notes": sorted(set(notes)),
           "exact": bool(model), "version": (model or {}).get("version"),
           "series": {k: _short(v, 4 if k in ("price", "sell") else 1) for k, v in series.items()},
           "seen": {k: _short(seen[k], 1) for k in ("heat_pump", "grid", "battery_soc", "car_soc") if k in seen and known(seen[k])},
           "supply": None if supply is None else _short(supply, 1), "supply_normal": 35.0 if normal is None else round(float(normal[:DAY].mean()), 1),
           "rooms": {}, "mass": None, "controls": settings(states, model)}
    for r in house["rooms"]:
        got = rooms.get(r["name"]) or {"T": np.full(now + 1, np.nan), "sp": np.full(now + 1, np.nan), "wish": np.full(now + 1, np.nan)}
        one = {"T": _short(got["T"], 2)}
        if r["heated"]:
            wish = fill(got["wish"], r["wish"])
            one.update(sp=_short(fill(got["sp"], r["wish"]), 2), wish=_short(np.concatenate([wish, wish[(np.arange(now + 1, m) - now - 1) % min(DAY, now + 1) + max(0, now + 1 - DAY)]]), 2))
        doc["rooms"][r["name"]] = one
    if model and abs(model["t"] - mpc["t_now"]) < 1800:
        doc["mass"] = {str(int(f)): round(float(v), 2) for f, v in zip(model.get("floors") or [], (model.get("state") or {}).get("mass") or [])
                       if number(v) is not None} or None
    doc["soc"] = {k: v for k, v in {"battery": _last(seen.get("battery_soc")), "car": _last(seen.get("car_soc"))}.items() if v is not None}
    doc["id"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]
    return doc


def _last(a):
    a = np.asarray([] if a is None else a, float)
    good = a[np.isfinite(a)]
    return round(float(good[-1]), 1) if len(good) else None


def _short(a, digits):
    return [round(float(v), digits) if math.isfinite(v) else None for v in a]


# ------------------------------------------------------------------ how HeatMind is set
ONCE = {"number.mpc_heating_offset", "number.mpc_heating_bezoekers"}      # already in the wishes: not a second time


def settings(states, model):
    """{entity: value} of HeatMind's own settings that the simulated house has as well."""
    from bench.local_house import CONTROLS, CallError, apply_call
    found = {e: s.get("state") for e, s in (states or {}).items() if isinstance(s, dict)} or (model or {}).get("controls") or {}
    out = {}
    for entity, value in found.items():
        if entity not in CONTROLS or entity in ONCE or value in (None, "unknown", "unavailable"):
            continue
        kind, probe = entity.split(".")[0], {entity: list(CONTROLS[entity])}
        service, key = {"select": ("select_option", "option"), "number": ("set_value", "value"), "time": ("set_value", "time")}.get(kind, (f"turn_{value}", "_"))
        try:
            if apply_call(probe, kind, service, {"entity_id": entity, key: value}):
                out[entity] = probe[entity][0]
        except CallError:
            continue
    # the copy runs with HeatMind (its twin without), and the wishes it lives by are the ones after the correction for
    # what the air feels like and with somebody at home: neither may be taken off a second time
    out.update({"switch.mpc_heating_active": "on", "switch.mpc_heating_presence_override": "on", "number.mpc_heating_felt_weight": "0"})
    return out


def check(raw):
    """A stored document, or StartError."""
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise StartError("this starting point was made by another version")
    raw["house"] = houses.normalize(raw["house"])
    return raw
