"""Appliance learning mode and fan bands (port of AppDaemon mpc_appliances) — pure python + numpy.

Learns which room each electrical appliance (or window/door/switch) warms or cools.
Why: the model spreads the measured internal gains over the rooms with fixed shares. A desktop of a
few hundred watts lands in ONE room; an open window or an extraction hood cools one room. Once a
link is accepted, the engine moves that appliance's power out of the shared internal gains into the
room it heats (and a cooling switch becomes a negative heat input for its room).

Per appliance and room, on 5-minute samples (here: the recorder's 5-minute statistics, so there is
history from day one instead of a private log that first has to fill):

    excess(room) = T_room − mean(T of all rooms)       how warm the room runs against the house
    contrast     = mean(excess | appliance on) − mean(excess | off), Welch t-statistic,
                   night (23-07: no sun, little heating) first, day as fallback

A pair becomes a PROPOSAL when the room runs at least DELTA_K warmer or cooler with the appliance on,
|t| >= T_STAT, with enough on and off samples. The excess is zero-sum over the rooms, so per appliance
only the direction of its strongest room is proposed. Correlation is not attribution (a desk lamp
follows the sun too), so links are only used after the user accepts them.

Fan bands: the ventilation fan per band (default 20/35/50/75/100 %), per room the excess contrast
against the lowest band; a higher band can also warm a room, the sign per room is kept.

Commands (HA event ``mpc_corr``, same as AppDaemon): scan, accept, reject, reset (appliance, zone).
"""
import math
import re
import time as _time

import numpy as np

DELTA_K = 0.25          # K contrast threshold
T_STAT = 3.0            # Welch t threshold
MIN_ON = 40             # minimum 5-min samples with the appliance on (and off) before judging
MIN_W = 15.0            # appliances below this peak power (p95) are too small to warm a room
NIGHT = (23, 7)
STEP = 300
FAN_BANDS = (20, 35, 50, 75, 100)

# entity ids that are not an appliance in a room (the heating itself, energy flows, PV, meters, EV,
# planner/model templates); matched as substrings
EXCLUDE = ["radiator", "solis", "pv", "solar", "grid", "electricity_meter", "meter_rest", "meter_remainder",
           "heat_pump", "heatpump", "warmtepomp", "hf_", "forecast", "solcast", "_plan", "ev_", "charger",
           "laadpaal", "standby", "base_load", "load_power", "balance", "thermal", "internal_heat",
           "ventilation_loss", "infiltration_loss", "compress", "active_power_l", "_l1", "_l2", "_l3",
           "charging_power", "gain_", "loss_", "co2", "humidity", "battery", "total", "mpc_", "heatmind",
           "inverter", "boiler", "machine_power", "dsmr", "p1_", "power_consumption", "power_production",
           # switches that are part of the heating itself (zone valves, thermostat relays, inverted
           # heating switches): they follow the room temperature, they do not cause it
           "heating", "verwarming", "thermostat", "valve", "klep", "inverted", "tado", "mpc_heating"]
SWITCH_T = 6.0          # a switch needs stronger evidence: many switches follow the clock (lights, schedules)


def discover(states, exclude=(), known=()):
    """Candidate appliances from HA states: {name: (entity_id, kind)}.

    states: iterable of objects with entity_id, state and attributes. Power sensors (device_class
    power, unit W) are kind "power"; opening binary sensors (windows/doors) and switch.* are kind
    "switch" (1 = on/open). Configured entities (``known``) and the exclude patterns are skipped.
    """
    out = {}
    skip = list(EXCLUDE) + list(exclude or [])
    known = set(known or [])
    for st in states:
        eid = st.entity_id
        if eid in known or any(p in eid for p in skip):
            continue
        a = st.attributes or {}
        dc, unit = a.get("device_class"), a.get("unit_of_measurement")
        if eid.startswith("sensor.") and dc == "power" and unit in ("W", "w"):
            kind = "power"
        elif eid.startswith("binary_sensor.") and dc in ("opening", "window", "door"):
            kind = "switch"
        elif eid.startswith("switch."):
            kind = "switch"
        else:
            continue
        name = re.sub(r"[^a-z0-9]+", "_", (a.get("friendly_name") or eid.split(".", 1)[1]).lower()).strip("_")
        if name in out:
            name = re.sub(r"[^a-z0-9]+", "_", eid.split(".", 1)[1].lower())
        out[name] = (eid, kind)
    return out


def welch(a, b, min_n=MIN_ON):
    """(delta, t) of two samples; flat samples with a gap are certain (t = 999)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < min_n or len(b) < min_n:
        return float("nan"), float("nan")
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    delta = float(a.mean() - b.mean())
    if va + vb <= 0:
        return (delta, 999.0) if abs(delta) > 1e-9 else (float("nan"), float("nan"))
    return delta, float(delta / math.sqrt(va + vb))


def night_mask(grid):
    h = np.array([_time.localtime(float(t)).tm_hour for t in grid])
    return (h >= NIGHT[0]) | (h < NIGHT[1])


def scan(grid, powers, temps, kinds=None, night=None):
    """Per appliance and room the on/off contrast of the room-temperature excess.

    Args:
        grid: sample times (epoch s).
        powers: {name: array} (W, or 1/0 for a switch), NaN = unknown.
        temps: {room: array} (°C).
        kinds: {name: "power" | "switch"}.

    Returns:
        {"name:room": result dict}.
    """
    kinds = kinds or {}
    grid = np.asarray(grid, float)
    if not temps:
        return {}
    T = {z: np.asarray(v, float) for z, v in temps.items()}
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_t = np.nanmean(np.vstack(list(T.values())), axis=0)
    night = night_mask(grid) if night is None else night
    results = {}
    for name, arr in powers.items():
        power = np.asarray(arr, float)
        ok = np.isfinite(power)
        if ok.sum() < 4 * MIN_ON:
            continue
        kind = kinds.get(name, "power")
        if kind == "power":
            p95 = float(np.nanpercentile(power, 95))
            if p95 < MIN_W:
                continue
            on_all = ok & (power >= max(0.4 * p95, MIN_W))
            off_all = ok & (power <= max(0.15 * p95, 5.0))
        else:
            p95 = None
            on_all = ok & (power >= 0.5)
            off_all = ok & (power < 0.5)
        if on_all.sum() < MIN_ON or off_all.sum() < MIN_ON:
            continue
        for z, tz in T.items():
            ex = tz - mean_t
            pair_ok = ok & np.isfinite(ex)
            res = {"appliance": name, "zone": z, "kind": kind,
                   "p95_w": None if p95 is None else round(p95, 1),
                   "mean_w": round(float(np.nanmean(power)), 1),
                   "delta_k": None, "dir": None, "t": None, "window": None, "n_on": 0, "n_off": 0}
            for label, mask in (("nacht", night), ("dag", ~night)):
                on_m, off_m = pair_ok & on_all & mask, pair_ok & off_all & mask
                if on_m.sum() < MIN_ON or off_m.sum() < MIN_ON:
                    continue
                delta, t_stat = welch(ex[on_m], ex[off_m])
                if math.isfinite(delta):
                    res.update(delta_k=round(delta, 2), dir="warm" if delta >= 0 else "koel",
                               t=round(t_stat, 1), window=label, n_on=int(on_m.sum()), n_off=int(off_m.sum()))
                    break
            results[f"{name}:{z}"] = res
    return results


def fan_bands(grid, temps, fan, bands=FAN_BANDS, night=None):
    """Per room and fan band the excess contrast against the lowest band: {room: {band: {...}}}."""
    pct = np.asarray(fan, float)
    ok = np.isfinite(pct)
    if ok.sum() < 4 * MIN_ON or len(bands) < 2 or not temps:
        return {}
    grid = np.asarray(grid, float)
    night = night_mask(grid) if night is None else night
    T = {z: np.asarray(v, float) for z, v in temps.items()}
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_t = np.nanmean(np.vstack(list(T.values())), axis=0)
    bands = sorted(float(b) for b in bands)
    idx = np.abs(np.where(ok, pct, 0.0)[:, None] - np.asarray(bands)[None, :]).argmin(axis=1)
    idx[~ok] = -1
    out = {}
    for z, tz in T.items():
        ex = tz - mean_t
        zres = {}
        for bi in range(1, len(bands)):
            for label, mask in (("nacht", night), ("dag", ~night)):
                on_m = (idx == bi) & mask & np.isfinite(ex)
                off_m = (idx == 0) & mask & np.isfinite(ex)
                if on_m.sum() < MIN_ON or off_m.sum() < MIN_ON:
                    continue
                delta, t_stat = welch(ex[on_m], ex[off_m])
                if math.isfinite(delta):
                    b = bands[bi]
                    zres[str(int(b) if float(b).is_integer() else b)] = {
                        "delta_k": round(delta, 2), "t": round(t_stat, 1), "n": int(on_m.sum()), "window": label}
                    break
        if zres:
            out[z] = zres
    return out


def proposals(results, decisions):
    """Open proposals: qualifying pairs in the direction of each appliance's strongest room, not yet
    decided, strongest first."""
    qual = {}
    for res in results.values():
        if res.get("delta_k") is None:
            continue
        t_min = SWITCH_T if res.get("kind") == "switch" else T_STAT
        if abs(res["delta_k"]) >= DELTA_K and abs(res.get("t") or 0) >= t_min:
            qual.setdefault(res["appliance"], []).append(res)
    out = []
    for rs in qual.values():
        lead = max(rs, key=lambda r: (abs(r["delta_k"]), abs(r["t"] or 0)))
        warm = lead["delta_k"] >= 0
        for res in rs:
            if decisions.get(f"{res['appliance']}:{res['zone']}") in ("accepted", "rejected"):
                continue
            if (res["delta_k"] >= 0) == warm:
                out.append(res)
    out.sort(key=lambda r: -abs((r["delta_k"] or 0) * (r["t"] or 0)))
    return out


def decide(state, cmd, appliance=None, zone=None):
    """Apply an mpc_corr command to the learning state (decisions + metadata). Returns a text or None."""
    dec = state.setdefault("decisions", {})
    meta = state.setdefault("meta", {})
    key = f"{appliance}:{zone}"
    res = (state.get("results") or {}).get(key) or {}
    if cmd == "accept" and appliance and zone:
        dec[key] = "accepted"
        meta[key] = {k: res.get(k) for k in ("dir", "delta_k", "kind", "window", "mean_w", "p95_w")}
        meta[key]["entity"] = (state.get("appliances") or {}).get(appliance, [None])[0]
        richt = "koelt" if (res.get("dir") or "warm") == "koel" else "verwarmt"
        return f"Apparaat-koppeling geaccepteerd: {appliance} {richt} '{zone}'"
    if cmd == "reject" and appliance and zone:
        dec[key] = "rejected"
        return f"Apparaat-koppeling verworpen: {appliance} -> '{zone}'"
    if cmd == "reset" and key in dec:
        dec.pop(key, None)
        meta.pop(key, None)
        return f"Apparaat-koppeling hersteld naar voorstel: {appliance} -> '{zone}'"
    return None


def refresh_meta(state):
    """Keep the metadata of accepted links in step with the latest scan."""
    for key, verdict in (state.get("decisions") or {}).items():
        res = (state.get("results") or {}).get(key)
        if verdict != "accepted" or not res or res.get("delta_k") is None:
            continue
        m = state.setdefault("meta", {}).setdefault(key, {})
        m.update({k: res.get(k) for k in ("dir", "delta_k", "kind", "window", "mean_w", "p95_w")})


def links(state, get_state):
    """Accepted links, live: [{appliance, zone, kind, dir, delta_k, window, w, on, entity}].

    get_state(entity_id) -> state string or None."""
    out = []
    apps = state.get("appliances") or {}
    for key, verdict in sorted((state.get("decisions") or {}).items()):
        if verdict != "accepted":
            continue
        name, zone = key.split(":", 1)
        meta = (state.get("meta") or {}).get(key) or {}
        eid = (apps.get(name) or [meta.get("entity")])[0] or meta.get("entity")
        kind = meta.get("kind") or (apps.get(name) or [None, "power"])[1]
        w, on, thr = None, False, None
        st = get_state(eid) if eid else None
        if kind == "power":
            try:
                w = float(st)
                w = w if math.isfinite(w) else None
            except (TypeError, ValueError):
                w = None
            thr = max(0.2 * float(meta.get("p95_w") or MIN_W), 5.0)
            on = bool(w is not None and w >= thr)
        else:
            on = st in ("on", "open")
        out.append({"appliance": name, "zone": zone, "kind": kind, "dir": meta.get("dir"),
                    "delta_k": meta.get("delta_k"), "window": meta.get("window"), "entity": eid,
                    "w": None if w is None else round(w, 1), "on": on, "min_w": thr})
    return out


def warm_shares(links):
    """{index in links: share}: an appliance that warms several rooms gives its heat once, by how much it warms each."""
    by, out = {}, {}
    for i, ln in enumerate(links):
        if ln.get("kind") == "power" and ln.get("dir") != "koel":
            by.setdefault(ln.get("entity") or ln.get("appliance"), []).append((i, max(float(ln.get("delta_k") or 0.0), 0.0)))
    for rooms in by.values():
        total = sum(k for _i, k in rooms)
        out.update({i: k / total if total > 0 else 1.0 / len(rooms) for i, k in rooms})
    return out


def fit_links(links, names):
    """What the week dataset needs to know the heat of linked appliances: [{entity, room (name), share, min_w}]."""
    return [{"entity": links[i]["entity"], "room": names[links[i]["zone"]], "share": round(s, 3), "min_w": links[i].get("min_w") or 0.0}
            for i, s in sorted(warm_shares(links).items()) if links[i].get("entity") and names.get(links[i]["zone"])]


def zone_heat(links_now, room_ids, G_zone=None):
    """Per-room heat input (W) from the accepted links now, plus the electric power that moves out of
    the shared internal gains.

    A power appliance that warms a room puts its live wattage in that room (linked to several rooms: its share). A link that cools a room
    (fan, hood, open window) is a negative input: its learned contrast times the room's conductance to
    the rest of the house (G_zone, W/K), applied while it is on. Returns (Iz list, moved_w).
    """
    Iz = [0.0] * len(room_ids)
    moved = 0.0
    pos, share = {r: i for i, r in enumerate(room_ids)}, warm_shares(links_now)
    for k, ln in enumerate(links_now):
        i = pos.get(ln["zone"])
        if i is None or not ln.get("on"):
            continue
        if ln.get("kind") == "power" and ln.get("dir") != "koel" and ln.get("w") is not None:
            Iz[i] += float(ln["w"]) * share[k]
            moved += float(ln["w"]) * share[k]
        elif ln.get("dir") == "koel" and ln.get("delta_k") is not None and G_zone is not None:
            Iz[i] += float(ln["delta_k"]) * float(G_zone[i])      # delta_k < 0 -> negative watts
    return Iz, moved


def payload(state, links_now):
    """Attributes of sensor.mpc_appliance_correlations and sensor.mpc_appliance_links (AppDaemon shape)."""
    decisions = state.get("decisions") or {}
    results = state.get("results") or {}
    accepted = {k.split(":")[0]: k.split(":")[1] for k, v in decisions.items() if v == "accepted"}
    prop = proposals(results, decisions)
    n = int(state.get("n") or 0)
    info = state.get("info")
    corr_state = info or f"{len(prop)} voorstellen · {len(accepted)} geaccepteerd"
    corr = {"proposals": prop[:10], "accepted": accepted, "checked": len(results),
            "n_hist": state.get("n_hist") or [], "n": n, "last_scan": state.get("t"),
            "appliances": len(state.get("appliances") or {}),
            "how_to": "event mpc_corr: {cmd: accept|reject|scan|reset, appliance, zone}"}
    lk_state = (f"{len(links_now)} koppeling" if len(links_now) == 1 else f"{len(links_now)} koppelingen") \
        if links_now else "geen koppelingen"
    lk = {"links": links_now, "fan_bands": state.get("fan_bands") or {},
          "how_to": "accepteer/verwerp via event mpc_corr; dagelijkse scan om 04:00"}
    return corr_state, corr, lk_state, lk
