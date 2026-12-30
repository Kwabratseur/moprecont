"""8-day measured dataset of the HACS integration (the AppDaemon ``self.week``).

Built from recorder rows on the 15-min grid and kept in memory by the engine (refreshed every
few hours). It feeds:
  - the 7-day outlook: last week's internal gains, ventilation and tap-water electricity at the
    same time of the week (week_profile);
  - the 48 h past ring after a restart or on a fresh install (backfill_series), so the dashboard
    has history right away instead of a stub.

Pure python + numpy: the engine fetches rows (history.async_fetch_rows) and passes them in.
"""
import numpy as np

from . import series as hist
from . import sources as src_mod

DT = 900
WEEK_S = 7 * 86400
MAX_AGE = 2 * 3600
SLOW_MAX_AGE = 6 * 3600     # climate entities only report on change: hold their last row longer


def _f(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _as_list(v):
    if not v:
        return []
    return [v] if isinstance(v, str) else [e for e in v if e]


def _valve_map(r):
    """Climate row -> 1 while the zone calls for heat, 0 while it does not, NaN when the thermostat does not
    say (no hvac_action): fitdata.build then works it out from the room and its setpoint."""
    if r[1] in (None, "unavailable", "unknown"):
        return np.nan
    v = src_mod.calls_for_heat(r[2], r[1])
    return np.nan if v is None else v


def _on_map(r):
    """Master thermostat row -> 1 while it releases the heat pump. A climate entity reports that in
    hvac_action; a switch in its state."""
    if r[1] in (None, "unavailable", "unknown"):
        return np.nan
    act = (r[2] or {}).get("hvac_action")
    if act is not None:
        return 1.0 if act == "heating" else 0.0
    return 1.0 if r[1] == "on" else 0.0


def _burn_map(r):
    """Burner or flame signal -> 1 while it burns: on/off, a thermostat's hvac_action, or a number above 0."""
    n = _f(r[1])
    return _on_map(r) if np.isnan(n) else 1.0 if n > 0 else 0.0


def week_spec(cfg, house):
    """[(key, entity, mapper)] for every series the dataset holds. mapper(row) -> float.

    Rows are (epoch, state, attributes). Keys match the AppDaemon dataset where one exists.
    """
    st = lambda r: _f(r[1])
    attr = lambda a: (lambda r: _f((r[2] or {}).get(a)))
    ex = cfg.get("extras") or {}
    fan = ex.get("fan") or {}
    bl = ex.get("blinds") or {}
    boiler = ex.get("boiler") or cfg.get("boiler") or {}
    ev = ex.get("ev") or {}
    meter, unit = cfg.get("source_meter"), lambda e: src_mod.unit_of(cfg, e)
    electric = not src_mod.burns(cfg)
    spec = [("T_o", cfg.get("t_out"), st),
            ("P", cfg.get("hp_power") or (meter if electric else None),
             lambda r: src_mod.watts(_f(r[1]), unit(cfg.get("hp_power")))),
            # gas or heat going into the house: a counter or a rate, turned into W by build_week
            ("F", None if electric else meter, st),
            ("level", cfg.get("source_level"), st), ("burn", cfg.get("source_on"), _burn_map),
            ("price", cfg.get("price"), st), ("outlet", cfg.get("hp_outlet"), st),
            ("sup_sp", cfg.get("supply_setpoint"), st),
            ("Qhp", cfg.get("hp_capacity_kw"), lambda r: src_mod.watts(_f(r[1]), unit(cfg.get("hp_capacity_kw")), 1000.0)),
            ("dhw", cfg.get("dhw"), lambda r: 1.0 if r[1] == "on" else (0.0 if r[1] == "off" else _f(r[1]))),
            ("Qv", cfg.get("ventilation"), st), ("S", cfg.get("solar_gain"), st),
            ("bat_soc", cfg.get("battery_soc"), st),
            ("master", cfg.get("master"), attr("temperature")),
            ("fan", fan.get("entity"), lambda r: 0.0 if r[1] == "off" else _f((r[2] or {}).get("percentage"))),
            ("co2", fan.get("co2") or next(iter(_as_list(fan.get("co2_guard"))), None), st),
            ("blind", bl.get("entity"), attr("current_position")),
            ("tank", boiler.get("tank") or cfg.get("dhw_tank"), st), ("tank_sp", boiler.get("entity"), st),
            ("rh_shower", next((r.get("humidity") for r in cfg.get("rooms") or [] if r.get("shower")), None), st),
            ("ev", ev.get("power") or ev.get("entity") or ev.get("plan"), st), ("ev_soc", ev.get("soc"), st),
            # fit dataset (fitdata.py): compressor, PV now, master thermostat state
            ("comp", cfg.get("hp_compressor"), st), ("T_o_fb", cfg.get("t_out_fallback"), st),
            ("T_att", next(iter(_as_list(cfg.get("t_attic") or (cfg.get("house") or {}).get("attic"))), None), st), ("solcast", cfg.get("solcast_now"), st),
            ("master_T", cfg.get("master"), attr("current_temperature")),
            ("master_on", cfg.get("master"), _on_map)]
    for i, e in enumerate(_as_list(cfg.get("internal_gains"))):
        spec.append((f"I#{i}", e, lambda r, e=e: _f(src_mod.appliance_w(_f(r[1]), unit(e)))))
    for i, ln in enumerate(house.get("appliance_links") or []):
        spec.append((f"A#{i}", ln["entity"], st))
    for z in house.get("zones", []):
        if z.get("climate"):
            spec.append((f"{z['name']}|T", z["climate"], attr("current_temperature")))
            spec.append((f"{z['name']}|sp", z["climate"],
                         lambda r: 15.0 if r[1] == "off" else _f((r[2] or {}).get("temperature"))))
            spec.append((f"{z['name']}|valve", z["climate"], _valve_map))
    for u in house.get("uncontrolled", []):
        if u.get("sensor"):
            spec.append((f"{u['name']}|T", u["sensor"], st))
    srcs = cfg.get("temp_sources") or (cfg.get("extras") or {}).get("temp_sources") or {}
    for r in house.get("rooms", []):
        wall = (srcs.get(r["id"]) or srcs.get(r["name"]) or {}).get("wall")
        if wall:
            spec.append((f"{r['name']}|box", wall[0], st))
    return [(k, e, m) for k, e, m in spec if e]


TEMP_KEYS = ("T_o", "T_att", "outlet", "tank", "tank_sp", "sup_sp", "buffer")
TEMP_RANGE = (-50.0, 110.0)      # °C: anything outside is a sensor glitch, not weather or water
POWER_MAX = 1e5                  # W


def _plausible_rows(key, rows, mapper):
    """Drop recorder rows whose value cannot be real (a Tuya outlet read -1.8e8 °C once). Dropping the
    row, not NaN-ing it, keeps the previous good value held instead of carrying the glitch."""
    def ok(r):
        try:
            v = mapper(r) if mapper else float(r[1])
        except (TypeError, ValueError):
            return True                       # non-numeric states are handled by the mapper itself
        if v is None or v != v:
            return True
        if key in TEMP_KEYS or key.endswith("|T") or key.endswith("|box"):
            return TEMP_RANGE[0] <= v <= TEMP_RANGE[1]
        return abs(v) <= POWER_MAX * 10       # generic: only absurd magnitudes
    return [r for r in rows if ok(r)]


def build_week(rows_by_entity, cfg, house, end, days=8):
    """Recorder rows -> {"grid", key: array, ...}. Missing series are absent (not NaN-filled)."""
    grid = hist.fit_grid(end, days)
    out = {"grid": grid}
    for key, ent, mapper in week_spec(cfg, house):
        rows = rows_by_entity.get(ent)
        if not rows:
            continue
        # climate entities and power meters only report on change: an idle heat pump can sit at the
        # same standby watts for hours, and a 2 h hold turned whole nights into gaps
        slow = "|" in key or key.startswith("master") or key in ("P", "Qhp", "F", "level", "burn")
        if ent == cfg.get("source_meter") and key in ("F", "P"):
            what, per = src_mod.meter_kind(cfg, src_mod.unit_of(cfg, ent))
            if what is None:
                continue
            if what == "total":
                arr = src_mod.counter_power([(r[0], _f(r[1])) for r in rows], grid) * per * 1000.0
                if np.isfinite(arr).any():
                    out[key] = np.where((arr >= 0) & (arr < POWER_MAX), arr, np.nan)
                continue
            mapper = lambda r, per=per: _f(r[1]) * per
        rows = _plausible_rows(key, rows, mapper)
        arr = hist.series_from_rows(rows, grid, mapper=mapper, max_age=SLOW_MAX_AGE if slow else MAX_AGE)
        if np.isfinite(arr).any():
            out[key] = arr
    # thermostats that never say whether they ask for heat: how far they are open follows from the room and its
    # setpoint. One that does say it keeps its own word, also where it was silent for a while
    for z in house.get("zones", []):
        key = f"{z['name']}|valve"
        T, sp = out.get(f"{z['name']}|T"), out.get(f"{z['name']}|sp")
        told = out.get(key)
        if T is not None and sp is not None and (told is None or np.isfinite(told).mean() < 0.5):
            guess = src_mod.demand(T, sp)
            out[key] = guess if told is None else np.where(np.isfinite(told), told, guess)
    # internal gains: the sum of the configured sensors
    parts = [out.pop(k) for k in [k for k in out if k.startswith("I#")]]
    if parts:
        out["I"] = np.nansum(np.vstack(parts), axis=0)
        out["I"][np.all(np.isnan(np.vstack(parts)), axis=0)] = np.nan
    # appliances linked to a room: their heat there, while they are on
    for i, ln in enumerate(house.get("appliance_links") or []):
        w = out.pop(f"A#{i}", None)
        if w is not None:
            w = np.nan_to_num(w)
            key = f"Iz|{ln['room']}"
            out[key] = out.get(key, 0.0) + np.where(w >= ln["min_w"], np.maximum(w, 0.0), 0.0) * ln["share"]
    # 'sup' = the supply setpoint read back, the measured outlet where there is none
    if "sup_sp" in out or "outlet" in out:
        sp = out.get("sup_sp", np.full(len(grid), np.nan))
        out["sup"] = np.where(np.isnan(sp), out.get("outlet", np.full(len(grid), np.nan)), sp)
    # measured COP where the heat pump runs (thermal / electric)
    if "Qhp" in out and "P" in out:
        with np.errstate(all="ignore"):
            cop = out["Qhp"] / out["P"]
        out["cop"] = np.where((out["P"] > 150) & (cop > 0.8) & (cop < 9), cop, np.nan)
    # heat the source gave, where that does not need a fitted COP
    for m in src_mod.methods(cfg):
        if m in ("electric", "nominal"):
            break
        if src_mod.READS[m] in out:
            out["Qh"] = src_mod.heat_w(m, cfg, out)
            break
    # tap-water electricity: heat-pump power while it is loading the boiler
    # (boiler-temperature rise / outlet above the supply setpoint first, the binary signal as fallback:
    # the heat pump's own "producing hot water" flag is often unavailable or late)
    if "P" in out:
        from . import fitdata as _fd
        frac = _fd.dhw_series(out, cfg, len(grid))
        out["dhw_frac"] = frac
        out["dhw_P"] = np.nan_to_num(out["P"]) * frac
    elif "F" in out:
        from . import fitdata as _fd
        out["dhw_frac"] = _fd.dhw_series(out, cfg, len(grid))
    return out


def week_at(week, key, t):
    """Dataset value at time t (nearest grid point), NaN outside the window or without the series."""
    if not week or key not in week:
        return np.nan
    g = week["grid"]
    i = int(round((t - g[0]) / DT))
    if i < 0 or i >= len(g):
        return np.nan
    return float(week[key][i])


def week_profile(week, key, grid, default):
    """Last week's value at the same time of the week for every step; the week median where
    unknown; ``default`` without the series (AppDaemon OutlookMixin.week_profile)."""
    grid = np.asarray(grid, float)
    if not week or key not in week or not np.isfinite(week[key]).any():
        return np.full(len(grid), float(default))
    g = week["grid"]
    v = week[key]
    out = np.full(len(grid), np.nan)
    for lag in (WEEK_S, 2 * WEEK_S):            # a 7-day outlook reaches back up to 2 weeks for its last days
        idx = np.round((grid - lag - g[0]) / DT).astype(int)
        ok = np.isnan(out) & (idx >= 0) & (idx < len(g))
        out[ok] = v[idx[ok]]
    med = float(np.nanmedian(v))
    return np.where(np.isnan(out), med, out)


RING_KEYS = ("T_o:To", "P", "price", "sup", "fan", "blind", "tank", "tank_sp", "bat_soc",
             "master", "co2", "Qv", "ev", "ev_soc", "dhw", "cop", "F", "Qh")


def backfill_series(week, now, hours=48):
    """Ring-shaped {key: [(t, v)]} of the last ``hours`` of the dataset (for ring.merge_backfill)."""
    if not week:
        return {}
    g = week["grid"]
    sel = (g >= now - hours * 3600) & (g <= now)
    out = {}
    pairs = [k.split(":") if ":" in k else (k, k) for k in RING_KEYS]
    pairs += [(k, k) for k in week if "|" in k and not k.endswith("|valve")]
    for src, dst in pairs:
        if src not in week:
            continue
        v = week[src][sel]
        out[dst] = [(int(t), float(x)) for t, x in zip(g[sel], v) if np.isfinite(x)]
    return out
