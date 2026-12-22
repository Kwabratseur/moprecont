"""Pure-python conversion between the config-entry data (wizard rooms) and the house
description formats used by the AppDaemon side:

- ``build_house(data)``   -> the dict ``house_discovery.load_house()`` returns
  (rooms for ``mpc_core.configure``, zones, uncontrolled, attic_sensors, notes)
- ``to_house_yaml(data)`` -> a huis.yaml-compatible dict for ``house_render``
  (the generated house picture / cross-section)

No Home Assistant imports on purpose: the offline tests load this file directly.
"""
import re

from .const import EMITTER_TYPE_OPTIONS

ROOM_PRIORS = ("envelope", "solar", "internal", "emitter", "oppervlak_m2")


def slug(name):
    """Room id from a display name: lowercase, non-alphanumerics become underscores."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_") or "room"


FALLBACK_MULTI = ("t_out_fallback", "price_fallback")
_SNAP = {}     # latest states snapshot (entity_id -> State), set by the coordinator on the event loop


def set_snapshot(snap):
    """Remember the latest states snapshot for first_available() (thread-safe dict reads)."""
    global _SNAP
    _SNAP = snap or {}


def first_available(entities):
    """First entity of a list with a usable state; the first one when none is (or nothing is known).
    A fallback field may hold several sensors: the first that works is used."""
    ents = [e for e in entities if isinstance(e, str) and e]
    for e in ents:
        st = _SNAP.get(e)
        if st is not None and getattr(st, "state", None) not in ("unavailable", "unknown", ""):
            return e
    return ents[0] if ents else None


def effective_config(entry):
    """entry.data merged with entry.options (options win).

    The options flow edits rooms/house/sensors without re-running the wizard; upgrades
    only re-ask when the entry version changes (async_migrate_entry), never on a plain
    HACS update of the code.
    """
    cfg = {**(entry.data or {}), **(entry.options or {})}
    # settings without their own form yet can live in the options' extras JSON (price_model,
    # temp_sources, weights, gate thresholds, ...): an extras key fills a missing top-level key
    ex = cfg.get("extras") if isinstance(cfg.get("extras"), dict) else {}
    for k in ("price_model", "temp_sources", "weights", "appliances", "appliance_exclude", "supply_limits",
              "h_reference", "master_offset", "master_max_writes", "gate_on_w", "gate_off_w", "gate_warm_k",
              "gate_hot_k", "gate_cold_k", "gate_sun_w", "base_load_w", "export_price", "heat_nominal_w",
              "dhw_threshold", "dhw_outlet_k", "fit_time"):
        if k in ex and cfg.get(k) in (None, "", [], {}):
            cfg[k] = ex[k]
    for k in FALLBACK_MULTI:
        v = cfg.get(k)
        if isinstance(v, (list, tuple)):
            cfg[k] = first_available(v)

    return cfg


def build_house(data):
    """Config-entry data -> house dict in the shape house_discovery.load_house() returns.

    Controlled rooms come first (they are the engine zones), then uncontrolled rooms.
    """
    rooms_in = data.get("rooms") or []
    ids = {slug(r.get("name") or r.get("id")) for r in rooms_in}
    rooms, zones, uncontrolled = [], [], []
    for r in rooms_in:
        rid = slug(r.get("name") or r.get("id"))
        ctrl = bool(r.get("controlled", True))
        room = {"id": rid, "name": r.get("name") or rid, "floor": int(r.get("floor") or 0),
                "controlled": ctrl,
                "neighbours": [slug(n) for n in (r.get("neighbours") or []) if slug(n) in ids and slug(n) != rid]}
        for k in ROOM_PRIORS:
            if r.get(k) is not None:
                room[k] = float(r[k])
        ets = [str(t) for t in (r.get("emitter_types") or []) if str(t) in EMITTER_TYPE_OPTIONS]
        if ets:
            room["emitter_types"] = ets             # per-room emitter tickboxes -> configure() slab split
        elif r.get("emitter_type"):
            room["emitter_types"] = [str(r["emitter_type"])]
        if r.get("shower"):
            room["shower"] = True                   # hot water drawn here warms the room (shower)
        if r.get("plant") or (data.get("plant_room") and slug(data["plant_room"]) == rid):
            room["plant"] = True                    # tank / buffer stand here: their standing loss warms it
        if ctrl:
            room["climate"] = r.get("climate")
            zone = {"id": rid, "name": room["name"], "climate": r.get("climate"),
                    "floor": room["floor"]}
            zone.update({k: room[k] for k in ROOM_PRIORS if k in room})
            if "emitter_types" in room:
                zone["emitter_types"] = room["emitter_types"]
            zones.append(zone)
        else:
            room["sensor"] = r.get("sensor")        # the engine's past ring reads rooms[*].sensor
            if not r.get("sensor"):
                room["measured"] = False            # no sensor: estimated from its neighbours
            if not r.get("passive"):
                room.pop("emitter", None)           # only an explicit passive radiator gives heat
            uncontrolled.append({"id": rid, "name": room["name"], "sensor": r.get("sensor"),
                                 "floor": room["floor"], "measured": bool(r.get("sensor")),
                                 "passive": bool(room.get("emitter"))})
        rooms.append(room)
    # mpc_core.configure requires controlled zones first — keep the wizard order within each group
    rooms = [r for r in rooms if r["controlled"]] + [r for r in rooms if not r["controlled"]]
    house = data.get("house") or {}
    out = {"rooms": rooms, "zones": zones, "uncontrolled": uncontrolled,
           "attic_sensors": list(house.get("attic") or []), "notes": []}
    # building fabric (mass prior): construction year, typology and per-room floor areas
    for k in ("construction_year", "typology", "sun_to_mass"):
        if house.get(k) not in (None, ""):
            out[k] = house[k]
    return out


def to_house_yaml(data):
    """Config-entry data -> huis.yaml-compatible dict (input for house_render: the house picture)."""
    h = build_house(data)
    floors = sorted({r["floor"] for r in h["rooms"]})
    level_id = {f: f"level_{f}" for f in floors}
    verdiepingen = [{"id": level_id[f], "naam": f"niveau {f}", "niveau": f} for f in floors]
    sensor_of = {u["id"]: u.get("sensor") for u in h["uncontrolled"]}
    kamers = []
    for r in h["rooms"]:
        k = {"id": r["id"], "naam": r["name"], "verdieping": level_id.get(r["floor"], "level_0"),
             "rol": "controlled" if r["controlled"] else "uncontrolled",
             "buren": [n for n in r["neighbours"] if any(x["id"] == n for x in h["rooms"])]}
        if r["controlled"]:
            k["climate"] = r.get("climate")
        else:
            k["temperatuur"] = sensor_of.get(r["id"])
        for f in ROOM_PRIORS:
            if f in r:
                k[f] = r[f]
        if r.get("emitter_types"):
            k["emitter_types"] = r["emitter_types"]   # dashboard room tag
        kamers.append(k)
    buiten = [{"area": "garden", "naam": "garden",
               "temperatuur": [data["t_out"]] if data.get("t_out") else []}]
    return {"versie": 1, "verdiepingen": verdiepingen, "kamers": kamers, "buiten": buiten}


class StatesView:
    """Read-only view over een states-snapshot (dict entity_id -> State), gemaakt op de event
    loop. De engine draait in een executor-thread; hass.states is daar niet thread-safe
    (HA 2026.x geeft dan None terug), dus leest de engine via deze view uit de snapshot."""

    def __init__(self, snap):
        self._snap = snap or {}

    def get(self, entity_id):
        return self._snap.get(entity_id)

    def async_all(self, domain=None):
        return [s for s in self._snap.values()
                if domain is None or s.entity_id.startswith(domain + ".")]


def _available(st):
    return st is not None and st.state not in ("unavailable", "unknown", "")


def entities_ready(cfg, house, snap):
    """(ready, missing): ready when an outdoor temperature (t_out or t_out_fallback, if configured)
    and every zone thermostat have a real state with a current temperature. Used during the
    startup grace period only; afterwards zones without a reading are planned around but not
    written (engine 'no_reading'). Pure, so it is testable."""
    missing = []
    outs = [e for e in (cfg.get("t_out"), cfg.get("t_out_fallback")) if e]
    if outs and not any(_available(snap.get(e)) for e in outs):
        missing.append(outs[0])
    zones = [z.get("climate") for z in house.get("zones", []) if z.get("climate")]
    missing.extend(e for e in zones if not _available(snap.get(e))
                   or snap[e].attributes.get("current_temperature") is None)
    return not missing, missing


def entity_list(value):
    """Config value that may be one entity id or a list of them -> list of entity ids."""
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [v for v in value if isinstance(v, str) and v]


# AppDaemon apps.yaml (mpc_engine block) -> HACS config-entry keys (the roles of health.py)
AD_MAP = {
    "t_out": "t_out", "t_out_fallback": "t_out_fallback", "weather_forecast": "weather",
    "hp_power": "hp_power", "hp_capacity_kw": "hp_capacity_kw", "hp_outlet": "hp_outlet",
    "hp_compressor": "hp_compressor", "supply_setpoint": "supply_setpoint",
    "supply_baseline": "supply_baseline", "dhw": "dhw", "master": "master",
    "price": "price", "price_fallback": "price_fallback", "solcast_now": "solcast_now",
    "battery_soc": "battery_soc", "battery_capacity_kwh": "battery_capacity_kwh",
    "presence": "presence", "ventilation": "ventilation",
    "wake_entity": "wake_entity", "wake_in_shadow": "wake_in_shadow",
    "solar_gain": "solar_gain", "solcast_days": "solcast_days",
    "h_reference": "h_reference", "supply_limits": "supply_limits",
}
# AppDaemon outlook / week-planning numbers -> options step "outlook" (same keys)
AD_OUTLOOK = ("base_load_w", "dhw_shift", "dhw_max_w", "ev_max_w", "ev_daily_kwh", "ev_heat_penalty",
              "battery_max_w", "battery_reserve", "essential_load_w", "survival_temp",
              "comfort_alert_margin", "snap_delta_k", "snap_boost", "snap_horizon_h")


def ad_to_options(engine_cfg, extras=None):
    """Map an AppDaemon ``mpc_engine`` block onto config-entry options (service
    mpc_heating.import_appdaemon_config). ``extras`` = the entry's current extras, kept and extended.
    Pure, so it is testable against a real apps.yaml."""
    engine_cfg = engine_cfg or {}
    extras = {k: dict(v) if isinstance(v, dict) else v for k, v in (extras or {}).items()}
    mapped = {}
    for ad_key, cfg_key in AD_MAP.items():
        v = engine_cfg.get(ad_key)
        if v not in (None, "", []):
            mapped[cfg_key] = v
    # solar_gain (measured window gain) and the PV forecast are different inputs: solar_gain maps 1:1
    # above; solcast_now only takes it as a fallback when no PV sensor is configured at all
    if engine_cfg.get("solar_gain") and not engine_cfg.get("solcast_now"):
        mapped["solcast_now"] = engine_cfg["solar_gain"]
    ig = engine_cfg.get("internal_gains")
    if ig:
        mapped["internal_gains"] = [ig] if isinstance(ig, str) else [e for e in ig if e]
    if isinstance(mapped.get("solcast_days"), str):
        mapped["solcast_days"] = [mapped["solcast_days"]]
    for key in AD_OUTLOOK:
        if engine_cfg.get(key) is not None:
            mapped[key] = engine_cfg[key]
    fan_cfg = engine_cfg.get("fan") if isinstance(engine_cfg.get("fan"), dict) else {}
    fan_ent = engine_cfg.get("ventilation_fan") or fan_cfg.get("entity")
    if fan_ent:
        extras.setdefault("fan", {})["entity"] = fan_ent
    for k in ("co2", "co2_guard", "rh_guard", "demand", "volume"):
        if fan_cfg.get(k) is not None:
            extras.setdefault("fan", {}).setdefault(k, fan_cfg[k])
    if engine_cfg.get("dhw_tank"):
        extras.setdefault("boiler", {})["tank"] = engine_cfg["dhw_tank"]
    if engine_cfg.get("dhw_setpoint"):
        extras.setdefault("boiler", {}).setdefault("entity", engine_cfg["dhw_setpoint"])
    if engine_cfg.get("ev_plan") or engine_cfg.get("ev_power") or engine_cfg.get("ev_soc"):
        ev = dict(extras.get("ev") or {})
        for ad_key, key in (("ev_plan", "plan"), ("ev_power", "entity"), ("ev_soc", "soc")):
            if engine_cfg.get(ad_key):
                ev[key] = engine_cfg[ad_key]
        extras["ev"] = ev
    bl = engine_cfg.get("blinds")
    if isinstance(bl, dict) and bl.get("entity"):
        extras.setdefault("blinds", {}).update({k: v for k, v in bl.items() if v is not None})
    if extras:
        mapped["extras"] = extras
    return mapped


def is_setpoint_change(old, new):
    """True when a climate state change is a setpoint change by a person or schedule.

    A thermostat coming back from 'unavailable'/'unknown' or appearing for the first time (HA
    restart, integration reconnect) is not a change: treating it as one gave every zone a 1 h and
    the master a 3 h 'manual' override after each restart, with MPC's old values.
    """
    if new is None or new.state in ("unavailable", "unknown"):
        return False
    if old is None or old.state in ("unavailable", "unknown"):
        return False
    sp = new.attributes.get("temperature")
    old_sp = old.attributes.get("temperature")
    if sp is None or old_sp is None:
        return False
    try:
        return abs(float(sp) - float(old_sp)) >= 0.05
    except (TypeError, ValueError):
        return False
