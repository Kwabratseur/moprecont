"""Versioned simulation cases and generic device profiles.

The case document is backend-neutral. Legacy flat replay goals are accepted at the boundary and
converted to the canonical nested representation; device drivers are compiled from the same engine
commands used by the host integrations.
"""
import copy
import hashlib
import json
import math
import re

from . import controls, drivers
from .battery import MODES
from .const import AIR_MODES, CV_MODES
from .evcharge import MODES as EV_MODES

SCHEMA_VERSION = 1
CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

DEFAULT_GOALS = {
    "setpoints": {"Living room": 21.0, "kitchen": 21.0, "bedroom": 21.0, "study": 20.8},
    "presence": "home", "away_k": 2.0, "away_hours": 8,
    "preheat": False, "precool": False, "anticipation_h": 120,
    "ev_enabled": True, "ev_mode": "cheapest", "ev_target": 90, "ev_min": 35,
    "ev_ready": "07:30:00", "ev_days": [True] * 7, "ev_opportunistic": 70,
    "ev_cheap_price": 0.16, "ev_price_cap": None, "ev_connected": True,
    "battery_enabled": True, "battery_profile": "generic_power",
    "battery_mode": "bill", "battery_safety": 10,
    "battery_reserve_ev": 0.0, "battery_reserve_flex": 0.0,
    "battery_backup_hours": 0.0, "battery_grid_cap_w": 0.0,
    "battery_ev_from_battery": True, "battery_max_w": 5000.0,
    "battery_max_discharge_w": 5000.0, "battery_slot_count": 6,
    "battery_charge_positive": True,
    "hp_supply": 35,
}

PROFILES = {
    "generic_power": {"label": "Generic power setpoint", "driver": "power"},
    "generic_slots": {"label": "Generic time slots", "driver": "slots", "max_slots": 12},
    "generic_reserve": {"label": "Generic backup reserve", "driver": "reserve"},
    "deye_sun": {
        "label": "Deye SUN time slots", "driver": "slots", "max_slots": 6,
        "charge_on": "Grid", "charge_off": "Disabled",
        "work_sell": "Sell First", "work_zero": "Zero Export To CT",
        "nominal_voltage": 51.2,
    },
}

BATTERY_DEFAULTS = {
    "profile": "generic_power",
    "enabled": True,
    "capacity_kwh": 10.0,
    "mode": "bill",
    "safety_pct": 10.0,
    "reserve_ev_kwh": 0.0,
    "reserve_flex_kwh": 0.0,
    "backup_hours": 0.0,
    "grid_cap_w": 0.0,
    "ev_from_battery": True,
    "max_charge_w": 5000.0,
    "max_discharge_w": 5000.0,
    "slot_count": 6,
    "charge_positive": True,
}

LEGACY_BATTERY = {
    "battery_enabled": "enabled",
    "battery_profile": "profile",
    "battery_mode": "mode",
    "battery_safety": "safety_pct",
    "battery_reserve_ev": "reserve_ev_kwh",
    "battery_reserve_flex": "reserve_flex_kwh",
    "battery_backup_hours": "backup_hours",
    "battery_grid_cap_w": "grid_cap_w",
    "battery_ev_from_battery": "ev_from_battery",
    "battery_max_w": "max_charge_w",
    "battery_max_discharge_w": "max_discharge_w",
    "battery_slot_count": "slot_count",
    "battery_charge_positive": "charge_positive",
}

EV_DEFAULTS = {
    "enabled": True,
    "mode": "cheapest",
    "target_pct": 90.0,
    "min_pct": 35.0,
    "ready": "07:30:00",
    "days": [True] * 7,
    "opportunistic_pct": 70.0,
    "cheap_price": 0.16,
    "price_cap": None,
    "connected": True,
}

LEGACY_EV = {
    "ev_enabled": "enabled",
    "ev_mode": "mode",
    "ev_target": "target_pct",
    "ev_min": "min_pct",
    "ev_ready": "ready",
    "ev_days": "days",
    "ev_opportunistic": "opportunistic_pct",
    "ev_cheap_price": "cheap_price",
    "ev_price_cap": "price_cap",
    "ev_connected": "connected",
}

DHW_DEFAULTS = {
    "enabled": False,
    "min_c": 45.0,
    "max_c": 60.0,
    "comfort_floor_c": 50.0,
    "plan_enabled": True,
    "ready_by": "18:30:00",
    "until": "21:30:00",
    "ready_by_weekend": None,
    "until_weekend": None,
    "showers": 2.0,
    "minutes": 8.0,
    "floor_c": 42.0,
    "hp_max_c": 55.0,
    "lead_h": 10.0,
}

VENTILATION_DEFAULTS = {
    "enabled": False,
    "air_mode": "Normaal",
    "levels": [20, 35, 50, 75, 100],
    "co2_guard_ppm": 1200.0,
    "rh_guard_delta": 10.0,
    "demand_guard": 99.0,
    "qv_per_pct": 1.89,
    "qv_offset": 0.0,
    "volume": 268.0,
    "infiltration": 45.0,
}

COOLING_DEFAULTS = {
    "enabled": False,
    "cv_mode": "Auto",
    "dew_margin_k": 3.0,
    "supply_min": 12.0,
    "supply_max": 20.0,
    "summer_trm_on": 18.0,
    "summer_trm_off": 15.0,
    "persist_h": 12.0,
}

BLINDS_DEFAULTS = {
    "enabled": False,
    "zone": "living_room",
    "levels": [0, 25, 50, 75, 100],
    "min_day": 100.0,
    "shade_tout": 15.0,
    "min_move_minutes": 60.0,
    "night_closed": True,
}

CAPABILITY_DEFAULTS = {
    "dhw": DHW_DEFAULTS,
    "ventilation": VENTILATION_DEFAULTS,
    "cooling": COOLING_DEFAULTS,
    "blinds": BLINDS_DEFAULTS,
}
DEVICE_DEFAULTS = {"battery": BATTERY_DEFAULTS, "ev": EV_DEFAULTS, **CAPABILITY_DEFAULTS}
CAPABILITY_ENGINE = {"dhw": "boiler", "ventilation": "fan", "cooling": "cooling", "blinds": "blinds"}
CAPABILITY_CONFIG_KEYS = {
    "dhw": {
        "min_c": "min", "max_c": "max", "comfort_floor_c": "comfort_floor_c",
        "ready_by": "ready_by", "until": "until", "ready_by_weekend": "ready_by_we",
        "until_weekend": "until_we", "showers": "showers", "minutes": "minutes",
        "floor_c": "floor_c", "hp_max_c": "hp_max_c", "lead_h": "lead_h",
    },
    "ventilation": {
        "levels": "levels", "co2_guard_ppm": "co2_guard_ppm", "rh_guard_delta": "rh_guard_delta",
        "demand_guard": "demand_guard", "qv_per_pct": "qv_per_pct", "qv_offset": "qv_offset",
        "volume": "volume", "infiltration": "infiltration",
    },
    "cooling": {
        "dew_margin_k": "dew_margin_k", "supply_min": "supply_min", "supply_max": "supply_max",
        "summer_trm_on": "summer_trm_on", "summer_trm_off": "summer_trm_off", "persist_h": "persist_h",
    },
    "blinds": {
        "zone": "zone", "levels": "levels", "min_day": "min_day", "shade_tout": "shade_tout",
        "min_move_minutes": "min_move_minutes", "night_closed": "night_closed",
    },
}
CAPABILITY_ENTITY_KEYS = {
    "dhw": ("entity", "toggle", "tank"),
    "ventilation": ("entity", "toggle", "co2", "co2_guard", "rh_guard", "demand"),
    "cooling": ("climate", "setpoint", "work_mode", "t_indoor", "rh_indoor",
                "sub_dew_helper", "cv_modus", "fans"),
    "blinds": ("entity", "toggle"),
}
CAPABILITY_RANGES = {
    "dhw": {
        "min_c": (20, 90), "max_c": (20, 90), "comfort_floor_c": (20, 90),
        "showers": (0, 20), "minutes": (0, 120), "floor_c": (20, 90),
        "hp_max_c": (20, 90), "lead_h": (0, 168),
    },
    "ventilation": {
        "co2_guard_ppm": (300, 5000), "rh_guard_delta": (0, 100), "demand_guard": (0, 100),
        "qv_per_pct": (0.001, 100), "qv_offset": (-10000, 10000),
        "volume": (1, 10000), "infiltration": (0, 10000),
    },
    "cooling": {
        "dew_margin_k": (0, 15), "supply_min": (5, 30), "supply_max": (5, 30),
        "summer_trm_on": (-20, 50), "summer_trm_off": (-20, 50), "persist_h": (0, 168),
    },
    "blinds": {"min_day": (0, 100), "shade_tout": (-50, 60), "min_move_minutes": (0, 10080)},
}
CAPABILITY_TELEMETRY_KEYS = {
    "dhw": ("sp", "reason", "allowed", "current", "tank", "comfort_until", "drop",
            "plan", "showers", "deadline", "boost", "deadline_error"),
    "ventilation": ("level", "reason", "current", "toggle_on", "plan"),
    "cooling": ("active", "hvac", "running", "supply", "blocked", "valves", "setpoints",
                "reason", "summer", "trm", "dp", "hand_heat", "cv_mode", "fans_ok", "sub_dew"),
    "blinds": ("position", "fixed", "reason", "current", "day", "tmax_today", "plan"),
}

NUMERIC = {
    "capacity_kwh", "safety_pct", "reserve_ev_kwh", "reserve_flex_kwh",
    "backup_hours", "grid_cap_w", "max_charge_w", "max_discharge_w",
}
EV_NUMERIC = {"target_pct", "min_pct", "opportunistic_pct", "cheap_price"}
CANONICAL_KEYS = {"schema_version", "case_id", "scenario", "weather", "goals", "devices"}
SPELLS = (None, "heat", "cold")


def _copy(value):
    return copy.deepcopy(value)


def _merge_goals(base, extra):
    out = _copy(base)
    for key, value in (extra or {}).items():
        if key == "setpoints" and isinstance(value, dict):
            out["setpoints"] = {**(out.get("setpoints") or {}), **value}
        else:
            out[key] = _copy(value)
    return out


def default_case():
    goals = {k: _copy(v) for k, v in DEFAULT_GOALS.items()
             if k not in LEGACY_BATTERY and k not in LEGACY_EV}
    battery = dict(BATTERY_DEFAULTS)
    for legacy, target in LEGACY_BATTERY.items():
        if legacy in DEFAULT_GOALS:
            battery[target] = _copy(DEFAULT_GOALS[legacy])
    ev = _copy(EV_DEFAULTS)
    for legacy, target in LEGACY_EV.items():
        if legacy in DEFAULT_GOALS:
            ev[target] = _copy(DEFAULT_GOALS[legacy])
    devices = {"battery": battery, "ev": ev}
    for name, defaults in CAPABILITY_DEFAULTS.items():
        devices[name] = _copy(defaults)
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": "synthetic-replay",
        "scenario": None,
        "goals": goals,
        "devices": devices,
    }


def profiles():
    return _copy(PROFILES)


def _number(value, name, device="battery"):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{device}.{name} must be a finite number")
    return float(value)


def _time(value, name, nullable=False):
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not re.fullmatch(
            r"(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?", value):
        raise ValueError(f"{name} must be HH:MM or HH:MM:SS")
    return value


def _levels(value, name):
    if not isinstance(value, list) or not 1 <= len(value) <= 12:
        raise ValueError(f"{name} must contain 1-12 levels")
    device, field = name.split(".", 1)
    levels = [_number(v, field, device) for v in value]
    if any(not 0 <= v <= 100 for v in levels) or any(b <= a for a, b in zip(levels, levels[1:])):
        raise ValueError(f"{name} must be strictly increasing within 0-100")
    return levels


def _validate_capability(name, cfg):
    if not isinstance(cfg, dict):
        raise ValueError(f"devices.{name} must be an object")
    defaults = CAPABILITY_DEFAULTS[name]
    unknown = sorted(set(cfg) - set(defaults))
    if unknown:
        raise ValueError(f"unknown {name} fields: {', '.join(unknown)}")
    for key in ("enabled", "plan_enabled", "night_closed"):
        if key in defaults and type(cfg.get(key)) is not bool:
            raise ValueError(f"{name}.{key} must be boolean")
    for key, (low, high) in CAPABILITY_RANGES[name].items():
        cfg[key] = _number(cfg.get(key), key, name)
        if not low <= cfg[key] <= high:
            raise ValueError(f"{name}.{key} is outside {low}-{high}")
    if name == "dhw":
        for key in ("ready_by", "until"):
            cfg[key] = _time(cfg.get(key), f"dhw.{key}")
        for key in ("ready_by_weekend", "until_weekend"):
            cfg[key] = _time(cfg.get(key), f"dhw.{key}", nullable=True)
        if cfg["min_c"] > cfg["max_c"]:
            raise ValueError("dhw.min_c exceeds dhw.max_c")
        if not cfg["min_c"] <= cfg["comfort_floor_c"] <= cfg["max_c"]:
            raise ValueError("dhw.comfort_floor_c is outside min_c-max_c")
        if not cfg["min_c"] <= cfg["hp_max_c"] <= cfg["max_c"]:
            raise ValueError("dhw.hp_max_c is outside min_c-max_c")
        if not 20 <= cfg["floor_c"] <= cfg["hp_max_c"]:
            raise ValueError("dhw.floor_c exceeds dhw.hp_max_c")
    elif name == "ventilation":
        if cfg.get("air_mode") not in AIR_MODES:
            raise ValueError(f"ventilation.air_mode must be one of {', '.join(AIR_MODES)}")
        cfg["levels"] = _levels(cfg.get("levels"), "ventilation.levels")
    elif name == "cooling":
        if cfg.get("cv_mode") not in CV_MODES:
            raise ValueError(f"cooling.cv_mode must be one of {', '.join(CV_MODES)}")
        if cfg["supply_min"] > cfg["supply_max"]:
            raise ValueError("cooling.supply_min exceeds cooling.supply_max")
        if cfg["summer_trm_on"] < cfg["summer_trm_off"]:
            raise ValueError("cooling.summer_trm_on is below cooling.summer_trm_off")
    elif name == "blinds":
        if not isinstance(cfg.get("zone"), str) or not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", cfg["zone"]):
            raise ValueError("blinds.zone must be a lowercase zone id")
        cfg["levels"] = _levels(cfg.get("levels"), "blinds.levels")
    return cfg


# HeatMind controls that a case already has a field of its own for: one place per setting.
OWN_FIELD = {
    "switch.mpc_heating_preheat": "goals.preheat", "switch.mpc_heating_precool": "goals.precool",
    "number.mpc_heating_anticipation_hours": "goals.anticipation_h", "switch.mpc_heating_presence_override": "goals.presence",
    "number.mpc_heating_away_k": "goals.away_k", "number.mpc_heating_away_hours": "goals.away_hours",
    "switch.mpc_heating_battery_control": "devices.battery.enabled", "select.mpc_heating_battery_mode": "devices.battery.mode",
    "number.mpc_heating_battery_safety": "devices.battery.safety_pct",
    "number.mpc_heating_battery_backup_hours": "devices.battery.backup_hours",
    "number.mpc_heating_battery_reserve_ev": "devices.battery.reserve_ev_kwh",
    "number.mpc_heating_battery_reserve_flex": "devices.battery.reserve_flex_kwh",
    "switch.mpc_heating_active": "", "switch.mpc_heating_export_cap": "",       # a replay is a plan, nothing is switched
}


def room_names(case):
    """Every room a case has a goal for: a wish or a time programme. Also of a house that was in the app before."""
    goals = (case or {}).get("goals") or {}
    return list(dict.fromkeys([*(goals.get("setpoints") or {}), *(goals.get("schedules") or {})]))


def for_rooms(goals, rooms):
    """``goals`` without the wishes and time programmes of rooms that are not in ``rooms``."""
    out = dict(goals)
    for key in ("setpoints", "schedules"):
        if isinstance(goals.get(key), dict):
            out[key] = {room: wish for room, wish in goals[key].items() if room in rooms}
    if not out.get("schedules"):
        out.pop("schedules", None)
    return out


def case_controls():
    """{entity: definition} of the controls that go into ``goals.controls``."""
    return {e: what for e, what in controls.ALL.items() if e not in OWN_FIELD and what["group"] not in ("ev", "hot_water")}


def _validate_controls(raw, devices):
    if not isinstance(raw, dict):
        raise ValueError("goals.controls must be an object")
    known, out = case_controls(), {}
    for entity, value in raw.items():
        if entity not in known:
            if controls.definition(entity) is None:
                raise ValueError(f"goals.controls: {str(entity)[:80]} is not a control of HeatMind")
            own = OWN_FIELD.get(entity) or {"ev": "devices.ev", "hot_water": "devices.dhw"}.get(controls.definition(entity)["group"])
            where = "goals.setpoints" if entity.startswith(controls.ZONE_PREF) else own
            raise ValueError(f"goals.controls: {entity} " + (f"belongs in {where}" if where else "does nothing in a replay"))
        for name, taken in (("cooling", "select.mpc_heating_cv_modus"), ("ventilation", "select.mpc_heating_lucht")):
            if entity == taken and devices[name]["enabled"]:
                raise ValueError(f"goals.controls: {entity} belongs in devices.{name} while that device is on")
        try:
            out[entity] = controls.check(entity, value)
        except controls.ControlError as err:
            raise ValueError(f"goals.controls: {err}") from None
    return out


def _validate_schedules(raw):
    """{room: [{days, from, until, setpoint}]}: what the thermostat of a room is set to at those times, as with a time
    program in Home Assistant. Outside them it has the setpoint of the room; the last block that fits counts."""
    if not isinstance(raw, dict) or len(raw) > 60:
        raise ValueError("goals.schedules must be an object with a list per room")
    out = {}
    for room, blocks in raw.items():
        if not isinstance(blocks, list) or len(blocks) > 14:
            raise ValueError(f"goals.schedules.{room} must be a list of at most 14 blocks")
        for block in blocks:
            if not isinstance(block, dict) or set(block) != {"days", "from", "until", "setpoint"}:
                raise ValueError(f"goals.schedules.{room}: a block has days, from, until and setpoint")
            days = block["days"]
            if not isinstance(days, list) or len(days) != 7 or any(type(day) is not bool for day in days):
                raise ValueError(f"goals.schedules.{room}: days must contain seven booleans, Monday first")
            for key in ("from", "until"):
                _time(block[key], f"goals.schedules.{room}.{key}")
            if not 5 <= _number(block["setpoint"], f"schedules.{room}.setpoint", "goals") <= 28:
                raise ValueError(f"goals.schedules.{room}: the setpoint is outside 5-28")
        if blocks:
            out[room] = blocks
    return out


def _validate_curve(raw):
    """The heating curve of the heat pump without HeatMind: the water temperature at -10 and at 15 degrees outside."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"at_minus_10", "at_15"}:
        raise ValueError("goals.heating_curve must have at_minus_10 and at_15, or be null")
    out = {key: _number(raw[key], f"heating_curve.{key}", "goals") for key in ("at_minus_10", "at_15")}
    if not 20 <= out["at_15"] <= out["at_minus_10"] <= 65:
        raise ValueError("goals.heating_curve: water between 20 and 65 degrees, and not colder at -10 than at 15")
    return out


def _validate_weather(raw):
    """In which month a run starts, and whether some days of heat or frost come after two ordinary ones. None: 1 January
    with the smooth temperatures a replay always had."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"month", "spell"}:
        raise ValueError("weather must have a month and perhaps a spell, or be null")
    if type(raw.get("month")) is not int or not 1 <= raw["month"] <= 12:
        raise ValueError("weather.month must be a whole number from 1 to 12")
    if raw.get("spell") not in SPELLS:
        raise ValueError("weather.spell must be heat, cold or null")
    return {"month": raw["month"], "spell": raw.get("spell")}


def curve_supply(case, t_out):
    """The water temperature of the heating curve at this outdoor temperature, None without one."""
    curve = case["goals"].get("heating_curve")
    if not curve:
        return None
    share = min(max((15.0 - t_out) / 25.0, 0.0), 1.0)
    return round(curve["at_15"] + share * (curve["at_minus_10"] - curve["at_15"]), 1)


def scheduled(case, room, setpoint, weekday, minute):
    """What the thermostat of ``room`` is set to: ``setpoint``, or what its time program says now."""
    for block in (case["goals"].get("schedules") or {}).get(room) or []:
        begin, end = (int(block[key][:2]) * 60 + int(block[key][3:5]) for key in ("from", "until"))
        inside = block["days"][weekday] and begin <= minute < end if begin < end else \
            block["days"][weekday] and minute >= begin or block["days"][weekday - 1] and minute < end      # past midnight
        if inside:
            setpoint = block["setpoint"]
    return setpoint


def _validate(case):
    if type(case.get("schema_version")) is not int or case["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    if not isinstance(case.get("case_id"), str) or not CASE_ID.fullmatch(case["case_id"]):
        raise ValueError("case_id must be 1-64 safe characters")
    scenario = case.get("scenario")
    if scenario is not None and (not isinstance(scenario, str) or not scenario or len(scenario) > 128):
        raise ValueError("scenario must be null or a non-empty string of at most 128 characters")
    case["weather"] = _validate_weather(case.get("weather"))
    if case["weather"] is None:
        del case["weather"]                        # the same case as before this existed
    if not isinstance(case.get("goals"), dict):
        raise ValueError("goals must be an object")
    if not isinstance(case["goals"].get("setpoints", {}), dict):
        raise ValueError("goals.setpoints must be an object")
    if "anticipation_h" in case["goals"] and not 0 <= _number(case["goals"]["anticipation_h"], "anticipation_h", "goals") <= 120:
        raise ValueError("goals.anticipation_h is outside 0-120")
    if "schedules" in case["goals"]:
        case["goals"]["schedules"] = _validate_schedules(case["goals"]["schedules"])
    if "heating_curve" in case["goals"]:
        case["goals"]["heating_curve"] = _validate_curve(case["goals"]["heating_curve"])
    learn = case["goals"].get("learn_days", 0)
    if type(learn) is not int or not 0 <= learn <= 30:
        raise ValueError("goals.learn_days must be a whole number of days between 0 (never) and 30")
    devices = case.get("devices")
    if not isinstance(devices, dict) or set(devices) != set(DEVICE_DEFAULTS):
        raise ValueError("devices must contain only battery, ev, dhw, ventilation, cooling and blinds in schema v1")
    battery = devices["battery"]
    if not isinstance(battery, dict):
        raise ValueError("devices.battery must be an object")
    unknown = sorted(set(battery) - set(BATTERY_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown battery fields: {', '.join(unknown)}")
    profile = battery.get("profile")
    if profile not in PROFILES:
        raise ValueError(f"unknown battery profile: {profile}")
    if battery.get("mode") not in MODES:
        raise ValueError(f"battery.mode must be one of {', '.join(MODES)}")
    for key in ("enabled", "ev_from_battery", "charge_positive"):
        if type(battery.get(key)) is not bool:
            raise ValueError(f"battery.{key} must be boolean")
    for key in NUMERIC:
        battery[key] = _number(battery.get(key), key)
    if type(battery.get("slot_count")) is not int:
        raise ValueError("battery.slot_count must be an integer")
    if battery["capacity_kwh"] != BATTERY_DEFAULTS["capacity_kwh"]:
        raise ValueError("battery.capacity_kwh is read-only at 10 in schema v1")
    if not 0 <= battery["safety_pct"] <= 100:
        raise ValueError("battery.safety_pct is outside 0-100")
    if not 0 <= battery["reserve_ev_kwh"] <= battery["capacity_kwh"]:
        raise ValueError("battery.reserve_ev_kwh exceeds capacity")
    if not 0 <= battery["reserve_flex_kwh"] <= battery["capacity_kwh"]:
        raise ValueError("battery.reserve_flex_kwh exceeds capacity")
    if battery["reserve_ev_kwh"] + battery["reserve_flex_kwh"] > battery["capacity_kwh"]:
        raise ValueError("battery reserves exceed capacity")
    if not 0 <= battery["backup_hours"] <= 168:
        raise ValueError("battery.backup_hours is outside 0-168")
    if not 0 <= battery["grid_cap_w"] <= 1_000_000:
        raise ValueError("battery.grid_cap_w is outside 0-1000000")
    for key in ("max_charge_w", "max_discharge_w"):
        if not 1 <= battery[key] <= 1_000_000:
            raise ValueError(f"battery.{key} is outside 1-1000000")
    max_slots = PROFILES[profile].get("max_slots", 12)
    if not 1 <= battery["slot_count"] <= max_slots:
        raise ValueError(f"battery.slot_count is outside 1-{max_slots} for {profile}")
    ev = devices["ev"]
    if not isinstance(ev, dict):
        raise ValueError("devices.ev must be an object")
    unknown = sorted(set(ev) - set(EV_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown ev fields: {', '.join(unknown)}")
    if ev.get("mode") not in EV_MODES:
        raise ValueError(f"ev.mode must be one of {', '.join(EV_MODES)}")
    for key in ("enabled", "connected"):
        if type(ev.get(key)) is not bool:
            raise ValueError(f"ev.{key} must be boolean")
    for key in EV_NUMERIC:
        ev[key] = _number(ev.get(key), key, "ev")
    if ev.get("price_cap") is not None:
        ev["price_cap"] = _number(ev["price_cap"], "price_cap", "ev")
    if not isinstance(ev.get("ready"), str) or not re.fullmatch(
            r"(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?", ev["ready"]):
        raise ValueError("ev.ready must be HH:MM or HH:MM:SS")
    days = ev.get("days")
    if not isinstance(days, list) or len(days) != 7 or any(type(day) is not bool for day in days):
        raise ValueError("ev.days must contain seven booleans")
    for key in ("target_pct", "min_pct", "opportunistic_pct"):
        if not 0 <= ev[key] <= 100:
            raise ValueError(f"ev.{key} is outside 0-100")
    if ev["min_pct"] > ev["target_pct"]:
        raise ValueError("ev.min_pct exceeds ev.target_pct")
    for key in ("cheap_price", "price_cap"):
        if ev[key] is not None and not -10 <= ev[key] <= 10:
            raise ValueError(f"ev.{key} is outside -10..10")
    for name in CAPABILITY_DEFAULTS:
        _validate_capability(name, devices[name])
    if "controls" in case["goals"]:
        case["goals"]["controls"] = _validate_controls(case["goals"]["controls"], devices)
    for key in ("controls", "schedules", "heating_curve", "learn_days"):
        if key in case["goals"] and not case["goals"][key]:
            del case["goals"][key]                 # nothing set is the same case as before these existed
    return case


def normalize_case(raw=None, base=None):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("case must be a JSON object")
    out = _copy(base) if base is not None else default_case()
    for name, defaults in DEVICE_DEFAULTS.items():
        out.setdefault("devices", {}).setdefault(name, _copy(defaults))
    canonical = bool(set(raw) & CANONICAL_KEYS)
    unknown = sorted(set(raw) - CANONICAL_KEYS) if canonical else []
    if unknown:
        raise ValueError(f"unknown case fields: {', '.join(unknown)}")
    device_input = {name: {} for name in DEVICE_DEFAULTS}
    if canonical:
        for key in ("schema_version", "case_id", "scenario", "weather"):
            if key in raw:
                out[key] = _copy(raw[key])
        goals = raw.get("goals") or {}
        if not isinstance(goals, dict):
            raise ValueError("goals must be an object")
        device_input["battery"].update(
            {LEGACY_BATTERY[k]: _copy(v) for k, v in goals.items() if k in LEGACY_BATTERY})
        device_input["ev"].update(
            {LEGACY_EV[k]: _copy(v) for k, v in goals.items() if k in LEGACY_EV})
        out["goals"] = _merge_goals(out["goals"], {k: v for k, v in goals.items()
                                                   if k not in LEGACY_BATTERY and k not in LEGACY_EV})
        devices = raw.get("devices") or {}
        if not isinstance(devices, dict) or set(devices) - set(DEVICE_DEFAULTS):
            raise ValueError("devices must contain only battery, ev, dhw, ventilation, cooling and blinds in schema v1")
        for device, target in device_input.items():
            if device in devices:
                if not isinstance(devices[device], dict):
                    raise ValueError(f"devices.{device} must be an object")
                target.update(devices[device])
    else:
        for key, value in raw.items():
            if key in LEGACY_BATTERY:
                device_input["battery"][LEGACY_BATTERY[key]] = _copy(value)
            elif key in LEGACY_EV:
                device_input["ev"][LEGACY_EV[key]] = _copy(value)
            else:
                out["goals"] = _merge_goals(out["goals"], {key: value})
    for name, values in device_input.items():
        out["devices"][name].update(values)
    return _validate(out)


def legacy_goals(case):
    goals = _merge_goals({}, case["goals"])
    battery = case["devices"]["battery"]
    for legacy, target in LEGACY_BATTERY.items():
        goals[legacy] = _copy(battery[target])
    ev = case["devices"]["ev"]
    for legacy, target in LEGACY_EV.items():
        goals[legacy] = _copy(ev[target])
    return goals


def engine_config(case, entities=None):
    battery = case["devices"]["battery"]
    ev = case["devices"]["ev"]
    extras = {"ev": {"price_cap": ev["price_cap"]}}
    for name, engine_name in CAPABILITY_ENGINE.items():
        settings = case["devices"][name]
        if not settings["enabled"]:
            continue
        mapping = (entities or {}).get(name) or {}
        if name == "cooling":
            if not (mapping.get("climate") or mapping.get("work_mode")):
                raise ValueError("entities.cooling.climate or entities.cooling.work_mode is required")
        elif not mapping.get("entity"):
            raise ValueError(f"entities.{name}.entity is required")
        values = {target: _copy(settings[source])
                  for source, target in CAPABILITY_CONFIG_KEYS[name].items()}
        for key in CAPABILITY_ENTITY_KEYS[name]:
            if mapping.get(key) is not None:
                values[key] = _copy(mapping[key])
        if name == "cooling":
            values["enabled"] = True
        extras[engine_name] = values
    return {
        "battery_capacity_kwh": battery["capacity_kwh"],
        "battery_max_w": battery["max_charge_w"],
        "battery_max_discharge_w": battery["max_discharge_w"],
        "battery_mode": battery["mode"],
        "battery_safety_pct": battery["safety_pct"],
        "battery_reserve_ev_kwh": battery["reserve_ev_kwh"],
        "battery_reserve_flex_kwh": battery["reserve_flex_kwh"],
        "battery_backup_hours": battery["backup_hours"],
        "battery_grid_cap_w": battery["grid_cap_w"],
        "battery_ev_from_battery": battery["ev_from_battery"],
        "extras": extras,
    }


def case_digest(case):
    encoded = json.dumps(normalize_case(case), sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def device_command(case, battery_output, now=None):
    battery = case["devices"]["battery"]
    profile = PROFILES[battery["profile"]]
    result = {"profile": battery["profile"], "driver": profile["driver"],
              "enabled": battery["enabled"], "command": None}
    if not battery["enabled"] or (battery_output or {}).get("control") is False:
        result["reason"] = "control_off"
        return result
    cmd = (battery_output or {}).get("cmd")
    if not cmd:
        result["reason"] = "no_command"
        return result
    driver = profile["driver"]
    if driver == "power":
        sign = 1.0 if battery["charge_positive"] else -1.0
        result["command"] = {
            "power_w": round(float(cmd.get("power_w") or 0.0) * sign),
            "min_soc_pct": cmd.get("min_soc_pct"),
            "grid_charge": bool(cmd.get("grid_charge")),
        }
        return result
    soc = (battery_output or {}).get("soc_pct")
    schedule = cmd.get("schedule")
    if driver == "reserve":
        target = drivers.reserve_target(schedule, soc, now=now)
        if target is None:
            result["reason"] = "no_schedule"
        else:
            result["command"] = target
        return result
    plan = drivers.slot_plan(
        schedule, battery["slot_count"], soc or 0.0, now=now,
        max_charge_w=battery["max_charge_w"], max_discharge_w=battery["max_discharge_w"],
    )
    if plan is None:
        result["reason"] = "no_schedule"
        return result
    rows = []
    for index, slot in enumerate(plan["slots"], 1):
        rows.append({
            "slot": index, "start": slot["start"], "action": slot["action"],
            "soc_pct": slot["soc"], "power_w": round(slot["power"]),
            "charge_w": round(slot.get("charge_w") or 0.0),
            "sell_w": round(slot.get("sell_w") or 0.0),
            "charging": profile.get("charge_on", "on") if slot["grid"] else profile.get("charge_off", "off"),
        })
    work_mode = None
    if profile.get("work_sell"):
        grid_now = (schedule.get("grid") or [None])[0]
        sell_now = float(cmd.get("power_w") or 0.0) < -50 and grid_now is not None and float(grid_now) < -50
        work_mode = profile["work_sell"] if sell_now else profile.get("work_zero")
    result["command"] = {
        "active_slot": plan["now"] + 1, "slots": rows,
        "grid_charge": any(slot["grid"] for slot in plan["slots"]),
        "work_mode": work_mode,
    }
    return result


def telemetry(case, battery_output, now=None):
    battery_output = battery_output or {}
    keys = ("mode", "control", "safety_pct", "reserve_ev_kwh", "reserve_flex_kwh",
            "backup_hours", "grid_cap_w", "soc_pct")
    return {
        "case_id": case["case_id"], "schema_version": case["schema_version"],
        "engine": {key: battery_output.get(key) for key in keys},
        "device": device_command(case, battery_output, now=now),
    }


def ev_telemetry(case, ev_output):
    ev_output = ev_output or {}
    charge = ev_output.get("charge") or {}
    engine_keys = ("mode", "control", "connected", "soc", "target_pct", "cmd", "amps_cmd",
                   "amps_set", "power_w", "fuse_limited")
    charge_keys = ("reason", "ready_t", "need_kwh", "soc_at_ready", "speed")
    return {
        "case_id": case["case_id"], "schema_version": case["schema_version"],
        "settings": _copy(case["devices"]["ev"]),
        "engine": {key: ev_output.get(key) for key in engine_keys},
        "charge": {key: charge.get(key) for key in charge_keys},
    }


def _bounded(output, keys):
    return {key: _copy(output[key]) for key in keys if key in output}


def capability_telemetry(case, extras):
    result = {}
    extras = extras or {}
    for name, engine_name in CAPABILITY_ENGINE.items():
        settings = case["devices"][name]
        if not settings["enabled"]:
            continue
        output = extras.get(engine_name)
        engine = None
        if output is not None:
            engine = _bounded(output, CAPABILITY_TELEMETRY_KEYS[name])
            plan = engine.pop("plan", None)
            if isinstance(plan, list):
                engine["plan_head"] = _copy(plan[:24])
                engine["plan_len"] = len(plan)
            if name == "dhw":
                showers = engine.get("showers")
                if isinstance(showers, dict):
                    engine["showers"] = _bounded(showers, (
                        "minutes", "drop_k", "k_per_min", "litres", "kwh", "n_evening",
                        "drop_evening_k", "learned", "manual", "window"))
                deadline = engine.get("deadline")
                if isinstance(deadline, dict):
                    engine["deadline"] = _bounded(deadline, (
                        "t_ready", "t_until", "target", "preload_c", "window_c", "load_start",
                        "reheat_kwh", "tank_at_ready", "min_in_window", "shortfall_k",
                        "boost_needed", "showers_ready", "demand_k", "cost", "in_window",
                        "max_c", "band_now", "why"))
        result[name] = {
            "case_id": case["case_id"], "schema_version": case["schema_version"],
            "settings": _copy(settings), "engine": engine,
        }
    return result
