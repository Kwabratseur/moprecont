"""Versioned simulation cases and generic battery and EV device profiles.

The case document is backend-neutral. Legacy flat replay goals are accepted at the boundary and
converted to the canonical nested representation; device drivers are compiled from the same engine
commands used by the host integrations.
"""
import copy
import math
import re

from . import drivers
from .battery import MODES
from .evcharge import MODES as EV_MODES

SCHEMA_VERSION = 1
CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

DEFAULT_GOALS = {
    "setpoints": {"Living room": 21.0, "kitchen": 21.0, "bedroom": 21.0, "study": 20.8},
    "presence": "home", "away_k": 2.0, "away_hours": 8,
    "preheat": False, "precool": False,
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

NUMERIC = {
    "capacity_kwh", "safety_pct", "reserve_ev_kwh", "reserve_flex_kwh",
    "backup_hours", "grid_cap_w", "max_charge_w", "max_discharge_w",
}
EV_NUMERIC = {"target_pct", "min_pct", "opportunistic_pct", "cheap_price"}
CANONICAL_KEYS = {"schema_version", "case_id", "scenario", "goals", "devices"}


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
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": "synthetic-replay",
        "scenario": None,
        "goals": goals,
        "devices": {"battery": battery, "ev": ev},
    }


def profiles():
    return _copy(PROFILES)


def _number(value, name, device="battery"):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{device}.{name} must be a finite number")
    return float(value)


def _validate(case):
    if type(case.get("schema_version")) is not int or case["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    if not isinstance(case.get("case_id"), str) or not CASE_ID.fullmatch(case["case_id"]):
        raise ValueError("case_id must be 1-64 safe characters")
    scenario = case.get("scenario")
    if scenario is not None and (not isinstance(scenario, str) or not scenario or len(scenario) > 128):
        raise ValueError("scenario must be null or a non-empty string of at most 128 characters")
    if not isinstance(case.get("goals"), dict):
        raise ValueError("goals must be an object")
    if not isinstance(case["goals"].get("setpoints", {}), dict):
        raise ValueError("goals.setpoints must be an object")
    devices = case.get("devices")
    if not isinstance(devices, dict) or set(devices) != {"battery", "ev"}:
        raise ValueError("devices must contain only battery and ev in schema v1")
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
    return case


def normalize_case(raw=None, base=None):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("case must be a JSON object")
    out = _copy(base) if base is not None else default_case()
    out.setdefault("devices", {}).setdefault("ev", _copy(EV_DEFAULTS))
    canonical = bool(set(raw) & CANONICAL_KEYS)
    unknown = sorted(set(raw) - CANONICAL_KEYS) if canonical else []
    if unknown:
        raise ValueError(f"unknown case fields: {', '.join(unknown)}")
    battery_input, ev_input = {}, {}
    if canonical:
        for key in ("schema_version", "case_id", "scenario"):
            if key in raw:
                out[key] = _copy(raw[key])
        goals = raw.get("goals") or {}
        if not isinstance(goals, dict):
            raise ValueError("goals must be an object")
        battery_input.update({LEGACY_BATTERY[k]: _copy(v) for k, v in goals.items() if k in LEGACY_BATTERY})
        ev_input.update({LEGACY_EV[k]: _copy(v) for k, v in goals.items() if k in LEGACY_EV})
        out["goals"] = _merge_goals(out["goals"], {k: v for k, v in goals.items()
                                                   if k not in LEGACY_BATTERY and k not in LEGACY_EV})
        devices = raw.get("devices") or {}
        if not isinstance(devices, dict) or set(devices) - {"battery", "ev"}:
            raise ValueError("devices must contain only battery and ev in schema v1")
        for device, target in (("battery", battery_input), ("ev", ev_input)):
            if device in devices:
                if not isinstance(devices[device], dict):
                    raise ValueError(f"devices.{device} must be an object")
                target.update(devices[device])
    else:
        for key, value in raw.items():
            if key in LEGACY_BATTERY:
                battery_input[LEGACY_BATTERY[key]] = _copy(value)
            elif key in LEGACY_EV:
                ev_input[LEGACY_EV[key]] = _copy(value)
            else:
                out["goals"] = _merge_goals(out["goals"], {key: value})
    out["devices"]["battery"].update(battery_input)
    out["devices"]["ev"].update(ev_input)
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


def engine_config(case):
    battery = case["devices"]["battery"]
    ev = case["devices"]["ev"]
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
        "extras": {"ev": {"price_cap": ev["price_cap"]}},
    }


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
