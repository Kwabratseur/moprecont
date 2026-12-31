"""Every control HeatMind has in Home Assistant, as data: what it is called, its range and where it starts.

The simulated house and the simulation cases use this table, so a control exists there with the same name, limits
and options as in a real house. HeatMind's own tests compare it with the entities it creates.
"""
import math
import re

from .const import AIR_MODES, COMFORT_CLASSES, CV_MODES, PROFILES, PV_POLICIES

ZONE_PREF = "number.mpc_heating_voorkeur_"
DAYS = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday", "sat": "Saturday", "sun": "Sunday"}


class ControlError(ValueError):
    """A control that does not exist or a value it cannot have."""


def _n(name, default, lo, hi, step, unit=None):
    return {"name": name, "default": float(default), "min": float(lo), "max": float(hi), "step": float(step), **({"unit": unit} if unit else {})}


def _o(name, default, options):
    return {"name": name, "default": default, "options": list(options)}


def _s(name, on):
    return {"name": name, "default": "on" if on else "off"}


def _t(name, clock):
    return {"name": name, "default": clock + ":00"}


# {group: {entity: definition}}
GROUPS = {
    "goals": {
        "switch.mpc_heating_active": _s("Active", False),
        "select.mpc_heating_profiel": _o("Profile", "Balans", PROFILES),
        "select.mpc_heating_cv_modus": _o("Heating mode", "Auto", CV_MODES),
        "number.mpc_heating_offset": _n("Offset", 0, -2, 2, .5, "K"),
        "select.mpc_heating_comfortklasse": _o("Comfort class", "II", COMFORT_CLASSES),
        "select.mpc_heating_lucht": _o("Air quality", "Normaal", AIR_MODES),
        "number.mpc_heating_felt_weight": _n("Felt temperature weight", 0, 0, 1, .1),
        "switch.mpc_heating_lowest_supply": _s("Lowest supply temperature", True),
        "switch.mpc_heating_usual_control": _s("Usual control (to compare)", False),
    },
    "people": {
        "switch.mpc_heating_nachtverlaging": _s("Night setback", False),
        "time.mpc_heating_nacht_start": _t("Night start", "23:00"),
        "time.mpc_heating_nacht_end": _t("Night end", "07:00"),
        "number.mpc_heating_nacht_min": _n("Night minimum", 18, 15, 22, .5, "°C"),
        "switch.mpc_heating_presence_override": _s("Somebody is home", True),
        "number.mpc_heating_away_k": _n("Away setback", 2, 0, 10, .5, "K"),
        "number.mpc_heating_away_hours": _n("Away duration", 8, .5, 720, .5, "h"),
        "number.mpc_heating_bezoekers": _n("Visitors", 0, 0, 20, 1),
    },
    "ahead": {
        "switch.mpc_heating_preheat": _s("Preheat before cold or expensive hours", True),
        "switch.mpc_heating_precool": _s("Precool before a heatwave", True),
        "switch.mpc_heating_anticipate_cold_snap": _s("Anticipate a cold snap", True),
        "switch.mpc_heating_anticipate_heatwave": _s("Anticipate a heatwave", True),
        "number.mpc_heating_anticipation_hours": _n("Anticipation time", 120, 0, 120, 6, "h"),
        "select.mpc_heating_pv_policy": _o("Solar surplus", "auto", PV_POLICIES),
    },
    "weights": {
        "number.mpc_heating_band": _n("Comfort band", 1, 0, 3, .25, "K"),
        "number.mpc_heating_w_comfort": _n("Comfort weight", 6, 0, 20, .5),
        "number.mpc_heating_w_air": _n("Air quality weight", .05, 0, 1, .05),
        "number.mpc_heating_w_price": _n("Price weight", .7, 0, 1, .05),
        "number.mpc_heating_w_calm": _n("Calm weight", .02, 0, .2, .01),
        "number.mpc_heating_w_sun": _n("Solar weight", 0, 0, 1, .05),
    },
    "learning": {
        "switch.mpc_heating_leermodus_auto": _s("Automatic learning", True),
        "number.mpc_heating_leermodus_schaal": _n("Learning amplitude", .25, 0, 1, .05),
        "number.mpc_heating_leermodus_budget": _n("Learning budget per day", .15, 0, 2, .05, "€"),
    },
    "battery": {
        "switch.mpc_heating_battery_control": _s("Battery control", False),
        "select.mpc_heating_battery_mode": _o("Battery mode", "bill", ("own_use", "bill", "arbitrage")),
        "number.mpc_heating_battery_trading": _n("Battery trading", .5, 0, 1, .05),
        "number.mpc_heating_battery_safety": _n("Battery safety target", 20, 0, 100, 5, "%"),
        "number.mpc_heating_battery_backup_hours": _n("Battery backup hours", 0, 0, 72, 1, "h"),
        "number.mpc_heating_battery_reserve_ev": _n("Battery reserve for the car", 0, 0, 100, .5, "kWh"),
        "number.mpc_heating_battery_reserve_flex": _n("Battery reserve for flexible loads", 0, 0, 100, .5, "kWh"),
        "switch.mpc_heating_export_cap": _s("Export cap at negative prices", False),
    },
    "ev": {
        "switch.mpc_heating_ev_control": _s("EV charging control", False),
        "select.mpc_heating_ev_mode": _o("EV charging mode", "cheapest", ("cheapest", "solar", "now", "off")),
        "number.mpc_heating_ev_target": _n("EV target charge", 90, 20, 100, 5, "%"),
        "number.mpc_heating_ev_min": _n("EV minimum charge", 30, 0, 100, 5, "%"),
        "number.mpc_heating_ev_opportunistic": _n("EV cheap charge level", 70, 0, 100, 5, "%"),
        "number.mpc_heating_ev_cheap_price": _n("EV cheap price", .16, -.5, 1, .01, "€/kWh"),
        "time.mpc_heating_ev_ready": _t("EV ready by", "07:30"),
        **{f"switch.mpc_heating_ev_day_{d}": _s(f"EV ready on {day}", i < 5) for i, (d, day) in enumerate(DAYS.items())},
    },
    "hot_water": {
        "switch.mpc_heating_boiler_actief": _s("Boiler control", True),
        "switch.mpc_heating_tapwater_plan": _s("Hot water plan", False),
        "time.mpc_heating_tapwater_klaar": _t("Hot water ready", "18:30"),
        "time.mpc_heating_tapwater_tot": _t("Hot water until", "21:30"),
        "time.mpc_heating_tapwater_klaar_weekend": _t("Hot water ready in the weekend", "18:30"),
        "time.mpc_heating_tapwater_tot_weekend": _t("Hot water until in the weekend", "21:30"),
        "number.mpc_heating_tapwater_douches": _n("Showers per evening", 0, 0, 12, 1),
        "number.mpc_heating_tapwater_minuten": _n("Minutes per shower", 0, 0, 40, 1, "min"),
        "number.mpc_heating_tapwater_max": _n("Hottest tank", 60, 45, 75, 1, "°C"),
        "number.mpc_heating_tapwater_grens": _n("Lukewarm limit", 42, 35, 50, .5, "°C"),
    },
}
ALL = {entity: {**definition, "group": group} for group, items in GROUPS.items() for entity, definition in items.items()}
PREFERENCE = {**_n("Room preference", 0, 0, 25, .5, "°C"), "group": "goals"}         # 0 = the room follows its own thermostat


def definition(entity):
    """What is known about a control, or None."""
    if isinstance(entity, str) and re.fullmatch(re.escape(ZONE_PREF) + r"[a-z0-9_]{1,60}", entity):
        return PREFERENCE
    return ALL.get(entity) if isinstance(entity, str) else None


def check(entity, value):
    """``value`` as the control keeps it: a number, "on"/"off", one of its options or HH:MM:SS."""
    what = definition(entity)
    if what is None:
        raise ControlError(f"{str(entity)[:80]} is not a control of HeatMind")
    kind = entity.split(".")[0]
    if kind == "number":
        try:
            number = math.nan if isinstance(value, bool) else float(value)
        except (TypeError, ValueError):
            number = math.nan
        if not math.isfinite(number):
            raise ControlError(f"{entity} needs a number")
        if not what["min"] <= number <= what["max"]:
            raise ControlError(f"{entity} must be between {what['min']:g} and {what['max']:g}")
        return number
    if kind == "switch":
        value = {True: "on", False: "off"}.get(value, value) if isinstance(value, bool) else value
        if value not in ("on", "off"):
            raise ControlError(f"{entity} is on or off")
        return value
    if kind == "select":
        if value not in what["options"]:
            raise ControlError(f"{entity} has no option {value!r}; it has {', '.join(what['options'])}")
        return value
    found = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?", value) if isinstance(value, str) else None
    if not found:
        raise ControlError(f"{entity} needs a time like 07:30")
    return ":".join(part or "00" for part in found.groups())


def attributes(entity):
    """The attributes the control has in Home Assistant."""
    what = definition(entity) or {}
    out = {k: what[k] for k in ("min", "max", "step", "options") if k in what}
    return {**out, "unit_of_measurement": what["unit"]} if "unit" in what else out
