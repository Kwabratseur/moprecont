"""The houses a simulation can run in: standard ones, your own, and a copy of a real one.

A house is one JSON document: rooms (heated or not, with a sensor or not), how fast they lose heat, what
heats them, and what stands in the house: heat pump, solar panels, battery, car. The simulated house of the
app (``bench.local_house``) and the replay (``bench.replay --house``) both read it.

``normalize`` checks a document and fills in what is missing from the floor area and the insulation,
``facts`` tells what the house needs on a cold day, ``from_heatmind`` turns the ``mpc.json`` of a HeatMind
into a house: its rooms, their neighbours and the building model it learned.

Nothing here leaves the computer. A copy of a real house holds its room names, so it is only ever written
to the data folder of the app.
"""
import copy
import hashlib
import json
import math
import re
import time

import numpy as np

from moprecont.house import slug

SCHEMA = 1
LANGS = ("en", "nl")
TYPES = {"apartment": ("appartement", .6), "terraced": ("tussenwoning", 1.0), "corner": ("hoekwoning", 1.2),
         "semi": ("twee_onder_een", 1.2), "detached": ("vrijstaand", 1.45)}
HEATING = ("radiator", "floor", "convector")
# per level of insulation (1 poor .. 4 very good): facade W/K per m2 of floor area, ground floor and roof W/K per m2,
# and the water temperature the radiators were chosen for
INSULATION = {1: (2.2, .35, 1.2, 55.0), 2: (1.4, .20, .5, 50.0), 3: (.85, .10, .25, 45.0), 4: (.5, .06, .15, 40.0)}
INSULATION_OF = {v: k for k, v in INSULATION.items()}
FLOOR_WATER = 35.0
AIR = 0.33                      # Wh/(m3 K)
COLD, SPREAD = -10.0, 2.5       # the cold day of ``facts``; mean water temperature is this much under the supply
DEMO_USE_KWH = 5183.0           # what the synthetic household uses in a year
MAX_ROOMS, MAX_BYTES = 24, 64_000

LIMITS = {"year": (1600, 2100), "insulation": (1, 4), "ground_w_k": (0, 500), "window_sun_w": (0, 10_000),
          "vent_m3h": (0, 2000), "use_kwh": (0, 50_000), "heat_pump_kw": (1, 60), "pv_kwp": (0, 60),
          "battery_kwh": (0, 200), "battery_kw": (0, 60), "car_kwh": (0, 200), "car_kw": (0, 22),
          "fuse_a": (10, 160), "phases": (1, 3)}
ROOM_LIMITS = {"floor": (-2, 9), "area": (1, 500), "loss_w_k": (0, 500), "strength_w_k": (0, 2000), "wish": (5, 28),
               "sun": (0, 1000), "mass_mj": (.05, 100), "gain_w": (-2000, 2000), "offset_k": (-3, 3)}
MODEL_LIMITS = {"Cm": (1, 1000), "Hm": (1, 5000), "K": (0, 1000), "Hc": (0, 500), "Kv": (0, 500), "H_slab": (0, 2000),
                "kI": (0, 3), "eta": (.1, .8), "lift": (0, 30), "standby": (0, 500), "q_loss": (0, 3000),
                "attic": (0, 1), "sun_to_mass": (0, 1)}
PER_FLOOR = ("Cm", "Hm", "K")
DEVICES = ("hot_water", "ventilation", "cooling")


class HouseDocError(ValueError):
    """The document does not describe a house that can be simulated."""


def _num(value, key, lo, hi, integer=False, default=None):
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi \
            or integer and value != int(value):
        raise HouseDocError(f"{key} must be {'a whole number' if integer else 'a number'} from {lo:g} to {hi:g}")
    return int(value) if integer else round(float(value), 4)


def _name(value, key, limit=60):
    value = " ".join(value.split()) if isinstance(value, str) else ""
    if not value or len(value) > limit:
        raise HouseDocError(f"{key} needs a name of at most {limit} characters")
    return value


def _room(raw, i):
    if not isinstance(raw, dict):
        raise HouseDocError("a room must be an object")
    name = _name(raw.get("name"), f"room {i + 1}", 40)
    unknown = set(raw) - {"name", "heated", "measured", "heating", "neighbours", "shower", *ROOM_LIMITS}
    if unknown:
        raise HouseDocError(f"{name}: unknown field {sorted(unknown)[0]}")
    out = {"name": name, "heated": raw.get("heated", True), "measured": raw.get("measured", True), "shower": raw.get("shower", False)}
    if any(type(out[k]) is not bool for k in ("heated", "measured", "shower")):
        raise HouseDocError(f"{name}: heated, measured and shower are true or false")
    out["measured"] = out["measured"] or out["heated"]              # a thermostat measures
    out["heating"] = raw.get("heating") or "radiator"
    if out["heating"] not in HEATING:
        raise HouseDocError(f"{name}: heating must be one of {', '.join(HEATING)}")
    for key, (lo, hi) in ROOM_LIMITS.items():
        value = _num(raw.get(key), f"{name}: {key}", lo, hi, integer=key == "floor")
        if value is not None:
            out[key] = value
    out.setdefault("floor", 0)
    out.setdefault("area", 15.0)
    out.setdefault("wish", 20.0 if out["heated"] else 18.0)
    near = raw.get("neighbours") or []
    if not isinstance(near, list) or any(not isinstance(n, str) for n in near):
        raise HouseDocError(f"{name}: neighbours must be a list of room names")
    out["neighbours"] = near
    return out


def _model(raw, floors):
    """What a real house taught its HeatMind; floors that no longer exist fall away."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - set(MODEL_LIMITS) - {"curve"}:
        raise HouseDocError("model has unknown fields")
    out = {}
    for key, (lo, hi) in MODEL_LIMITS.items():
        if raw.get(key) is None:
            continue
        if key in PER_FLOOR:
            if not isinstance(raw[key], dict):
                raise HouseDocError(f"model.{key} is one value per floor")
            out[key] = {str(f): _num(raw[key].get(str(f)), f"model.{key}", lo, hi) for f in floors if raw[key].get(str(f)) is not None}
        else:
            out[key] = _num(raw[key], f"model.{key}", lo, hi)
    if raw.get("curve") is not None:
        if not isinstance(raw["curve"], list) or len(raw["curve"]) != 3:
            raise HouseDocError("model.curve has three numbers")
        out["curve"] = [_num(v, "model.curve", -100, 100) for v in raw["curve"]]
    return out


def _devices(raw, rooms):
    """What else HeatMind can control here, only what there is: {hot_water, ventilation, cooling: True, blinds: a room}."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {*DEVICES, "blinds"}:
        raise HouseDocError(f"devices are {', '.join(DEVICES)} and blinds")
    if any(type(raw.get(name, False)) is not bool for name in DEVICES) or not isinstance(raw.get("blinds") or "", str):
        raise HouseDocError(f"{', '.join(DEVICES)} are true or false, and blinds is the name of a room")
    room = next((r["name"] for r in rooms if raw.get("blinds") and slug(r["name"]) == slug(raw["blinds"])), None)
    return {**{name: True for name in DEVICES if raw.get(name)}, **({"blinds": room} if room else {})}        # the room can be gone


def normalize(raw):
    """The complete document, or HouseDocError with what is wrong. Missing sizes are estimated."""
    if not isinstance(raw, dict):
        raise HouseDocError("a house must be a JSON object")
    try:
        size = len(json.dumps(raw))
    except (TypeError, ValueError):
        raise HouseDocError("a house must be a JSON object") from None
    if size > MAX_BYTES:
        raise HouseDocError("this house is too large")
    unknown = set(raw) - {"schema", "id", "name", "type", "rooms", "model", "source", "devices", *LIMITS}
    if unknown:
        raise HouseDocError(f"unknown field {sorted(unknown)[0]}")
    if raw.get("schema", SCHEMA) != SCHEMA:
        raise HouseDocError("this house was made by a newer version")
    out = {"schema": SCHEMA, "id": raw.get("id") or "own", "name": _name(raw.get("name"), "the house"),
           "source": raw.get("source") or "own", "type": raw.get("type") or "terraced"}
    if not isinstance(out["id"], str) or not re.fullmatch(r"[a-z0-9_-]{1,64}", out["id"]):
        raise HouseDocError("id has characters that are not allowed")
    if out["source"] not in ("standard", "own", "heatmind"):
        raise HouseDocError("source must be standard, own or heatmind")
    if out["type"] not in TYPES:
        raise HouseDocError(f"type must be one of {', '.join(TYPES)}")
    for key, (lo, hi) in LIMITS.items():
        value = _num(raw.get(key), key, lo, hi, integer=key in ("year", "insulation", "phases"))
        if value is not None:
            out[key] = value
    if out.get("phases") == 2:
        raise HouseDocError("phases must be 1 or 3")
    rooms = raw.get("rooms")
    if not isinstance(rooms, list) or not 1 <= len(rooms) <= MAX_ROOMS:
        raise HouseDocError(f"a house has 1 to {MAX_ROOMS} rooms")
    out["rooms"] = rooms = [_room(r, i) for i, r in enumerate(rooms)]
    if not any(r["heated"] for r in rooms):
        raise HouseDocError("at least one room needs a thermostat")
    ids = [slug(r["name"]) for r in rooms]
    twice = next((r["name"] for r, i in zip(rooms, ids) if ids.count(i) > 1), None)
    if twice:
        raise HouseDocError(f"two rooms are called {twice}")
    if sum(r["shower"] for r in rooms) > 1:
        raise HouseDocError("only one room can have the shower")
    by_id = dict(zip(ids, rooms))
    pairs = {tuple(sorted((slug(r["name"]), slug(n)))) for r in rooms for n in r["neighbours"]
             if slug(n) in by_id and slug(n) != slug(r["name"])}      # one side is enough; a room that is gone falls away
    for r, i in zip(rooms, ids):
        r["neighbours"] = [by_id[n]["name"] for n in ids if tuple(sorted((i, n))) in pairs]
    out.setdefault("year", 1985)
    out.setdefault("insulation", 1 if out["year"] < 1975 else 2 if out["year"] < 1995 else 3 if out["year"] < 2015 else 4)
    for key, value in {"fuse_a": 25.0, "phases": 3, "heat_pump_kw": 6.0, "pv_kwp": 0.0, "battery_kwh": 0.0, "car_kwh": 0.0,
                       "use_kwh": 3000.0}.items():
        out.setdefault(key, value)
    out.setdefault("battery_kw", round(out["battery_kwh"] / 2, 1))
    out.setdefault("car_kw", 11.0 if out["phases"] == 3 else 7.4)
    if out["battery_kwh"] and not out["battery_kw"]:
        raise HouseDocError("a battery needs a power of more than 0 kW")
    if out["car_kwh"] and out["car_kw"] < 1.4:
        raise HouseDocError("a car needs a charger of at least 1.4 kW")
    model = _model(raw.get("model"), sorted({r["floor"] for r in rooms}))
    if model:
        out["model"] = model
    devices = _devices(raw.get("devices"), rooms)
    if devices:                                            # without any the document is the same as before they existed
        out["devices"] = devices
    return estimate(out)


def estimate(house, again=()):
    """Fill the missing sizes from the floor area and the insulation; ``again`` names fields to estimate anew."""
    rooms, area = house["rooms"], sum(r["area"] for r in house["rooms"])
    facade, ground, _, water = INSULATION[house["insulation"]]
    low = min(r["floor"] for r in rooms)
    for key in again:
        house.pop(key, None)
        for r in rooms:
            r.pop(key, None)
    house.setdefault("ground_w_k", round((.1 if house["type"] == "apartment" else 1.0) * ground
                                         * sum(r["area"] for r in rooms if r["floor"] == low), 1))
    house.setdefault("vent_m3h", float(np.clip(round(area), 60, 400)))
    house.setdefault("window_sun_w", float(round(6.8 * area)))
    for r in rooms:
        r.setdefault("loss_w_k", round(facade * TYPES[house["type"]][1] * r["area"], 1))
        r.setdefault("sun", r["area"])
    for r, watts in zip(rooms, cold_day(house)):
        supply = FLOOR_WATER if r["heating"] == "floor" else water
        r.setdefault("strength_w_k", round(1.25 * max(watts, 20.0 * r["area"]) / max(supply - SPREAD - r["wish"], 5.0), 1)
                     if r["heated"] else 0.0)
    return house


def renovate(house, insulation=None, kind=None):
    """The same house, better or worse insulated or of another type: every loss changes in proportion, so what
    somebody filled in or HeatMind learned keeps its shape. The radiators stay as they are, as in a real house."""
    house = copy.deepcopy(house)
    old, new = INSULATION[house["insulation"]], INSULATION[_num(insulation, "insulation", 1, 4, integer=True, default=house["insulation"])]
    if kind is not None and kind not in TYPES:
        raise HouseDocError(f"type must be one of {', '.join(TYPES)}")
    kind = kind or house["type"]
    facade = new[0] / old[0] * TYPES[kind][1] / TYPES[house["type"]][1]
    flat = {True: .1, False: 1.0}
    ground = new[1] / old[1] * flat[kind == "apartment"] / flat[house["type"] == "apartment"]
    for r in house["rooms"]:
        r["loss_w_k"] = round(min(r["loss_w_k"] * facade, ROOM_LIMITS["loss_w_k"][1]), 1)
    house["ground_w_k"] = round(min(house["ground_w_k"] * ground, LIMITS["ground_w_k"][1]), 1)
    if (house.get("model") or {}).get("Hc") is not None:
        house["model"]["Hc"] = round(house["model"]["Hc"] * new[2] / old[2], 2)
    house.update(insulation=INSULATION_OF[new], type=kind)
    return normalize(house)


def cold_day(house):
    """The heat (W) every room needs to stay at its wish when it is COLD outside, 0 for a room without
    thermostat. Rooms share heat through walls and floors, so a warm bathroom next to cool bedrooms needs more
    than its own facade loses."""
    rooms, learned = house["rooms"], house.get("model") or {}
    levels = sorted({r["floor"] for r in rooms})
    n, top = len(rooms), levels[-1]
    G = np.zeros((n + len(levels), n + len(levels)))                   # rooms, then the mass of every floor

    def link(a, b, g):
        G[a, b] -= g
        G[b, a] -= g
        G[a, a] += g
        G[b, b] += g

    def of(key, level, usual):
        return (learned.get(key) or {}).get(str(level), usual)
    out = np.zeros(len(G))                                             # to the cold
    at = {r["name"]: i for i, r in enumerate(rooms)}
    for i, r in enumerate(rooms):
        out[i] = r["loss_w_k"] + AIR * house["vent_m3h"] / n + (_roof(house) if r["floor"] == top else 0.0)
        link(i, n + levels.index(r["floor"]), of("Hm", r["floor"], 120.0))
        for other in r["neighbours"]:
            j = at[other]
            if j > i:
                link(i, j, of("K", r["floor"], 25.0) if rooms[j]["floor"] == r["floor"] else learned.get("Kv", 15.0))
    for f in range(len(levels) - 1):
        link(n + f, n + f + 1, learned.get("H_slab", 60.0))
    out[n] += house["ground_w_k"]
    A = G + np.diag(out)
    held = np.array([r["heated"] for r in rooms] + [False] * len(levels))
    T = np.array([r["wish"] - COLD for r in rooms] + [0.0] * len(levels))
    free = ~held
    T[free] = np.linalg.solve(A[np.ix_(free, free)], -A[np.ix_(free, held)] @ T[held])
    return [float(q) if warm else 0.0 for q, warm in zip(A @ T, held[:n])]


def _roof(house):
    """Heat loss of one top-floor room to the attic (W/K)."""
    learned = (house.get("model") or {}).get("Hc")
    if learned is not None:
        return learned
    top = max(r["floor"] for r in house["rooms"])
    under = [r["area"] for r in house["rooms"] if r["floor"] == top]
    u = INSULATION[house["insulation"]][2] * (.2 if house["type"] == "apartment" else 1.0)
    return round(u * sum(under) / len(under), 2)


def loss(house):
    """Heat loss of the whole house (W/K): facade, ground floor, roof and ventilation."""
    top = max(r["floor"] for r in house["rooms"])
    return sum(r["loss_w_k"] for r in house["rooms"]) + house["ground_w_k"] + AIR * house["vent_m3h"] \
        + _roof(house) * sum(r["floor"] == top for r in house["rooms"])


def facts(house):
    """What the sizes mean on a cold day, for the page."""
    rooms = house["rooms"]
    heated = [r for r in rooms if r["heated"]]
    wish = sum(r["wish"] * r["area"] for r in heated) / sum(r["area"] for r in heated)
    total, watts = loss(house), cold_day(house)
    need = sum(watts)
    # the emitter that has to work hardest decides how warm the water must be
    water = max((r["wish"] + SPREAD + q / r["strength_w_k"] for r, q in zip(rooms, watts) if r["heated"] and r["strength_w_k"] and q > 0),
                default=None)
    return {"rooms": len(rooms), "heated": len(heated), "unmeasured": sum(not r["measured"] for r in rooms),
            "floors": len({r["floor"] for r in rooms}), "area": round(sum(r["area"] for r in rooms), 1),
            "loss_w_k": round(total), "cold_c": COLD, "need_kw": round(need / 1000, 1),
            "water_c": None if water is None else round(water),
            "coldest_c": round(wish - (wish - COLD) * house["heat_pump_kw"] * 1000 / need) if need > 0 else None}


def digest(house):
    return hashlib.sha256(json.dumps(house, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------ what the engine and the simulation need
def ordered(house):
    """The rooms as the engine numbers them: with a thermostat first."""
    return [r for r in house["rooms"] if r["heated"]] + [r for r in house["rooms"] if not r["heated"]]


def car_wiring(house):
    """(phases, amps per phase) of the charger."""
    phases = 3 if house["car_kw"] > 7.4 and house["phases"] == 3 else 1
    return phases, round(house["car_kw"] * 1000 / (phases * 230.0), 1)


def devices(house):
    """The devices of this house as the settings of a replay (moprecont.simcase)."""
    there, volume = house.get("devices") or {}, 2.6 * sum(r["area"] for r in house["rooms"])
    out = {name: {"enabled": True} for name, key in (("dhw", "hot_water"), ("ventilation", "ventilation"), ("cooling", "cooling")) if there.get(key)}
    if "ventilation" in out:                               # the usual position of the fan gives the usual fresh air
        out["ventilation"].update(qv_per_pct=round(max(house["vent_m3h"], 30.0) / 35.0, 3), volume=round(volume), infiltration=round(.17 * volume))
    if there.get("blinds"):
        out["blinds"] = {"enabled": True, "zone": slug(there["blinds"])}
    return out


def engine_config(house, base):
    """The HeatMind configuration of this house; ``base`` has the sensors every simulated house has."""
    cfg, learned = copy.deepcopy(base), house.get("model") or {}
    sun, area = sum(r["sun"] for r in house["rooms"]), sum(r["area"] for r in house["rooms"])
    cfg["rooms"] = []
    for r in ordered(house):
        rid = slug(r["name"])
        room = {"name": r["name"], "floor": r["floor"], "controlled": r["heated"], "envelope": r["loss_w_k"],
                "oppervlak_m2": r["area"], "solar": r["sun"] / sun if sun else 0.0, "internal": r["area"] / area,
                "emitter_types": [r["heating"]], "neighbours": r["neighbours"], "shower": r["shower"]}
        if r["heated"]:
            room.update(climate=f"climate.{rid}", emitter=r["strength_w_k"])
        else:
            if r["measured"]:
                room["sensor"] = f"sensor.{rid}_temperature"
            if r["strength_w_k"]:
                room.update(passive=True, emitter=r["strength_w_k"])
        cfg["rooms"].append(room)
    cfg["house"] = {"floor_envelope": house["ground_w_k"], "calibration": 1.0, "construction_year": house["year"],
                    "typology": TYPES[house["type"]][0], **({"sun_to_mass": learned["sun_to_mass"]} if learned.get("sun_to_mass") else {})}
    cfg.update(main_fuse_a=house["fuse_a"], main_phases=house["phases"], battery_capacity_kwh=house["battery_kwh"] or None,
               battery_max_w=house["battery_kw"] * 1000.0)
    if not house["battery_kwh"]:
        for key in [k for k in cfg if k.startswith("battery_")]:
            cfg.pop(key)
    if house["car_kwh"]:
        phases, amps = car_wiring(house)
        cfg["extras"]["ev"].update(capacity_kwh=house["car_kwh"], phases=phases, max_a=amps)
    else:
        cfg["extras"].pop("ev", None)
    return cfg


def apply_model(eng, house):
    """Give the engine the model of this house, as if the nightly fit had just found it."""
    from moprecont.core import mpc_core as mc
    p, plant, rooms, learned = eng._p, eng._plant, ordered(house), house.get("model") or {}
    p["Hc"][:] = _roof(house)
    for i, r in enumerate(rooms):
        if r.get("mass_mj") is not None:
            p["Cz"][i] = r["mass_mj"] * 1e6
        p["b"][i] = r.get("gain_w", 0.0)
    for key in PER_FLOOR:
        for f, level in enumerate(mc.FLOOR_LEVELS):
            value = (learned.get(key) or {}).get(str(level))
            if value is not None:
                p[key][f] = value * (1e6 if key == "Cm" else 1.0)
    for key in ("Kv", "H_slab", "kI"):
        if learned.get(key) is not None:
            p[key][:] = learned[key]
    # the engine knows the sun from the panels: this much of their power comes in through the windows
    p["g"] *= house["window_sun_w"] / (house["pv_kwp"] * 1000.0) if house["pv_kwp"] else 0.0
    plant["q_max"] = house["heat_pump_kw"] * 1000.0
    for key in ("eta", "lift", "standby", "q_loss"):
        if learned.get(key) is not None:
            plant[key] = learned[key]
    if learned.get("curve"):
        plant["stooklijn"] = list(learned["curve"])
    offsets = [r.get("offset_k") for r in rooms if r["heated"]]
    if any(v is not None for v in offsets):
        plant["th_offset"] = [mc.THERMOSTAT_OFFSET if v is None else v for v in offsets]


# ------------------------------------------------------------------ a real house, from what HeatMind publishes
def _last_number(values):
    return next((float(v) for v in reversed(values or []) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)), None)


def _finite(*values):
    return next((float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)), None)


def _within(value, limits):
    return None if value is None else round(float(np.clip(value, *limits)), 4)


def sun_curves(hour):
    """(panels, windows) in kW per m2 of south-facing surface under a clear sky, for hours since 1 January.

    Panels tilt 35 degrees, windows stand upright: in winter the low sun shines almost straight into them."""
    hour = np.asarray(hour, float)
    dec = -.4091 * np.cos(2 * np.pi * (hour / 24.0 + 10) / 365.0)
    lat, turn = math.radians(52), (hour % 24 - 12) / 12 * np.pi
    up = np.clip(math.sin(lat) * np.sin(dec) + math.cos(lat) * np.cos(dec) * np.cos(turn), 0, None)
    south = np.clip(math.sin(lat) * np.cos(dec) * np.cos(turn) - math.cos(lat) * np.sin(dec), 0, None)     # onto a south wall
    beam = np.where(up > .01, 1.353 * .7 ** (np.clip(up, .01, None) ** -.678), 0.0)
    tilt = math.radians(35)
    return beam * (up * math.cos(tilt) + south * math.sin(tilt)) + .1 * up, beam * south + .05 * up


def _exact(model, rooms, house, learned):
    """Put the complete model of ``model.json`` over what ``mpc.json`` showed of it: that is rounded, and shows the sun
    only while it shines. ``rooms``: {room id: room}."""
    params, plant = model.get("params") or {}, model.get("plant") or {}
    inputs, stands = model.get("inputs") or {}, model.get("equipment") or {}
    listed = [r for r in model["rooms"] if isinstance(r, dict)]
    ids = {r.get("id"): rooms[r["id"]]["name"] for r in listed if r.get("id") in rooms}
    first = lambda key: _finite(*(params.get(key) or [])[:1])
    count = {True: 0, False: 0}
    for i, r in enumerate(listed):
        heated = bool(r.get("controlled"))
        nth, count[heated] = count[heated], count[heated] + 1
        room = rooms.get(r.get("id"))
        if room is None:
            continue
        at = lambda values, n: _finite(values[n]) if isinstance(values, list) and n < len(values) else None
        sun, mass = at(params.get("g"), i), at(params.get("Cz"), i)
        for key, value in {"mass_mj": mass and mass / 1e6, "gain_w": at(params.get("b"), i), "sun": sun and sun * 100,
                           "loss_w_k": _finite(r.get("envelope")), "area": _finite(r.get("area")),
                           "strength_w_k": at(plant.get("UA" if heated else "UA_p"), nth),
                           "offset_k": at(plant.get("th_offset"), nth) if heated else None}.items():
            if value is not None:
                room[key] = _within(value, ROOM_LIMITS[key])
        kinds = r.get("emitter_types") or []
        room["heating"] = next((k for k in ("floor", "convector") if k in kinds), "radiator")
        room["shower"] = bool(r.get("shower"))
        room["neighbours"] = [ids[n] for n in r.get("neighbours") or [] if n in ids]
    for key in PER_FLOOR:
        values = params.get(key) or []
        for level, value in zip(model.get("floors") or [], values):
            if _finite(value) is not None:
                learned.setdefault(key, {})[str(int(level))] = _within(value / (1e6 if key == "Cm" else 1), MODEL_LIMITS[key])
    for key in ("Kv", "H_slab", "Hc", "kI"):
        if first(key) is not None:
            learned[key] = _within(first(key), MODEL_LIMITS[key])
    if inputs.get("internal") is False:                                  # its heat is part of the constant gain of the rooms
        learned["kI"] = 0.0
    built = model.get("building") or {}
    learned["attic"] = 1.0 if built.get("attic") else 0.0
    if _finite(built.get("sun_to_mass")):
        learned["sun_to_mass"] = _within(built["sun_to_mass"], (0, 1))
    if first("H_floor") is not None:
        house["ground_w_k"] = _within(first("H_floor"), LIMITS["ground_w_k"])
    if _finite(built.get("year")):
        house["year"] = int(np.clip(built["year"], *LIMITS["year"]))
    house["type"] = next((k for k, v in TYPES.items() if v[0] == built.get("typology")), "terraced")
    # the sun through the windows, for every watt the panels give
    hours = plant.get("sol_ratio_h") if inputs.get("sun_measured") else None
    ratio = float(np.mean([_finite(v) or 0.0 for v in hours[10:16]])) if isinstance(hours, list) and len(hours) == 24 else \
        _finite(plant.get("sol_ratio")) or 1.0 if inputs.get("sun_measured") else 1.0
    if params.get("g") and house.get("pv_kwp"):
        house["window_sun_w"] = _within(sum(_finite(v) or 0.0 for v in params["g"]) * ratio * house["pv_kwp"] * 1000, LIMITS["window_sun_w"])
    if _finite(stands.get("battery_kwh")):
        house["battery_kwh"] = _within(stands["battery_kwh"], LIMITS["battery_kwh"])
        watts = max(_finite(stands.get("battery_charge_w")) or 0.0, _finite(stands.get("battery_discharge_w")) or 0.0)
        house["battery_kw"] = _within(watts / 1000 or house["battery_kwh"] / 4, (.1, 60))
    if house.get("car_kwh") and _finite(stands.get("car_kwh")):
        house["car_kwh"] = _within(stands["car_kwh"], (1, 200))
        house["car_kw"] = _within((_finite(stands.get("car_max_a")) or 16) * (_finite(stands.get("car_phases")) or 1) * .23, (1.4, 22))
    if _finite(stands.get("fuse_a")):
        house["fuse_a"] = _within(stands["fuse_a"], LIMITS["fuse_a"])
        house["phases"] = 3 if (_finite(stands.get("phases")) or 3) >= 2 else 1


def room_names(mpc):
    """{room id: the name that room gets in the copied house}, in the order of the plan. Two rooms never share a name."""
    out, seen = {}, {}
    for z in [*(mpc.get("zones") or []), *(mpc.get("uncontrolled") or [])]:
        label = " ".join(str(z.get("name") or z.get("id")).split())[:36] or f"Room {len(out) + 1}"
        seen[slug(label)] = n = seen.get(slug(label), 0) + 1
        out[z.get("id") or z.get("name")] = f"{label} {n}" if n > 1 else label
    return out


def from_heatmind(mpc, name="My house", model=None):
    """A house from ``mpc.json``, exact with ``model.json`` next to it. Returns (house, notes): notes name what HeatMind
    does not publish and was guessed."""
    if not isinstance(mpc, dict) or not isinstance(mpc.get("zones"), list) or not mpc["zones"]:
        raise HouseDocError("HeatMind has not published a plan yet")
    net, notes = mpc.get("network") or {}, []
    nodes = [n for n in net.get("nodes") or [] if isinstance(n, dict) and not str(n.get("zid", "")).startswith("mass")]
    of = {n.get("zid"): n for n in nodes}
    of.update({n.get("name"): n for n in nodes if n.get("name") not in of})
    plant = (mpc.get("model") or {}).get("plant") or {}
    strengths, passive = list(plant.get("UA") or []), list(plant.get("UA_p") or [])
    now, nz = mpc.get("now_values") or {}, (mpc.get("now_values") or {}).get("zones") or {}
    found, rooms, by_id, names = {}, [], {}, room_names(mpc)
    for heated, group in ((True, mpc["zones"]), (False, mpc.get("uncontrolled") or [])):
        for i, z in enumerate(group):
            node = of.get(z.get("id")) or of.get(z.get("name")) or {}
            day = [v for v in (z.get("sp") or [])[-96:] if _finite(v) is not None]           # the highest of a day: not the night
            wish = max(day) if day else _finite((nz.get(z.get("id")) or nz.get(z.get("name")) or {}).get("sp"))
            ua = strengths if heated else passive
            room = {"name": names[z.get("id") or z.get("name")], "heated": heated, "measured": heated or _last_number(z.get("T")) is not None,
                    "floor": int(_finite(node.get("level"), node.get("floor"), z.get("level"), 0)), "neighbours": [],
                    "strength_w_k": _within(_finite(ua[i] if i < len(ua) else None), ROOM_LIMITS["strength_w_k"]) if heated or i < len(ua) else 0.0,
                    "mass_mj": _within(_finite(node.get("C")), ROOM_LIMITS["mass_mj"])}
            if wish is not None and heated:
                room["wish"] = _within(wish, ROOM_LIMITS["wish"])
            inputs = node.get("inputs") or {}
            room["gain_w"] = _within(_finite(inputs.get("constant (b)")), ROOM_LIMITS["gain_w"])
            room["sun"] = _within(_finite(inputs.get("zon")), ROOM_LIMITS["sun"])
            if node:
                found[node.get("id")] = room
            rooms.append({k: v for k, v in room.items() if v is not None})
            by_id[z.get("id") or z.get("name")] = rooms[-1]
            if node:
                found[node["id"]] = rooms[-1]
    level = {n.get("id"): n.get("level", n.get("floor", 0)) for n in net.get("nodes") or [] if isinstance(n, dict)}
    model_, house = {}, {}
    for e in net.get("edges") or []:
        a, b, g, kind = e.get("a"), e.get("b"), _finite(e.get("G")), e.get("kind")
        room = found.get(a)
        if g is None:
            continue
        if kind == "gevel/ramen" and room is not None:
            room["loss_w_k"] = _within(g, ROOM_LIMITS["loss_w_k"])
        elif kind in ("binnen", "vloer/plafond") and room is not None and b in found:
            room["neighbours"].append(found[b]["name"])
            if kind == "binnen":
                model_.setdefault("K", {})[str(room["floor"])] = _within(g, MODEL_LIMITS["K"])
            else:
                model_["Kv"] = _within(g, MODEL_LIMITS["Kv"])
        elif kind == "lucht-massa" and room is not None:
            model_.setdefault("Hm", {})[str(room["floor"])] = _within(g, MODEL_LIMITS["Hm"])
        elif kind in ("plafond", "dak"):
            model_["Hc"] = _within(g, MODEL_LIMITS["Hc"])
        elif kind == "vloer tussen":
            model_["H_slab"] = _within(g, MODEL_LIMITS["H_slab"])
        elif kind == "kruipruimte":
            house["ground_w_k"] = _within(g, LIMITS["ground_w_k"])
    for n in net.get("nodes") or []:
        if str(n.get("zid", "")).startswith("mass") and _finite(n.get("C")):
            model_.setdefault("Cm", {})[str(level[n["id"]])] = _within(n["C"], MODEL_LIMITS["Cm"])
    for key, source in (("eta", "eta"), ("lift", "lift"), ("standby", "standby"), ("q_loss", "q_loss")):
        value = _within(_finite(plant.get(source)), MODEL_LIMITS[key])
        if value is not None:
            model_[key] = value
    curve = plant.get("stooklijn")
    if isinstance(curve, list) and len(curve) == 3 and all(_finite(v) is not None for v in curve):
        model_["curve"] = [_within(v, (-100, 100)) for v in curve]
    if not nodes:
        notes.append("model")

    battery, ev = mpc.get("battery") or {}, mpc.get("ev_charge") or {}
    past, future = mpc.get("past") or {}, mpc.get("future") or {}
    hist = (mpc.get("energy") or {}).get("hist") or {}
    house["heat_pump_kw"] = _within((_finite(plant.get("q_max")) or 6000.0) / 1000, LIMITS["heat_pump_kw"])
    house["battery_kwh"] = _within(_finite(battery.get("cap_kwh"), mpc.get("battery_kwh")) or 0.0, LIMITS["battery_kwh"])
    if house["battery_kwh"]:
        seen_w = max((abs(v) for v in hist.get("battery") or [] if _finite(v) is not None), default=0.0)
        house["battery_kw"] = _within(max(math.ceil(seen_w / 500) / 2, round(house["battery_kwh"] / 4, 1)), LIMITS["battery_kw"])
        notes.append("battery_kw")
    speed = ev.get("speed") or {}
    per_pct = _finite(speed.get("kwh_per_pct"))
    house["car_kwh"] = _within(round(per_pct * (100 if speed.get("learned") else 90)) if per_pct else 60.0 if ev.get("soc") is not None else 0.0, LIMITS["car_kwh"])
    if house["car_kwh"]:
        house["car_kw"] = _within((_finite(speed.get("full_w")) or 11_000.0) / 1000, (1.4, 22))
        if not per_pct:
            notes.append("car_kwh")
    # the panels show their size only when the sun shines: the best hour against a clear sky at that moment
    peak, step = 0.0, _finite(mpc.get("step_s")) or 900.0
    for series, t0 in ((past.get("pv"), mpc.get("t_past0")), (future.get("pv"), mpc.get("t_now"))):
        for i, w in enumerate(series or []):
            w = _finite(w)
            if w and w > 50 and _finite(t0):
                t = time.gmtime(t0 + i * step)                       # the sun is due south about 20 minutes later than in London
                clear = float(sun_curves((t.tm_yday - 1) * 24 + t.tm_hour + t.tm_min / 60 + .35)[0])
                if clear > .15:
                    peak = max(peak, w / 850.0 / clear)
    house["pv_kwp"] = _within(round(peak * 2) / 2, LIMITS["pv_kwp"])
    notes.append("pv_kwp")
    load = [v for v in hist.get("rest") or [] if _finite(v) is not None]         # without heat pump and car
    if len(load) >= 96:
        house["use_kwh"] = _within(round(sum(load) / len(load) * 8.76, -2), LIMITS["use_kwh"])
    else:
        notes.append("use_kwh")
    exact = isinstance(model, dict) and isinstance(model.get("rooms"), list) and isinstance(model.get("params"), dict)
    if exact:
        _exact(model, by_id, house, learned=model_)
        notes = [n for n in notes if n in ("pv_kwp", "use_kwh")]
    else:
        notes += ["area", "window_sun_w"]
    vent = [v for v in (future.get("Qv") or []) if _finite(v) is not None]
    if vent:
        house["vent_m3h"] = _within(sum(vent) / len(vent), LIMITS["vent_m3h"])
    house.update(schema=SCHEMA, id="own", source="heatmind", name=name, rooms=rooms, model=model_)
    if not any(r.get("sun") for r in rooms):                         # published at night: no sun to divide
        for r in rooms:
            r.pop("sun", None)
    return normalize(house), notes


# ------------------------------------------------------------------ standard houses
def _r(en, nl, floor, area, near="", heated=True, measured=True, heating="radiator", wish=20.0, **more):
    return {"name": {"en": en, "nl": nl}, "floor": floor, "area": area, "near": near.split(), "heated": heated,
            "measured": measured, "heating": heating, "wish": wish, **more}


# ``near`` refers to rooms by their number in the list. The names are generic on purpose.
STANDARD = [
    {"id": "example", "name": {"en": "Example house", "nl": "Voorbeeldhuis"}, "type": "terraced", "year": 2005, "insulation": 3,
     "ground_w_k": 2.9, "window_sun_w": 645, "vent_m3h": 120, "use_kwh": DEMO_USE_KWH, "heat_pump_kw": 8.0, "pv_kwp": 4.3,
     "battery_kwh": 10.0, "battery_kw": 5.0, "car_kwh": 75.0, "car_kw": 11.0,
     "rooms": [_r("Living room", "Woonkamer", 0, 32, "1 2", wish=21.0, loss_w_k=14.8, strength_w_k=80),
               _r("Kitchen", "Keuken", 0, 14, wish=20.5, loss_w_k=11.6, strength_w_k=60),
               _r("Bedroom", "Slaapkamer", 1, 18, "3 4", wish=18.5, loss_w_k=10.0, strength_w_k=45),
               _r("Study", "Werkkamer", 1, 14, "4", loss_w_k=9.0, strength_w_k=40),
               _r("Bathroom", "Badkamer", 1, 8, heated=False, loss_w_k=6.0, shower=True)]},
    {"id": "apartment", "name": {"en": "Apartment from the seventies", "nl": "Appartement uit de jaren zeventig"},
     "type": "apartment", "year": 1974, "insulation": 2, "use_kwh": 1900, "heat_pump_kw": 4.0, "pv_kwp": 0, "battery_kwh": 0, "car_kwh": 0,
     "fuse_a": 25, "phases": 1,
     "rooms": [_r("Living room", "Woonkamer", 0, 28, "1 4", wish=20.5), _r("Kitchen", "Keuken", 0, 9, "4", heated=False),
               _r("Bedroom", "Slaapkamer", 0, 14, "3 4", wish=18.0), _r("Bathroom", "Badkamer", 0, 5, "4", wish=21.0, shower=True),
               _r("Hall", "Hal", 0, 6, heated=False, measured=False)]},
    {"id": "terraced", "name": {"en": "Terraced house from the eighties", "nl": "Rijtjeshuis uit de jaren tachtig"},
     "type": "terraced", "year": 1983, "insulation": 2, "use_kwh": 2900, "heat_pump_kw": 7.0, "pv_kwp": 3.5, "battery_kwh": 5.0, "battery_kw": 2.5,
     "car_kwh": 0,
     "rooms": [_r("Living room", "Woonkamer", 0, 32, "1 2 3", wish=20.5), _r("Kitchen", "Keuken", 0, 10, "2"),
               _r("Hall", "Hal", 0, 7, "6", heated=False, measured=False),
               _r("Large bedroom", "Grote slaapkamer", 1, 15, "4 5 6 7", wish=18.0), _r("Small bedroom", "Kleine slaapkamer", 1, 10, "6 7", wish=19.0),
               _r("Bathroom", "Badkamer", 1, 6, "6", wish=21.0, shower=True), _r("Landing", "Overloop", 1, 6, "7", heated=False, measured=False),
               _r("Attic", "Zolder", 2, 26, heated=False)]},
    {"id": "semi", "name": {"en": "Semi-detached house from the nineties", "nl": "Twee-onder-een-kap uit de jaren negentig"},
     "type": "semi", "year": 1996, "insulation": 3, "use_kwh": 3800, "heat_pump_kw": 9.0, "pv_kwp": 6.0, "battery_kwh": 10.0, "battery_kw": 5.0,
     "car_kwh": 64, "car_kw": 11.0,
     "rooms": [_r("Living room", "Woonkamer", 0, 38, "1 2 4", wish=21.0), _r("Kitchen", "Keuken", 0, 16, "2 3 5", wish=20.5),
               _r("Hall", "Hal", 0, 9, "7", heated=False), _r("Utility room", "Bijkeuken", 0, 8, heated=False),
               _r("Large bedroom", "Grote slaapkamer", 1, 18, "5 6 7 8", wish=18.0), _r("Second bedroom", "Tweede slaapkamer", 1, 13, "7 8", wish=19.0),
               _r("Bathroom", "Badkamer", 1, 9, "7", wish=21.5, shower=True), _r("Landing", "Overloop", 1, 8, "8", heated=False, measured=False),
               _r("Study in the attic", "Werkkamer op zolder", 2, 28, wish=20.0)]},
    {"id": "newbuild", "name": {"en": "New house with floor heating", "nl": "Nieuwbouw met vloerverwarming"},
     "type": "terraced", "year": 2022, "insulation": 4, "use_kwh": 3200, "heat_pump_kw": 5.0, "pv_kwp": 5.0, "battery_kwh": 10.0, "battery_kw": 5.0,
     "car_kwh": 60, "car_kw": 11.0,
     "rooms": [_r("Living kitchen", "Woonkeuken", 0, 48, "1 2 3", heating="floor", wish=21.0),
               _r("Hall", "Hal", 0, 8, "5", heated=False, measured=False),
               _r("Large bedroom", "Grote slaapkamer", 1, 17, "3 4 5 6", heating="floor", wish=19.0),
               _r("Small bedroom", "Kleine slaapkamer", 1, 11, "5 6", heating="floor", wish=20.0),
               _r("Bathroom", "Badkamer", 1, 8, "5", heating="floor", wish=22.0, shower=True),
               _r("Landing", "Overloop", 1, 6, "6", heated=False, measured=False),
               _r("Attic", "Zolder", 2, 30, heated=False)]},
    {"id": "farmhouse", "name": {"en": "Renovated farmhouse", "nl": "Verbouwde boerderij"},
     "type": "detached", "year": 1925, "insulation": 3, "use_kwh": 5200, "heat_pump_kw": 14.0, "pv_kwp": 12.0, "battery_kwh": 20.0, "battery_kw": 10.0,
     "car_kwh": 77, "car_kw": 11.0, "fuse_a": 35,
     "rooms": [_r("Living room", "Woonkamer", 0, 45, "1 2 6", wish=21.0, heating="floor"), _r("Kitchen", "Keuken", 0, 30, "2 3 5", wish=20.5, heating="floor"),
               _r("Hall", "Hal", 0, 12, "4 9", heated=False), _r("Barn", "Deel", 0, 40, "4", heated=False, measured=False),
               _r("Study", "Werkkamer", 0, 14), _r("Large bedroom", "Grote slaapkamer", 1, 22, "6 8 9", wish=18.0),
               _r("Second bedroom", "Tweede slaapkamer", 1, 16, "7 9", wish=18.5), _r("Third bedroom", "Derde slaapkamer", 1, 14, "8 9", wish=18.5),
               _r("Bathroom", "Badkamer", 1, 11, "9", wish=21.5, shower=True), _r("Landing", "Overloop", 1, 10, heated=False, measured=False)]},
]


def standard(lang="en"):
    """The standard houses in one language."""
    lang = lang if lang in LANGS else "en"
    out = []
    for raw in STANDARD:
        doc = {**copy.deepcopy(raw), "name": raw["name"][lang], "source": "standard"}
        names = [r["name"][lang] for r in raw["rooms"]]
        doc["rooms"] = [{**{k: v for k, v in r.items() if k != "near"}, "name": n, "neighbours": [names[int(i)] for i in r["near"]]}
                        for r, n in zip(copy.deepcopy(raw["rooms"]), names)]
        out.append(normalize(doc))
    return out


def example(lang="en"):
    return standard(lang)[0]


def load(path):
    """The house in this file, or None when nobody chose one."""
    try:
        with open(path, encoding="utf-8") as fh:
            return normalize(json.load(fh))
    except FileNotFoundError:
        return None
