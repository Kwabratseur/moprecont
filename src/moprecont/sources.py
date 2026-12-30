"""The heat source of the house: what it is, what it burns, what a kWh costs and how much heat it gives.

This module is the only place that knows the difference between a heat pump, a gas boiler, district heating
and an electric boiler. Everything else (the week of history, the nightly fit, the plan, the live heat balance,
the health check and every page) asks here, so a source works everywhere or nowhere.

Which source heats what comes from the house description (``house.heat_source`` / ``house.dhw_source``) or from a
list per end-use:

    "sources": [
        {"use": "space", "type": "gas_boiler", "eta": 0.92},
        {"use": "dhw",   "type": "electric"},
    ]

Types:
    heat_pump   heat = electricity x COP of the fitted plant (the default for both end-uses).
    gas_boiler  heat = gas x ``eta`` (default 0.92 of the upper heating value).
    district    heat = the heat meter (``eta`` 1.0), priced at the district-heat price.
    electric    resistive: heat = electricity, COP 1.

How the heat is known (``methods``), best first: a heat output sensor, the energy meter of the source (gas, heat or
electricity), the burner level in % of the rated power, the burner on/off, electric power x COP, and as last resort
the thermostats that ask for heat.
"""
import numpy as np

SOURCE_TYPES = ("heat_pump", "gas_boiler", "district", "electric")
END_USES = ("space", "dhw")
DEFAULT_ETA = {"heat_pump": None, "gas_boiler": 0.92, "district": 1.0, "electric": 1.0}
CARRIER = {"heat_pump": "electricity", "gas_boiler": "gas", "district": "heat", "electric": "electricity"}
# whose price a source follows: district heat has no market, it uses the same price field as gas
FUEL = {"heat_pump": "electricity", "gas_boiler": "gas", "district": "gas", "electric": "electricity"}
# what the setup form offers -> the type
MODELS = {"monoblock": "heat_pump", "split": "heat_pump", "ventilation_hp": "heat_pump",
          "gas_boiler": "gas_boiler", "electric_boiler": "electric", "district": "district"}
OUTDOOR = ("monoblock", "split")            # only these have a part that can stand outside
DHW_SOURCES = ("same", *SOURCE_TYPES)

GAS_KWH_M3 = 9.77            # upper heating value of Dutch natural gas (35.17 MJ/m³)
HEAT_NOMINAL_W = 6000.0      # heat while the thermostats ask for it, when nothing measures it
RATED_W = 20000.0            # a boiler of which only the level in % is known
RUNNING_W = 300.0            # above this electric power the source runs
BURNING_W = 200.0            # above this much gas or heat it runs


# ------------------------------------------------------------------ which source heats what
def _legacy_space(cfg):
    tank = (cfg.get("extras") or {}).get("boiler") or cfg.get("boiler") or {}
    # a thermostat in the hot-water block was how a gas boiler was described before there was a list
    hc = str(cfg.get("heat_carrier") or ("gas" if str(tank.get("entity") or "").startswith("climate.") else "electric")).lower()
    if hc == "gas":
        return {"use": "space", "type": "gas_boiler", "eta": float(cfg.get("gas_eta", 0.95))}
    return {"use": "space", "type": "heat_pump"}


def from_house(house):
    """The source list of a house description (heat_source, dhw_source, boiler_eta)."""
    h = house or {}
    space, dhw = MODELS.get(h.get("heat_source") or "monoblock", "heat_pump"), h.get("dhw_source") or "same"
    out = [{"use": "space", "type": space}, {"use": "dhw", "type": space if dhw == "same" else dhw}]
    for s in out:
        if h.get("boiler_eta") and CARRIER.get(s["type"]) != "electricity":
            s["eta"] = float(h["boiler_eta"])
    return out


def resolve(cfg):
    """{"space": source, "dhw": source} with type, eta, carrier and fuel filled in."""
    cfg = cfg or {}
    out, house = {}, cfg.get("house") or {}
    for s in cfg.get("sources") or (from_house(house) if house.get("heat_source") else []):
        use, typ = s.get("use"), s.get("type")
        if use in END_USES and typ in SOURCE_TYPES and use not in out:
            out[use] = dict(s)
    out.setdefault("space", _legacy_space(cfg))
    out.setdefault("dhw", dict(out["space"], use="dhw"))
    for src in out.values():
        typ = src["type"]
        if src.get("eta") is None:
            src["eta"] = DEFAULT_ETA[typ]
        src["fuel"], src["carrier"] = FUEL[typ], CARRIER[typ]
    return out


def space(cfg):
    return resolve(cfg)["space"]


def burns(cfg):
    """True when the rooms are warmed with something other than electricity (gas, district heat)."""
    return space(cfg)["carrier"] != "electricity"


def shares_tap(cfg):
    """True for a boiler without a tank that also makes the hot water: its meter counts both."""
    r, ex = resolve(cfg), (cfg or {}).get("extras") or {}
    tank = (cfg or {}).get("dhw_tank") or (ex.get("boiler") or {}).get("tank")
    return r["space"]["carrier"] != "electricity" and r["dhw"]["type"] == r["space"]["type"] and not tank


def plant_for(plant, cfg):
    """The fitted plant with what the kind of source fixes: no COP to learn for a boiler, its own fuel, its size.
    A heat pump gets back exactly the plant it had."""
    if not isinstance(plant, dict):
        return plant
    src = space(cfg)
    out = {k: v for k, v in plant.items() if k not in ("carrier", "cop_fixed", "fuel_eta")}
    if src["type"] == "heat_pump":
        return out
    out["cop_fixed"] = 1.0
    if src["carrier"] != "electricity":
        out["carrier"], out["fuel_eta"] = src["carrier"], float(src["eta"])
    if (cfg or {}).get("source_max_kw"):
        out["q_max"] = float(cfg["source_max_kw"]) * 1000.0
    return out


# ------------------------------------------------------------------ units
_TOTAL = {"wh": 1e-3, "kwh": 1.0, "mwh": 1e3, "mj": 1 / 3.6, "gj": 1000 / 3.6, "kcal": 1.163e-3, "gcal": 1163.0, "btu": 2.9307e-4}
_GAS_TOTAL = {"m3": 1.0, "nm3": 1.0, "l": 1e-3, "ft3": 0.0283168, "ccf": 2.83168}
_POWER = {"w": 1.0, "kw": 1e3, "mw": 1e6, "mj/h": 1000 / 3.6, "gj/h": 1e6 / 3.6, "btu/h": 0.29307}
_GAS_FLOW = {"m3/h": 1.0, "nm3/h": 1.0, "l/h": 1e-3, "l/min": 0.06, "m3/min": 60.0, "ft3/h": 0.0283168}


def _clean(unit):
    return str(unit or "").strip().replace("³", "3").replace(" ", "").lower()


def unit_of(cfg, entity):
    """The unit of a sensor as the host saw it (cfg["units"], see EngineCore._with_units)."""
    return ((cfg or {}).get("units") or {}).get(entity)


def meter_kind(cfg, unit=None):
    """("total", kWh per unit) for a counter, ("power", W per unit) for a rate, (None, 0) when the unit is no energy.
    Without a unit: m³ for gas, GJ for district heat, kWh for electricity."""
    carrier = space(cfg)["carrier"]
    u = _clean(unit) or {"gas": "m3", "heat": "gj"}.get(carrier, "kwh")
    raw = str(unit or "").strip()
    if raw in ("MW", "mW"):
        return "power", 1e6 if raw == "MW" else 1e-3
    if u in _TOTAL:
        return "total", _TOTAL[u]
    if u in _POWER:
        return "power", _POWER[u]
    if carrier == "gas":
        kwh = float((cfg or {}).get("gas_kwh_m3") or GAS_KWH_M3)
        if u in _GAS_TOTAL:
            return "total", _GAS_TOTAL[u] * kwh
        if u in _GAS_FLOW:
            return "power", _GAS_FLOW[u] * kwh * 1000.0
    return None, 0.0


def watts(value, unit, default=1.0):
    """A power reading in W; ``default`` is the factor for a sensor that does not say its unit."""
    if value is None:
        return None
    raw = str(unit or "").strip()
    f = 1e6 if raw == "MW" else 1e-3 if raw == "mW" else _POWER.get(_clean(unit), default)
    return value * f


def appliance_w(value, unit):
    """The heat an appliance gives (W) from its power sensor. A counter, a gas meter or anything else that is no power
    gives None: it says nothing about now."""
    raw = str(unit or "").strip()
    return watts(value, unit) if not raw or _clean(raw) in _POWER else None


def price_per_kwh(unit, cfg=None):
    """Factor from a fuel price to EUR per kWh: a gas price is usually per m³, district heat per GJ."""
    per = _clean(unit).split("/")[-1] if "/" in _clean(unit) else ""
    kwh = float((cfg or {}).get("gas_kwh_m3") or GAS_KWH_M3)
    if per in _GAS_TOTAL:
        return 1.0 / (_GAS_TOTAL[per] * kwh)
    return 1.0 / _TOTAL[per] if per in _TOTAL else 1.0


# ------------------------------------------------------------------ a counter as power
def _typical_s(t):
    """How often a counter reports while it counts (s): the short gaps, between a minute and an hour."""
    gaps = np.diff(t)
    return float(np.clip(np.percentile(gaps, 20), 60.0, 3600.0)) if len(gaps) >= 3 else 300.0


def counter_points(points):
    """[(t, reading)] -> (t, energy used since the first reading). Only the moments it changed; a counter that starts
    again at zero (a new meter, a daily counter) keeps counting on."""
    t, e, last = [], [], None
    for at, v in points:
        if v is None or not np.isfinite(v):
            continue
        if last is None:
            t, e = [float(at)], [0.0]
        elif v != last:
            t.append(float(at))
            e.append(e[-1] + (v - last if v > last else max(v, 0.0)))
        last = v
    return np.asarray(t, float), np.asarray(e, float)


def counter_power(points, grid, step_s=900.0):
    """Mean power (kWh per h) over the ``step_s`` after each moment of ``grid`` (before it, for the last one) from the readings of a counter. A step of
    the counter was used in the time it normally takes between two reports, not in the hours of silence before it."""
    grid = np.asarray(grid, float)
    t, e = counter_points(points)
    if len(t) < 2:
        return np.full(len(grid), np.nan if not len(t) else 0.0)
    span = _typical_s(t)
    begin = np.maximum(t[:-1], t[1:] - span)
    T = np.column_stack([begin, t[1:]]).ravel()
    E = np.column_stack([e[:-1], e[1:]]).ravel()
    begin = np.where(grid + step_s > max(grid[-1], t[-1]), grid - step_s, grid)
    out = (np.interp(begin + step_s, T, E) - np.interp(begin, T, E)) * 3600.0 / step_s
    return np.where(grid < t[0], np.nan, out)


def counter_now(points, now):
    """Power now (kWh per h) of a counter: what it counted since the report before the last, 0 once it stays silent
    longer than usual, None before it was seen to move."""
    t, e = counter_points(points)
    if len(t) < 2:
        return None
    span = max(_typical_s(t), 60.0)
    if now - t[-1] > max(1.5 * span, 300.0):
        return 0.0
    since = max(span, 900.0)
    first = np.interp(t[-1] - since, t, e) if t[0] <= t[-1] - since else e[0]
    return float((e[-1] - first) * 3600.0 / max(min(since, t[-1] - t[0]), 60.0))


# ------------------------------------------------------------------ how much heat it gives
def methods(cfg):
    """Every way this installation can tell the heat, best first. The same order for the past and for now."""
    c, electric = cfg or {}, not burns(cfg)
    meter = c.get("source_meter") if meter_kind(c, unit_of(c, c.get("source_meter")))[0] else None
    out = [("thermal", c.get("hp_capacity_kw"))]
    out.append(("electric", c.get("hp_power") or meter) if electric else ("meter", meter))
    out += [("level", c.get("source_level")), ("burner", None if electric else c.get("source_on"))]
    return [m for m, e in out if e] + ["nominal"]


def rated_w(cfg, default=RATED_W):
    return float((cfg or {}).get("source_max_kw") or 0) * 1000.0 or default


def heat_w(method, cfg, vals, cop=1.0, standby=50.0):
    """Heat (W) by one method from its reading: Qhp (W), F (W of fuel), level (%), burn (0..1), P (W), share (0..1 of the
    radiators that are open). Numbers or arrays."""
    if method == "thermal":
        return vals["Qhp"]
    if method == "meter":
        return np.maximum(vals["F"], 0.0) * float(space(cfg)["eta"] or 1.0)
    if method == "level":
        return np.clip(vals["level"], 0.0, 100.0) / 100.0 * rated_w(cfg)
    if method == "burner":
        return vals["burn"] * rated_w(cfg, float((cfg or {}).get("heat_nominal_w") or HEAT_NOMINAL_W))
    if method == "electric":
        return np.maximum(vals["P"] - standby, 0.0) * (cop if space(cfg)["type"] == "heat_pump" else 1.0)
    return vals["share"] * float((cfg or {}).get("heat_nominal_w") or HEAT_NOMINAL_W)


READS = {"thermal": "Qhp", "meter": "F", "level": "level", "burner": "burn", "electric": "P"}


def running(cfg, vals):
    """Does the source run, from whatever it tells: True, False, or None when nothing says so. ``vals`` as in heat_w plus
    ``comp`` (compressor frequency); every reading may be None."""
    v = lambda k: vals.get(k)
    if v("comp") is not None:
        return bool(v("comp") > 5)
    if v("burn") is not None:
        return bool(v("burn") > 0.5)
    if v("level") is not None:
        return bool(v("level") > 1.0)
    if burns(cfg):
        return None if v("F") is None else bool(v("F") > BURNING_W)
    return None if v("P") is None else bool(v("P") > float((cfg or {}).get("hp_running_w") or RUNNING_W))


def calls_for_heat(attrs, state=None):
    """0..1 from a thermostat: its own word (hvac_action) when it has one. None when it does not say."""
    if state == "off":
        return 0.0
    act = (attrs or {}).get("hvac_action")
    return None if act in (None, "", "unknown") else 1.0 if act in ("heating", "preheating") else 0.0


def demand(t_room, setpoint):
    """0..1 of a radiator with a thermostat that does not say what it does: a thermostatic valve is a third open at its
    setpoint, closed 0.2 K above it and fully open 0.4 K below."""
    return np.clip((np.asarray(setpoint, float) - np.asarray(t_room, float) + 0.2) / 0.6, 0.0, 1.0)


# ------------------------------------------------------------------ prices
# what a boiler house pays when nobody says it: EUR per m³ of gas, per GJ of district heat, all in (the Netherlands)
ASSUMED_PRICE = {"gas": 1.35, "heat": 42.0}


def fixed_price(cfg):
    """EUR per kWh of a fuel price that does not come from a sensor: ``fuel_price`` (per m³ of gas or GJ of heat), else an
    ordinary contract. None when the gas price is set as a part of the electricity price, or the house burns nothing."""
    c, carrier = cfg or {}, next((s["carrier"] for s in resolve(cfg).values() if s["carrier"] != "electricity"), None)
    if carrier is None or (not c.get("fuel_price") and c.get("price_gas_ratio")):
        return None
    return float(c.get("fuel_price") or ASSUMED_PRICE[carrier]) * price_per_kwh("EUR/m3" if carrier == "gas" else "EUR/GJ", c)


def space_ctx(cfg, price_gas=None, price_el=None, q_loss_w=250.0):
    """Optimiser context for space heating. What burns fuel is priced per kWh of heat over its efficiency at the fuel
    price; everything electric goes through its electric power (COP, or 1 for an element), so that own solar counts."""
    src = space(cfg)
    if src["carrier"] == "electricity" or price_gas is None:
        return {"heat_carrier": "electric"}
    return {"heat_carrier": "gas", "price_gas": price_gas, "gas_eta": float(src["eta"]),
            "q_loss_w": float(q_loss_w)}


def dhw_settings(cfg, bcfg, price_el, price_gas=None):
    """(price series, boiler-plan cfg) for the tap-water plan of the configured DHW source: an electric
    element is COP 1 over the whole range, a gas or district boiler is eta at the gas price, a heat
    pump keeps the boiler block as configured."""
    src = resolve(cfg)["dhw"]
    b = dict(bcfg or {})
    if src["type"] == "heat_pump":
        return price_el, b
    b["cop"], b["cop_per_k"] = float(src["eta"]), 0.0
    b["hp_max_c"] = 0.0                       # no heat pump part: the whole lift at this efficiency
    if src["fuel"] == "gas" and price_gas is not None:
        return price_gas, b
    return price_el, b


# ------------------------------------------------------------------ words, and the one description for every page
NAMES = {"heat_pump": "Warmtepomp", "gas_boiler": "Cv-ketel", "district": "Stadsverwarming", "electric": "Elektrische ketel"}


def describe(cfg):
    """Dutch one-liners for the health check: which source heats what."""
    names = {"heat_pump": "warmtepomp", "gas_boiler": "cv-ketel (gas)", "district": "stadsverwarming",
             "electric": "elektrisch element"}
    r = resolve(cfg)
    return {use: names[s["type"]] + (f" (rendement {s['eta']:.2f})" if s["type"] != "heat_pump" else "")
            for use, s in r.items()}


def system(cfg, house=None):
    """What stands in this house, from the settings alone. The house picture, the Diorama, the control page and the cards
    all draw this; none of them looks at sensors to guess what is there."""
    c, h = cfg or {}, (cfg or {}).get("house") or {}
    ex, r = c.get("extras") or {}, resolve(c)
    tank = (ex.get("boiler") or {}).get("tank") or c.get("dhw_tank")
    fits = MODELS.get(h.get("heat_source")) == r["space"]["type"]
    model = h["heat_source"] if fits else {"heat_pump": "monoblock", "electric": "electric_boiler"}.get(r["space"]["type"], r["space"]["type"])
    storage = c.get("storage") or {}
    volume = storage.get("volume_l") or h.get("storage_volume_l")
    buffer = bool(c.get("buffer_temp") or ex.get("buffer_temp") or storage.get("sensor") or h.get("storage_sensor"))
    kind = (storage.get("kind") or h.get("storage_kind") or "system") if volume else None
    ev, fan = ex.get("ev") or {}, ex.get("fan") or {}
    rooms = c.get("rooms") or []
    emit = {}
    for room in rooms:
        for t in (room.get("emitter_types") or ["radiator"]) if room.get("controlled", True) else []:
            emit[t] = emit.get(t, 0) + 1
    kwh = float(c.get("battery_capacity_kwh") or 0)
    return {
        "heat": {"type": r["space"]["type"], "model": model, "carrier": r["space"]["carrier"], "eta": r["space"]["eta"],
                 "outdoor": model in OUTDOOR and bool(h.get("outdoor_unit", True)), "known_by": methods(c)[0],
                 "tap": r["dhw"]["type"] == r["space"]["type"]},
        "water": {"type": r["dhw"]["type"], "carrier": r["dhw"]["carrier"], "eta": r["dhw"]["eta"],
                  "tank": bool(tank or (ex.get("boiler") or {}).get("entity") or r["dhw"]["type"] == "heat_pump")},
        "storage": {"kind": kind, "volume_l": float(volume)} if volume else {"kind": "buffer", "volume_l": None} if buffer else None,
        "emitters": emit,
        "solar": bool(c.get("pv") or c.get("pv_actual") or c.get("solcast_now") or c.get("solcast_days")),
        "battery": kwh if kwh > 0 else 0,
        "car": bool(ev.get("current") or ev.get("power") or ev.get("entity") or ev.get("plan") or c.get("ev_plan")),
        "grid": bool(c.get("grid_power")),
        "ventilation": bool(fan.get("entity") or c.get("ventilation")),
        "cooling": "split" if emit.get("hvac_split") else "source" if (ex.get("cooling") or {}).get("climate") else None,
        "blinds": sum(1 for room in rooms if room.get("blinds") or room.get("zonwering")) or int(bool((ex.get("blinds") or {}).get("entity"))),
    }
