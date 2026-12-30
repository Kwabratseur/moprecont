"""Health / capability detection for the HACS integration (pure port of the AppDaemon mpc_health.py).

Levels describe what the installation can do with the sensors it has:

  0  one or more thermostats + outdoor temperature     single/multi-zone RC model, pre-heat, cool-down time
  1  + electric power of the heat pump / boiler          cost-aware pre-heating, COP from defaults
  2  + per-room temperatures with valve/heating state    coupled multi-zone network, per-room errors
  3  + heat-pump internals and a writable supply setpoint  stooklijn + COP fit, tap-water detection, supply control
  4  + ventilation, solar and internal gains, price forecast  the full model incl. island operation

No Home Assistant imports: the engine passes a ``get_state(entity, attribute=None)`` accessor and the
config dict; the result goes onto the status sensor's ``health`` attribute (the Health-tab data).
"""
import math

from . import sources as _src

LEVEL_TEXT = {
    0: "Thermostaat + buitentemperatuur",
    1: "+ meting van de warmtebron",
    2: "+ temperatuur en klepstand per kamer",
    3: "+ interne gegevens van de warmtebron en aanvoer-setpoint",
    4: "+ ventilatie, zon, interne winst en prijsverwachting",
    5: "+ thuisbatterij, zonnepanelen en laadpaal: warmte en stroom samen",
}
LEVEL_GAINS = {
    0: "RC-model, voorverwarmtijd, afkoeltijd bij stroomuitval",
    1: "kostenbewust voorverwarmen op de prijs",
    2: "gekoppeld netwerk per kamer, voorspelfout per kamer",
    3: "stooklijn- en rendementsfit, tapwaterdetectie, aanvoertemperatuur sturen",
    4: "volledig model incl. eilandbedrijf",
    5: "warmte en stroom samen gepland: batterij sturen, EV en flexibele lasten op prijs en zon",
}

# role, config key, needed for level, critical for a fit
ROLES = [
    ("Buitentemperatuur", "t_out", 0, True),
    ("Buitentemperatuur (reserve)", "t_out_fallback", None, False),
    ("Weersverwachting (uur)", "weather_forecast", None, False),
    ("Elektrisch vermogen warmtepomp", "hp_power", 1, False),
    ("Thermisch vermogen warmtepomp", "hp_capacity_kw", 3, True),
    ("Aanvoertemperatuur", "hp_outlet", 3, True),
    # optional: without it the heat pump's electric power tells when it runs (hp_running_w)
    ("Compressorfrequentie", "hp_compressor", None, False),
    ("Aanvoer-setpoint (schrijven)", "supply_setpoint", 3, False),
    ("Stooklijn-baseline (weersafhankelijk)", "supply_baseline", None, False),
    ("Boilertemperatuur", "dhw_tank", None, False),
    ("Tapwater-signaal", "dhw", None, False),
    ("Zoldertemperatuur", "t_attic", None, False),
    ("Ventilatiedebiet", "ventilation", 4, False),
    ("Zonnewinst ramen", "solar_gain", 4, False),
    ("Interne winst", "internal_gains", 4, False),
    ("Prijs (met verwachting)", "price", 4, False),
    ("PV-verwachting", "solcast_days", None, False),
    ("Vrijgave-thermostaat", "master", None, False),
    ("Thuisbatterij", "battery_soc", None, False),
    ("EV-laadplan", "ev_plan", 5, False),
    ("PV-vermogen", "pv", 5, False),
    ("Batterij-vermogen (schrijven)", "battery_power", 5, False),
]


def _exists(get_state, e):
    """True when the entity id is set and the entity exists in Home Assistant."""
    return bool(e) and get_state(e) is not None


def _available(get_state, e):
    """True when the entity exists and is not unavailable or unknown."""
    s = get_state(e) if e else None
    return s is not None and s not in ("unavailable", "unknown")


NUMERIC_DOMAINS = ("sensor.", "number.", "input_number.")
PRICE_FORECAST_MISSING = "prijsverwachting (forecast-attribuut op de prijssensor)"


def _status(get_state, e):
    """Health status of one entity: ontbreekt (does not exist), unavailable (unavailable/unknown),
    geen getal (a sensor/number whose state is text such as a device fault code: it exists, but the
    engine falls back to a default as if it were missing), else ok."""
    if not _exists(get_state, e):
        return "ontbreekt"
    if not _available(get_state, e):
        return "unavailable"
    if str(e).startswith(NUMERIC_DOMAINS):
        try:
            v = float(get_state(e))
        except (TypeError, ValueError):
            return "geen getal"
        if v != v:
            return "geen getal"
    return "ok"


def _knows_prices_ahead(cfg, get_state):
    """True when the plan gets prices for the coming hours: from the price entity itself, or as published
    market prices next to it (the price model's ``market`` entity), which the engine adds the taxes to."""
    price = cfg.get("price")
    if not price:
        return False
    market = (cfg.get("price_model") or {}).get("market")
    return bool(get_state(price, attribute="forecast") or get_state(price, attribute="prices")
                or (market and get_state(market, attribute="prices")))


def roles(cfg):
    """The roles that fit the heat source of this house: a boiler is not asked for a compressor."""
    typ = _src.space(cfg)["type"]
    if typ == "heat_pump":
        return ROLES
    own = [("Thermisch vermogen warmtebron", "hp_capacity_kw", None, False), ("Brandervermogen (%)", "source_level", None, False)]
    if typ == "electric":
        meter = not (cfg or {}).get("hp_power") and (cfg or {}).get("source_meter")
        own = [("Stroomverbruik ketel", "source_meter" if meter else "hp_power", 1, False), *own]
    else:
        own = [("Gasmeter" if typ == "gas_boiler" else "Warmtemeter", "source_meter", 1, False),
               ("Brander aan", "source_on", None, False), *own, ("Stroomverbruik ketel", "hp_power", None, False)]
    replaced = ("hp_power", "hp_capacity_kw", "hp_compressor")
    at = next(i for i, r in enumerate(ROLES) if r[1] in replaced)
    return ROLES[:at] + own + [r for r in ROLES[at:] if r[1] not in replaced]


def detect(cfg, zones, uncontrolled=(), get_state=None):
    """Capabilities and level from what exists in Home Assistant right now.

    Args:
        cfg: effective config dict (t_out, hp_power, price, extras, ...).
        zones: engine zones (id, name, climate).
        uncontrolled: uncontrolled rooms (id, name, sensor).
        get_state: accessor get_state(entity, attribute=None) -> state value or None.

    Returns:
        {"level", "caps", "next", "entities", "level_text", "level_gains"}.
    """
    get_state, roles_ = get_state or (lambda e, attribute=None: None), roles(cfg)
    ex = (cfg.get("extras") or {})
    boiler = ex.get("boiler") or cfg.get("boiler") or {}
    ev = ex.get("ev") or {}
    c = {
        "t_out": cfg.get("t_out"), "t_out_fallback": cfg.get("t_out_fallback"),
        "weather_forecast": cfg.get("weather") or (cfg.get("t_out") if str(cfg.get("t_out") or "").startswith("weather.") else None),
        "hp_power": cfg.get("hp_power"), "source_meter": cfg.get("source_meter"), "source_level": cfg.get("source_level"),
        "source_on": cfg.get("source_on"),
        "hp_capacity_kw": cfg.get("hp_capacity_kw"), "hp_outlet": cfg.get("hp_outlet"),
        "hp_compressor": cfg.get("hp_compressor"),
        "supply_setpoint": cfg.get("supply_setpoint"), "supply_baseline": cfg.get("supply_baseline"),
        "dhw_tank": boiler.get("tank"), "dhw": cfg.get("dhw"),
        "t_attic": (cfg.get("house") or {}).get("attic"),
        "ventilation": cfg.get("ventilation") or (ex.get("fan") or {}).get("entity"),
        "solar_gain": cfg.get("solar_gain") or cfg.get("solcast_now"),
        "internal_gains": ([cfg["internal_gains"]] if isinstance(cfg.get("internal_gains"), str)
                           else cfg.get("internal_gains")),
        "price": cfg.get("price"), "price_fallback": cfg.get("price_fallback"),
        "solcast_days": cfg.get("solcast_days") or cfg.get("solcast_now"),
        "master": cfg.get("master"), "battery_soc": cfg.get("battery_soc"),
        "ev_plan": ev.get("plan") or ev.get("entity"), "ev_soc": ev.get("soc"),
        "pv": cfg.get("pv") or cfg.get("solcast_now"),
        "battery_power": (ex.get("battery") or {}).get("power"),
    }
    ents = lambda k: [e for e in (c.get(k) if isinstance(c.get(k), list) else [c.get(k)]) if e]
    has = lambda k: any(_exists(get_state, e) for e in ents(k))
    zones = [z for z in (zones or []) if _exists(get_state, z.get("climate"))]
    # a thermostat that does not say whether it asks for heat still shows how far the room is below its setpoint
    valve = [z for z in zones if any(get_state(z["climate"], attribute=a) is not None for a in ("hvac_action", "temperature"))]
    keys = {"thermal": "hp_capacity_kw", "meter": "source_meter", "level": "source_level", "burner": "source_on",
            "electric": "hp_power" if cfg.get("hp_power") else "source_meter"}
    known = [m for m in _src.methods(cfg) if m in keys and has(keys[m])]
    caps = {
        "zones": len(zones),
        "valves": len(valve),
        "outdoor": has("t_out") or has("t_out_fallback"),
        "weather_forecast": bool(get_state(c.get("weather_forecast"), attribute="forecast")) if c.get("weather_forecast") else False,
        "heat_known": bool(known),
        "hp_electric": has("hp_power") or "electric" in known,
        "hp_thermal": "thermal" in known or "meter" in known,
        "hp_internal": has("hp_outlet") and (has("hp_compressor") or bool(known)),
        "supply_control": has("supply_setpoint"),
        "supply_baseline": has("supply_baseline"),
        "dhw": has("dhw_tank") or has("dhw"),
        "attic": has("t_attic"),
        "ventilation": has("ventilation"),
        "solar": has("solar_gain"),
        "internal": has("internal_gains"),
        "price_forecast": _knows_prices_ahead(cfg, get_state),
        "price": has("price") or has("price_fallback"),
        "master": has("master"),
        "battery": has("battery_soc") and bool(cfg.get("battery_capacity_kwh")),
        "ev": has("ev_plan") or has("ev_soc"),
        "pv": has("pv"),
        "battery_control": has("battery_power"),
    }
    need = {
        0: caps["zones"] >= 1 and caps["outdoor"],
        1: caps["heat_known"],
        2: caps["zones"] >= 2 and caps["valves"] >= 2,
        3: caps["hp_thermal"] and caps["hp_internal"] and caps["supply_control"],
        4: caps["ventilation"] and caps["solar"] and caps["internal"] and caps["price_forecast"],
        # heat and electricity in one plan: solar, a controllable home battery and a car charger beside a known heat source
        5: caps["battery"] and caps["battery_control"] and caps["pv"] and caps["ev"] and caps["heat_known"],
    }
    level = -1
    for lv in range(6):
        if need[lv]:
            level = lv
        else:
            break
    missing_next = []
    if level < 5:
        nxt = level + 1
        for role, key, lv, _ in roles_:
            if lv == nxt and not has(key):
                missing_next.append(role)
        if nxt == 0 and caps["zones"] == 0:
            missing_next.append("minstens één thermostaat (climate)")
        if nxt == 4 and caps["price"] and not caps["price_forecast"]:
            # the price sensor exists, so the role loop above skips it, but level 4 needs its forecast
            missing_next.append(PRICE_FORECAST_MISSING)
        if nxt == 5 and not caps["battery"]:
            missing_next.append("Thuisbatterij (laadtoestand + capaciteit)")
        if nxt == 2:
            if caps["zones"] < 2:
                missing_next.append("tweede kamer met thermostaat")
            if caps["valves"] < 2:
                missing_next.append("setpoint of warmtevraag per kamer (van de thermostaat)")
    entities = []
    for role, key, lv, crit in roles_:
        for e in ents(key) or [None]:
            st = "niet ingesteld" if not e else _status(get_state, e)
            entities.append({"role": role, "entity": e, "status": st, "level": lv, "critical": crit})
    for z in zones:
        st = "ontbreekt" if not _exists(get_state, z["climate"]) else ("ok" if _available(get_state, z["climate"]) else "unavailable")
        entities.append({"role": f"Thermostaat {z['name']}", "entity": z["climate"], "status": st, "level": 0, "critical": True})
    for r in uncontrolled or []:
        st = _status(get_state, r.get("sensor"))
        entities.append({"role": f"Ongestuurde kamer {r['name']}", "entity": r.get("sensor"), "status": st, "level": None,
                         "critical": False})
    return {"level": level, "caps": caps, "next": missing_next, "entities": entities,
            "level_text": LEVEL_TEXT, "level_gains": LEVEL_GAINS}


def _chk(out, key, status, title, detail="", advice=""):
    """Append one health check result (status ok / info / warn / fail)."""
    out.append({"id": key, "status": status, "title": title, "detail": detail, "advice": advice})


def _num(v):
    """Float value of a state, or None when it is missing, not numeric or not finite."""
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


ENERGY_BALANCE_WARN = 30.0      # % difference forecast vs measured heating energy (1-day lead)
ENERGY_BALANCE_MIN_DAYS = 3


def energy_balance(track):
    """(percent forecast vs measured, days, mean measured kWh) from the outlook calibration history,
    1-day-ahead forecasts only; None with fewer than ENERGY_BALANCE_MIN_DAYS comparisons."""
    cal = ((track or {}).get("outlook_state") or {}).get("outlook_cal") or {}
    pairs = [(h["fc"]["1"], h["measured"]) for h in cal.get("history") or []
             if (h.get("fc") or {}).get("1") is not None and h.get("measured")]
    if len(pairs) < ENERGY_BALANCE_MIN_DAYS:
        return None
    fc = sum(f for f, _ in pairs) / len(pairs)
    meas = sum(m for _, m in pairs) / len(pairs)
    if meas < 1.0:                      # summer: no heating to compare
        return None
    return 100.0 * (fc - meas) / meas, len(pairs), meas


def checks(cfg, lv, week=None, track=None):
    """Health checks; status ok / info / warn / fail.

    Args:
        cfg: effective config dict.
        lv: the detect() result.
        week: optional {"avail": {entity: fraction}, "failed": [..], "dhw_binary_frac", "dhw_tank_frac"}.
        track: optional engine trust track (fitted, fit_val, rmse_1h_mean, fallback state).
    """
    out = []
    track = track or {}
    week = week or {}
    if lv["level"] < 0:
        _chk(out, "level", "fail", "Te weinig sensoren voor een model",
             "Nodig: minstens één thermostaat (climate-entiteit) en een buitentemperatuur.",
             "Vul kamers en t_out in via de instellingen van HeatMind.")
    else:
        nxt = ", ".join(lv["next"]) if lv["next"] else ""
        _chk(out, "level", "info", f"Niveau {lv['level']}: {LEVEL_TEXT[lv['level']]}",
             f"Mogelijk: {LEVEL_GAINS[lv['level']]}." + (f" Voor niveau {lv['level'] + 1} ontbreekt: {nxt}." if nxt else ""))
    bad = [e for e in lv["entities"] if e["status"] in ("ontbreekt", "unavailable") and e["entity"]]
    crit = [e for e in bad if e["critical"]]
    if crit:
        _chk(out, "entities", "fail", "Belangrijke entiteiten ontbreken of zijn unavailable",
             "; ".join(f"{e['role']}: {e['entity']} ({e['status']})" for e in crit),
             "Controleer de entiteitnamen in de instellingen van HeatMind of de integratie die ze levert.")
    elif bad:
        _chk(out, "entities", "warn", "Sommige entiteiten ontbreken of zijn unavailable",
             "; ".join(f"{e['role']}: {e['entity']} ({e['status']})" for e in bad),
             "Niet nodig voor het model, wel voor de functies die ze voeden.")
    else:
        _chk(out, "entities", "ok", "Alle ingestelde entiteiten zijn beschikbaar")
    av = week.get("avail") or {}
    low = {k: v for k, v in av.items() if v is not None and v < 0.8}
    if low:
        _chk(out, "availability", "warn", "Gaten in de historie van de afgelopen week",
             ", ".join(f"{k} {v * 100:.0f}% beschikbaar" for k, v in low.items()),
             "Setpoints worden vastgehouden en korte gaten geïnterpoleerd; langere gaten maken de fit zwakker. "
             "Kijk of de integratie vaak herstart of uitvalt.")
    elif av:
        _chk(out, "availability", "ok", "Historie van de afgelopen week is compleet genoeg")
    failed = week.get("failed") or []
    if failed:
        _chk(out, "history", "warn", "History-aanvragen mislukt", ", ".join(failed),
             "Meestal tijdelijk (direct na een herstart van HA). Blijft het, sluit dan snel veranderende sensoren "
             "niet uit van de recorder maar verlaag hun updatefrequentie.")
    if not track.get("fitted"):
        _chk(out, "fit", "warn", "Nog geen gefit model",
             "De nachtelijke fit (of mpc_heating.fit_now) draait nog niet of heeft te weinig data.",
             "Controleer t_out en de kamertemperaturen in de recorder; draai anders mpc_heating.fit_now.")
    else:
        q = [v for v in ((track.get("fit_val") or {}).get("rmse_6h") or []) if _finite(v)]
        if q:
            qm = sum(q) / len(q)
            _chk(out, "fit", "ok" if qm <= 1.5 else "warn",
                 f"Model gefit (6 u-fout {qm:.2f} K gemiddeld)",
                 f"{len(q)} kamers vergeleken.",
                 "" if qm <= 1.5 else "Boven 1.5 K: MPC stuurt niet actief (vangnet). Kijk naar missende sensoren of een veranderde huistopologie.")
    r1 = track.get("rmse_1h_mean")
    if r1 is not None and track.get("rmse_1h_n", 0) >= 8:
        _chk(out, "prediction", "ok" if r1 <= 1.5 else "warn",
             f"Voorspelfout 1 u: {r1:.2f} K ({track.get('rmse_1h_n', 0)} kwartieren)",
             "Boven de fallback_rmse stopt MPC met sturen (vangnet).",
             "" if r1 <= 1.5 else "Vergelijk de planning met de meting; controleer zonwering/ventilatie en handmatige overrides.")
    # --- extra checks overgenomen uit de AppDaemon-versie (mpc_health.py) ---
    caps = lv.get("caps") or {}
    ents = {e.get("role"): e for e in lv.get("entities") or []}
    # aanvoer-setpoint schrijfbaar? (direct relevant als de warmtepomp niet start)
    if caps.get("supply_control"):
        e = ents.get("Aanvoer-setpoint (schrijven)") or {}
        if e.get("status") == "unavailable":
            _chk(out, "supply", "fail", "Aanvoer-setpoint is unavailable (leverende integratie offline)",
                 f"{e.get('entity')}; schrijfpogingen van de MPC falen tot die integratie terug is.",
                 "Herstart de leverende integratie, of wijzig de heating temperature \u00e9\u00e9n keer handmatig (wake).")
        elif e.get("status") == "ok":
            _chk(out, "supply", "ok", "Aanvoer-setpoint is beschikbaar en kan geschreven worden")
    if caps.get("supply_control"):
        e = ents.get("Aanvoertemperatuur") or {}
        if e.get("status") in ("ontbreekt", "unavailable"):
            _chk(out, "supply_read", "warn", "Aanvoertemperatuur (meting) unavailable",
                 f"{e.get('entity')} ({e.get('status')}); het model rekent zonder aanvoertemperatuur.",
                 "Controleer de entiteit in de instellingen van HeatMind.")
    # forecasts
    if not caps.get("weather_forecast"):
        _chk(out, "weather", "warn", "Geen uurlijkse weersverwachting",
             "De buitentemperatuur wordt voorspeld met het patroon van gisteren.",
             "Koppel een weather-entiteit met uurlijkse forecast aan 'weather'.")
    if not caps.get("price_forecast"):
        _chk(out, "price", "info", "Geen prijsverwachting", "Het plan rekent met de huidige prijs.",
             "Koppel een sensor met een forecast-attribuut aan 'price', of de dagprijzen aan de prijsvoorspeller.")
    # trust: vangnet / beperkte invloed
    held = track.get("holds") or {}
    if held:
        _chk(out, "trust", "warn", "Zone(s) tijdelijk op normaal (vangnet): " + ", ".join(str(k) for k in held),
             "; ".join(f"{k}: {v}" for k, v in list(held.items())[:4]),
             "De andere zones blijven onder MPC. Gebeurt het vaak in dezelfde zone: kijk naar sensorplek of radiatorvermogen.")
    else:
        g = track.get("g")
        if g is not None and g < 0.95:
            _chk(out, "trust_part", "info", f"MPC stuurt met beperkte invloed (model {round(float(g) * 100)} %)",
                 f"voorspelfout (kwaliteit) {track.get('rmse_1h_mean')}",
                 "Hoe kleiner de voorspelfout, hoe verder MPC van je normale setpoints mag afwijken.")
        elif g is not None:
            _chk(out, "trust", "ok", "MPC heeft volledige invloed in alle zones")
    # ventilatie en tapwater
    e = ents.get("Ventilatiedebiet") or {}
    if caps.get("ventilation") and e.get("status") in ("ontbreekt", "unavailable"):
        _chk(out, "fan", "fail", "Ventilator niet beschikbaar", f"{e.get('entity')} ({e.get('status')})",
             "Controleer de fan-entiteit in de instellingen van HeatMind.")
    e = ents.get("Tapwater-signaal") or {}
    if caps.get("dhw") and e.get("status") in ("ontbreekt", "unavailable"):
        _chk(out, "dhw", "warn", "Tapwater-signaal unavailable; de engine gebruikt de boilertemperatuur",
             f"{e.get('entity')} ({e.get('status')})", "Controleer de binary_sensor in de instellingen van HeatMind.")
    # a house that never said what heats it counts as one with a heat pump
    if _src.space(cfg)["type"] == "heat_pump" and _src.methods(cfg) == ["nominal"] and not cfg.get("hp_outlet"):
        _chk(out, "source_guess", "info", "HeatMind gaat uit van een warmtepomp, maar er is geen sensor van ingesteld",
             "De warmte is nu een schatting uit de thermostaten.",
             "Heb je een cv-ketel, stadsverwarming of elektrische ketel? Kies die bij Configureren → Verwarming en tapwater.")
    # which source heats what (#93): one plant today; the tank's top end is the electric element
    if caps.get("dhw") or _src.space(cfg)["type"] != "heat_pump":
        bcfg = (cfg.get("extras") or {}).get("boiler") or {}
        hp_max = bcfg.get("hp_max_c") or 55.0
        d = _src.describe(cfg)
        hp_dhw = _src.resolve(cfg)["dhw"]["type"] == "heat_pump"
        _chk(out, "sources", "info", f"Warmtebronnen: ruimte {d['space']}, tapwater {d['dhw']}",
             (f"tapwater tot {float(hp_max):.0f} °C met de warmtepomp, daarboven het elektrisch element (COP 1)"
              if hp_dhw else "tapwater gepland op de prijs en het rendement van zijn eigen bron"),
             "In te stellen per gebruik (ruimte / tapwater) bij Configureren → Verwarming en tapwater.")
    return out


def report(cfg, zones, uncontrolled=(), get_state=None, week=None, track=None):
    """Full health report: detect() + checks(), ready for the status sensor's ``health`` attribute."""
    lv = detect(cfg, zones, uncontrolled, get_state)
    return {"level": lv["level"], "caps": lv["caps"], "next": lv["next"],
            "level_text": lv["level_text"], "level_gains": lv["level_gains"],   # dicts: het dashboard rendert de hele ladder
            "entities": lv["entities"], "checks": checks(cfg, lv, week, track)}


def extra_checks(cfg, get_state, track=None, week=None, ring=None, summary=None, outlook=None,
                 cycle_s=None, zones=(), uncontrolled=(), now=None, wrote=None, events=None, act=None):
    """Checks ported from AppDaemon mpc_health.checks() that the integration has the data for.

    Args:
        week: the 8-day dataset (week.py): history coverage per series.
        ring: the 48 h past ring: Kalman disturbance per room ('<room>|d').
        summary: this cycle's plan summary (kpi, goals).
        outlook: the last 7-day outlook (weather/solar coverage).
        cycle_s: duration of the last cycle (s).
    """
    import time as _time
    import numpy as _np
    now = _time.time() if now is None else float(now)
    out = []
    track = track or {}
    summary = summary or {}
    names = [z.get("name") for z in zones] + [u.get("name") for u in uncontrolled]
    water_check(out, (act or {}).get("water_last"))
    electric_checks(out, cfg, get_state, summary.get("battery") or {}, outlook or {})
    cooling_check(out, cfg, get_state, act if act is not None else {}, now)
    shower_check(out, act or {})
    kalman_check(out, (act or {}).get("kalman_in"), now)
    # history coverage of the last week (AppDaemon 'availability')
    if week and "grid" in week:
        cov = {}
        for nm in names:
            a = week.get(f"{nm}|T")
            if a is not None:
                cov[nm] = float(_np.isfinite(a).mean())
        for key, label in (("T_o", "buitentemperatuur"), ("P", "elektrisch vermogen")):
            if week.get(key) is not None:
                cov[label] = float(_np.isfinite(week[key]).mean())
        poor = {k: v for k, v in cov.items() if v < 0.8}
        if poor:
            _chk(out, "availability", "warn", "Gaten in de historie van de afgelopen week",
                 ", ".join(f"{k} {round(v * 100)} %" for k, v in sorted(poor.items(), key=lambda kv: kv[1])),
                 "Minder historie betekent een minder goede fit; controleer de recorder (purge_keep_days >= 10).")
        elif cov:
            _chk(out, "availability", "ok", "Historie van de afgelopen week is compleet genoeg",
                 f"{len(cov)} reeksen, minimaal {round(min(cov.values()) * 100)} %")
    # plausibility of the internal-gains sensor: kilowatts of "internal gains" are usually the whole
    # household consumption including the heat pump or an EV charger; the model would then think the
    # house heats itself
    if week and week.get("I") is not None:
        from . import fitdata as _fd
        cap = _fd.internal_max(cfg)
        st = _fd.internal_check(week["I"], cap)
        if st and (st["over"] > 0.05 or st["median"] > 0.75 * cap):
            _chk(out, "internal_gains", "warn", "Interne warmte onaannemelijk hoog",
                 f"mediaan {st['median']} W, 95 % {st['p95']} W, max {st['max']} W; "
                 f"{round(st['over'] * 100)} % van de tijd boven de grens van {st['cap']} W (afgekapt)",
                 "Interne warmte is wat mensen en apparaten in huis afgeven. Laat het verbruik van de "
                 "warmtebron en de laadpaal weg uit de sensor, of verhoog de grens (internal_gains_max) als de "
                 "waarden echt kloppen.")
        elif st:
            _chk(out, "internal_gains", "ok", "Interne warmte binnen aannemelijke grenzen",
                 f"mediaan {st['median']} W, 95 % {st['p95']} W")
    own = {cfg.get(k) for k in ("hp_power", "source_meter", "hp_capacity_kw")} - {None}
    twice = own & set([cfg["internal_gains"]] if isinstance(cfg.get("internal_gains"), str) else cfg.get("internal_gains") or [])
    if twice:
        _chk(out, "internal_source", "warn", "De warmtebron staat ook bij interne warmte", ", ".join(sorted(twice)),
             "Dan telt zijn warmte twee keer. Haal deze sensor weg bij interne warmte; bij Verwarming staat hij goed.")
    # energy balance: forecast heating electricity per day against what the heat pump really used for
    # heating (tap water removed). A model that needs far less heat than the house uses plans too little
    # and coasts; the outlook calibration already holds the comparison per lead day.
    eb = energy_balance(track)
    if eb:
        pct, n, meas = eb
        if abs(pct) >= ENERGY_BALANCE_WARN:
            word = "minder" if pct < 0 else "meer"
            _chk(out, "energy_balance", "warn",
                 f"Model voorspelt {abs(round(pct))} % {word} verwarmingsenergie dan gemeten",
                 f"{n} dag(en) vergeleken, gemeten gemiddeld {meas:.1f} kWh/dag",
                 "Te weinig: vaak een te hoge interne-warmtesensor (warmtebron, laadpaal of zon erin) of "
                 "zon die dubbel telt. Te veel: een ontbrekende warmtebron (houtkachel, zon door ramen).")
        else:
            _chk(out, "energy_balance", "ok", "Voorspelde en gemeten verwarmingsenergie kloppen",
                 f"{n} dag(en), afwijking {round(pct)} %")
    # the last fit attempt (AppDaemon 'refit')
    fl = track.get("fit_last") or {}
    if fl.get("error"):
        _chk(out, "refit", "warn", "Laatste modelfit mislukt", f"{fl.get('time')}: {fl.get('error')}",
             "De fit draait elke nacht opnieuw; blijft dit terugkomen, controleer de recorder-historie.")
    elif int(track.get("mismatch") or 0) >= 3:
        _chk(out, "refit", "warn", f"{track.get('mismatch')} fits op rij niet overgenomen",
             f"laatste: validatie {fl.get('val_new')} K tegen huidig {fl.get('val_old')} K",
             "De lat voor een nieuw model is nu lager (2 %); helpt dat niet, kijk naar sensoren die "
             "veranderd zijn (thermostaten, warmtebron).")
    elif fl:
        _chk(out, "refit", "ok", "Laatste modelfit " + ("overgenomen" if fl.get("accepted") else "beoordeeld"),
             f"{fl.get('time')}: validatie {fl.get('val_new')} K")
    # validation per zone (fit_quality / fit_uncontrolled)
    val = (track.get("fit_val") or {}).get("rmse_6h") or []
    nc = len(zones)
    ctl = [v for v in val[:nc] if _finite(v)]
    unc = [v for v in val[nc:] if _finite(v)]      # a room without a sensor has no error (NaN)
    if ctl:
        m6 = float(_np.mean(ctl))
        worst = max(range(len(ctl)), key=lambda i: ctl[i])
        _chk(out, "fit_quality", "ok" if m6 < 0.6 else ("warn" if m6 < 1.0 else "fail"),
             f"Validatiefout 6 uur vooruit: {m6:.2f} K",
             f"slechtste zone {names[worst]} {ctl[worst]:.2f} K",
             "" if m6 < 0.6 else "Meer historie (of een refit na een wijziging aan huis/zones) verbetert dit.")
    if unc:
        mu = float(_np.mean(unc))
        _chk(out, "fit_uncontrolled", "ok" if mu < 0.8 else "warn",
             f"Ongestuurde kamers: validatiefout 6 u {mu:.2f} K", "", "")
    # fit of the heat source (AppDaemon 'plant'): which heat source the last fit used and what it learned
    pinfo = (track.get("fit_last") or {}).get("plant_info") or {}
    src, hp = pinfo.get("heat_source"), _src.space(cfg)["type"] == "heat_pump"
    src_txt = {"thermal": "gemeten warmte", "meter": "gemeten verbruik x rendement", "level": "brandervermogen",
               "burner": "brander aan x vermogen", "electric": "elektrisch vermogen" + (" x COP" if hp else ""),
               "nominal": "warmtevraag van de thermostaten x nominaal vermogen (geen meting)"}.get(src)
    if not pinfo:
        _chk(out, "plant", "info", "Fit van de warmtebron: nog niet gedraaid", "", "")
    elif "skipped" in pinfo:
        _chk(out, "plant", "warn" if src == "nominal" else "info", "Fit van de warmtebron overgeslagen",
             f"{pinfo['skipped']}; warmte uit: {src_txt or src}",
             "" if src in ("thermal", "meter") else
             "Een thermische vermogenssensor plus aanvoertemperatuur en compressor maken stooklijn, "
             "COP en radiatorvermogen leerbaar." if hp else
             "Een gas- of warmtemeter plus de aanvoertemperatuur maken stooklijn en radiatorvermogen leerbaar.")
    else:
        st = pinfo.get("stooklijn_n")
        _chk(out, "plant", "ok" if (pinfo.get("usable") or 0) > 30 else "warn",
             f"Fit van de warmtebron: {pinfo.get('usable', 0)} bruikbare kwartieren",
             f"warmte uit: {src_txt or src}" + (f", stooklijn uit {st} kwartieren" if st else "")
             + (f", COP mediaan {pinfo['cop_median']:.1f}" if pinfo.get("cop_median") else ""), "")
    # tracking over the ring (1 h and 6 h)
    r1, r6 = track.get("rmse_1h_mean"), track.get("rmse_6h_mean")
    if r1 is not None:
        stt = "ok" if r1 <= 0.5 and (r6 is None or r6 <= 0.8) else "warn"
        _chk(out, "tracking", stt, f"Voorspelfout afgelopen 48 u: {r1:.2f} K (1 u)" +
             (f", {r6:.2f} K (6 u)" if r6 is not None else ""),
             f"{track.get('rmse_1h_n', 0)} kwartieren vergeleken")
    else:
        _chk(out, "tracking", "info", "Voorspelfout wordt nog opgebouwd",
             "Na 1 u (1 u vooruit) en 6 u (6 u vooruit) verschijnen de eerste vergelijkingen.")
    # structural disturbance per zone (AppDaemon 'disturbance')
    if ring:
        big = []
        for nm in names:
            pts = [v for t, v in (ring.get(f"{nm}|d") or []) if v is not None and now - 24 * 3600 <= t <= now]
            if len(pts) >= 24 and abs(float(_np.mean(pts))) > 300:
                big.append(f"{nm} {float(_np.mean(pts)):+.0f} W")
        if big:
            _chk(out, "disturbance", "warn", "Structurele warmtestoring in een zone", ", ".join(big),
                 "Een zone die al een dag meer dan 300 W afwijkt: een open raam, kachel, of een buurkamer die "
                 "niet in het model zit. Een refit neemt dit mee.")
    # plan uses more than normal to reach comfort (AppDaemon 'underestimate')
    k = summary.get("kpi") or {}
    if k.get("kwh_plan") and k.get("kwh_base") and k["kwh_plan"] > 1.15 * k["kwh_base"] \
            and (k.get("under_kh_plan") or 0) >= (k.get("under_kh_base") or 0) - 0.5:
        _chk(out, "underestimate", "warn", "Plan verbruikt meer dan normaal om comfort te halen",
             f"{k['kwh_plan']:.1f} kWh met MPC tegen {k['kwh_base']:.1f} kWh normaal",
             "Vaak: zones liggen ver onder hun voorkeur (opwarmen), of het model onderschat de warmteafgifte.")
    # goals / helper entities
    goals = summary.get("goals") or {}
    ents = dict(goals.get("entities") or {})
    # a prefix (e.g. zone_pref_prefix 'number.mpc_heating_voorkeur_') is not an entity: expand it per zone
    for key, val in list(ents.items()):
        if isinstance(val, str) and val.endswith("_"):
            ents.pop(key)
            for z in zones:
                ents[f"{key}:{z.get('id')}"] = f"{val}{z.get('id')}"
    miss = [e for e in ents.values() if isinstance(e, str) and "." in e and get_state(e) is None]
    if goals:
        _chk(out, "goals", "info" if miss else "ok",
             f"Doelen: profiel {goals.get('profile')}, lucht {goals.get('air')}, comfortklasse {goals.get('cls')}",
             (f"{len(miss)} bedieningsentiteiten ontbreken: " + ", ".join(miss[:4])) if miss else "")
    # fan / CO2 / blinds
    ex = cfg.get("extras") or {}
    fan = ex.get("fan") or {}
    if fan.get("entity"):
        st = get_state(fan["entity"])
        if st is None or st in ("unavailable", "unknown"):
            _chk(out, "fan", "fail", "Ventilator niet beschikbaar", fan["entity"], "Controleer extras.fan.entity.")
        else:
            _chk(out, "fan", "ok", "Ventilator beschikbaar",
                 f"{fan['entity']}: {get_state(fan['entity'], attribute='percentage')} %")
        co2 = fan.get("co2")
        if co2:
            v = _num(get_state(co2))
            if v is None or not (300 <= v <= 5000):
                _chk(out, "co2", "warn", "CO2-sensor voor het planmodel geeft geen bruikbare waarde", co2,
                     "Zonder bruikbare CO2 rekent de ventilatie met de vaste stand.")
            elif v >= 4900:
                _chk(out, "co2_sat", "warn", "CO2-sensor zit tegen zijn meetbereik", co2)
    bl = ex.get("blinds") or {}
    if bl.get("entity"):
        st = get_state(bl["entity"])
        if st is None or st in ("unavailable", "unknown"):
            _chk(out, "blind", "fail", "Zonwering niet gevonden", bl["entity"], "Controleer extras.blinds.entity.")
        elif get_state(bl["entity"], attribute="current_position") is None:
            _chk(out, "blind", "info", "Zonwering meldt geen positie",
                 f"{bl['entity']} heeft geen current_position: MPC kan de stand niet volgen.")
    # actuator writes of the last cycle: did every entity accept its value?
    if wrote:
        errs = wrote.get("errors") or {}
        bad = list(errs)
        if wrote.get("supply") is not None and wrote.get("supply_writable") is False:
            bad.append("supply")
        if bad:
            _chk(out, "writes", "warn", "Niet alle stuurentiteiten namen de waarde aan",
                 ", ".join(sorted(set(bad))) + (f": {next(iter(errs.values()))[:160]}" if errs else
                                                ": aanvoer-setpoint is unavailable"),
                 "Controleer of de entiteit beschikbaar is (Tuya/tado offline?) en schrijfbaar.")
        elif wrote.get("wrote"):
            _chk(out, "writes", "ok", "Alle stuurentiteiten namen de waarde aan", "")
        elif wrote.get("reason"):
            _chk(out, "writes", "info", "MPC schrijft nu niet", str(wrote.get("reason")))
    # the 8-day history (week dataset) and recorder retention
    if not week or "grid" not in week:
        _chk(out, "week", "info", "Weekhistorie nog niet geladen",
             "Wordt na de eerste cyclus op de achtergrond uit de recorder gehaald (vooruitblik, fit, backfill).")
    else:
        to = week.get("T_o")
        if to is not None and _np.isfinite(to).any():
            first = float(week["grid"][int(_np.argmax(_np.isfinite(to)))])
            days = (float(week["grid"][-1]) - first) / 86400
            if days < 6.5:
                _chk(out, "recorder", "warn", f"Recorder bewaart maar {days:.1f} dagen historie",
                     "De fit en de vooruitblik gebruiken 8 dagen.",
                     "Zet recorder: purge_keep_days op 10 of meer.")
    # learning (session / auto-learning)
    L = track.get("learn")
    la = track.get("learn_auto") or {}
    if L:
        _chk(out, "learning", "info", f"Leermodus actief tot {_time.strftime('%a %H:%M', _time.localtime(L.get('until', now)))}",
             f"{L.get('steps', 0)} kwartieren gevarieerd, € {float(L.get('cost_eur') or 0):.2f}")
    elif la.get("day") == int(now // 86400) and la.get("steps"):
        _chk(out, "learning", "ok", "Autoleermodus leert mee",
             f"vandaag {la.get('steps')} kwartieren, € {float(la.get('cost_eur') or 0):.2f}, "
             f"{la.get('dropped', 0)} overgeslagen om comfort")
    # manual changes / fallback in the last 24 h
    ev24 = [e for e in (events or []) if now - float(e.get("t", 0)) < 86400]
    manual = [e for e in ev24 if "handmatige wijziging" in str(e.get("text", "")).lower()]
    fb = [e for e in ev24 if "terugval" in str(e.get("text", "")).lower()]
    if len(manual) >= 6:
        _chk(out, "overrides", "warn", f"{len(manual)} handmatige wijzigingen in 24 u",
             "Vaak bijsturen betekent dat de voorkeur of het profiel niet past.",
             "Stel de voorkeur per ruimte in (Doelen) in plaats van de thermostaat bij te draaien.")
    elif manual:
        _chk(out, "overrides", "info", f"{len(manual)} handmatige wijziging(en) in 24 u", "")
    if fb or int(track.get("bad_cycles") or 0):
        _chk(out, "fallback", "warn", "Terugval actief of geweest in 24 u",
             f"{len(fb)} melding(en); slechte cycli nu: {int(track.get('bad_cycles') or 0)}",
             "De voorspelling week te ver af; de thermostaten kregen hun gewone setpoint.")
    # master thermostat write quota
    mw = (act or {}).get("master_writes") or {}
    if cfg.get("master") and mw.get("n") is not None:
        quota = int(cfg.get("master_max_writes", 30))
        n = int(mw.get("n") or 0)
        _chk(out, "master_writes", "warn" if n >= quota else "ok",
             f"Master thermostaat: {n} van {quota} schrijfacties vandaag",
             "" if n < quota else "Quotum op: de master blijft staan tot morgen.")
    # 7-day outlook coverage
    if outlook and outlook.get("T_o"):
        nfc = (outlook.get("T_o") or {}).get("no_forecast_h") or 0
        nsun = (outlook.get("pv") or {}).get("no_solcast_h") or 0
        if nfc > 24:
            _chk(out, "outlook_weather", "info",
                 f"Weersverwachting dekt {max(0, 168 - nfc)} van de 168 uur van de vooruitblik",
                 "Daarna rekent de vooruitblik met de laatst bekende dag en een bredere band.",
                 "Dit hangt af van de weer-integratie: een integratie met een dagverwachting van 7 dagen "
                 "(type daily) vult de rest aan.")
        if nsun > 24:
            _chk(out, "outlook_sun", "info",
                 "Geen Solcast-dagsensoren gevonden" if nsun >= 168
                 else f"Zonverwachting dekt {max(0, 168 - nsun)} van de 168 uur",
                 "Zonder dagsensoren rekent de vooruitblik zonder zon.",
                 "Voeg de Solcast-dagsensoren toe bij Configureren → Energie → Zonnepanelen (solcast_days)."
                 if nsun >= 168 else "")
        if nfc <= 24 and nsun <= 24:
            _chk(out, "outlook", "ok", "7-daagse vooruitblik: weer en zon voor alle dagen beschikbaar",
                 f"{outlook.get('members')} varianten, {outlook.get('seconds')} s")
    # price model
    pm = track.get("price_model") or {}
    if not pm.get("coef"):
        _chk(out, "price_model", "info", "Prijsvoorspeller nog niet gefit",
             pm.get("error") or "Wordt elke nacht gefit zodra er genoeg prijshistorie is.")
    else:
        r2, r2h = pm.get("r2"), pm.get("r2_hour_only")
        _chk(out, "price_model", "ok" if (r2 is not None and r2h is not None and r2 > r2h) else "info",
             f"Prijsvoorspeller gefit (R² {r2:.2f})" if isinstance(r2, (int, float)) else "Prijsvoorspeller gefit",
             "" if r2h is None else f"alleen uur-van-de-dag: R² {r2h:.2f}")
    out.extend(stale_rooms(ring, [z.get("name") for z in zones]
                           + [u.get("name") for u in uncontrolled if u.get("measured", True)], now))
    pt = bought_check(((summary or {}).get("energy") or {}).get("bought")) or price_timing(ring, now)
    if pt:
        out.append(pt)
    # cycle duration
    if cycle_s is not None and cycle_s > 60:
        _chk(out, "cycle", "warn", f"Kwartiercyclus duurt {cycle_s:.0f} s",
             "Langer dan een minuut: de HA-host is druk of de vooruitblik is zwaar (minder outlook_members).")
    return out


STALE_S = 1800      # a room temperature older than 30 min in the past ring counts as stale


def stale_rooms(ring, names, now, stale_s=STALE_S):
    """Rooms whose newest measured temperature in the 48 h past ring is older than ``stale_s``.

    Catches a dead sensor battery, a renamed entity, or a room the cycle does not log (as the
    uncontrolled rooms before v1.21.1, which only got the 6-hourly recorder backfill).
    """
    out = []
    if not ring or not names:
        return out
    old = []
    for nm in names:
        pts = [p for p in (ring.get(f"{nm}|T") or []) if p[1] is not None]
        age = now - pts[-1][0] if pts else None
        if age is None or age > stale_s:
            old.append((nm, age))
    if old:
        det = ", ".join(f"{nm}: " + ("geen meting" if a is None else f"laatste meting {a / 3600:.1f} u geleden")
                        for nm, a in old)
        _chk(out, "stale_rooms", "warn", f"Geen recente temperatuur van {len(old)} kamer(s)", det,
             "Controleer de sensor (batterij, bereik, hernoemd?). Zonder meting rekent het model op zijn "
             "voorspelling en wordt de fout groter.")
    else:
        _chk(out, "stale_rooms", "ok", "Alle kamers hebben een recente temperatuur",
             f"{len(names)} kamers, allemaal binnen {stale_s // 60} min")
    return out


BUYER = {"heat_pump": "warmtepomp", "car": "auto", "rest": "huishouden"}
DEAR = {"heat_pump": "De warmtepomp betaalt het meest boven het gemiddelde. Een hoger prijsgewicht (profiel 'Eigen') of meer voorverwarmen in "
                     "goedkope uren helpt; een kort verschil tussen dure en goedkope uren laat weinig te winnen.",
        "car": "De auto betaalt het meest boven het gemiddelde. Later laten vertrekken of een lagere prijsgrens geeft HeatMind meer goedkope uren om te laden.",
        "rest": "Het huishouden betaalt het meest boven het gemiddelde. Wasmachine, droger en vaatwasser in goedkope uren laten draaien helpt."}


def bought_check(bought):
    """What the electricity really cost against the average price, with the battery and own solar power counted (energyflow.bought).
    None when the grid is not measured."""
    day = (bought or {}).get("24")
    if not day or day["uses"]["total"]["kwh"] < 1.0 or day["uses"]["total"]["ratio"] is None:
        return None
    r = day["uses"]["total"]["ratio"]
    each = {u: day["uses"][u] for u in BUYER if (day["uses"].get(u) or {}).get("ratio") is not None}
    det = f"afgelopen 24 u, gemiddelde prijs € {day['price']:.3f}/kWh: " + ", ".join(f"{BUYER[u]} {x['ratio']:.2f}×" for u, x in each.items())
    two = ((bought.get("48") or {}).get("uses") or {}).get("total") or {}
    if two.get("ratio") is not None and bought["48"]["hours"] >= 36:
        det += f"; 48 u: {two['ratio']:.2f}×"
    # who is to blame: the use that paid the most euros above the average
    worst = max(each, key=lambda u: (each[u]["ratio"] - 1.0) * each[u]["bought_kwh"]) if each else None
    status, out = "ok" if r <= 0.97 else ("info" if r <= 1.03 else "warn"), []
    _chk(out, "price_timing", status, f"Stroom ingekocht tegen {r:.2f}× de gemiddelde prijs", det, DEAR.get(worst, "") if status == "warn" else "")
    return out[0]


def price_timing(ring, now, hours=(24, 48)):
    """Price paid per kWh by the heat pump vs the plain average price, over the last 24 h and 48 h. Only for a house without a
    grid meter: it knows nothing of a battery or solar power (see bought_check).

    Uses the past ring: electric power 'P' (W) weighted by the price at that time. A ratio below 1
    means the heat pump ran in cheaper hours than average.
    Returns one check dict, or None without enough data.
    """
    from .ring import value_at
    P = (ring or {}).get("P") or []
    pr = (ring or {}).get("price") or []
    if len(P) < 8 or len(pr) < 8:
        return None
    res = {}
    for h in hours:
        lo = now - h * 3600
        pts = [(t, float(v)) for t, v in P if t >= lo and v is not None]
        prices = [float(v) for t, v in pr if t >= lo and v is not None]
        if len(pts) < 8 or not prices:
            continue
        num = den = 0.0
        for i, (t, w) in enumerate(pts):
            dt_ = min((pts[i + 1][0] if i + 1 < len(pts) else now) - t, 3600)   # hold until the next sample
            p = value_at(pr, t, tol=3600)
            if p is None or w <= 0:
                continue
            num += w * dt_ * p
            den += w * dt_
        if den <= 0:
            continue
        kwh = den / 3.6e6
        res[h] = {"ratio": num / den / (sum(prices) / len(prices)), "kwh": kwh, "paid": num / den}
    if 24 not in res or res[24]["kwh"] < 1.0:
        return None
    r = res[24]["ratio"]
    status = "ok" if r <= 0.97 else ("info" if r <= 1.03 else "warn")
    det = f"afgelopen 24 u: {res[24]['kwh']:.1f} kWh voor gemiddeld € {res[24]['paid']:.3f}/kWh ({r:.2f}× het gemiddelde)"
    if 48 in res:
        det += f"; 48 u: {res[48]['ratio']:.2f}×"
    out = []
    _chk(out, "price_timing", status, f"Stroom ingekocht tegen {r:.2f}× de gemiddelde prijs", det,
         "" if status == "ok" else "De verwarming draait niet vooral in de goedkope uren. Een hoger "
         "prijsgewicht (profiel 'Eigen') of meer voorverwarmen in goedkope uren helpt; een kort "
         "verschil tussen dure en goedkope uren laat weinig te winnen.")
    return out[0]


def _val(get_state, e):
    if not e or get_state is None:
        return None
    try:
        return _num(get_state(e))
    except Exception:  # noqa: BLE001
        return None


def electric_checks(out, cfg, get_state, bat, outlook):
    """Sanity of the electric side: battery entities and numbers, grid-meter sign, sell vs buy price,
    control without a power entity, backup and comparison entities that do not report."""
    cap = _num(cfg.get("battery_capacity_kwh"))
    soc_e = cfg.get("battery_soc")
    if cap and cap > 0:
        soc = _val(get_state, soc_e)
        if not soc_e:
            _chk(out, "battery_soc", "warn", "Batterij zonder laadtoestand",
                 f"Capaciteit {cap:g} kWh is ingesteld maar geen laadtoestand-entiteit.",
                 "Kies bij Configureren → Energie de sensor met de laadtoestand (%), anders plant HeatMind vanaf een aanname.")
        elif soc is None:
            _chk(out, "battery_soc", "warn", "Laadtoestand van de batterij leest niet", f"{soc_e} heeft geen getal.",
                 "Controleer de omvormer-koppeling (Modbus/ESPHome).")
        elif not 0 <= soc <= 100:
            _chk(out, "battery_soc", "fail", "Laadtoestand buiten 0–100 %", f"{soc_e} = {soc:g}",
                 "HeatMind verwacht een percentage; is dit een sensor in kWh of Wh? Kies de %-sensor.")
        elif cap > 200:
            _chk(out, "battery_cap", "warn", "Batterijcapaciteit lijkt in Wh", f"{cap:g} kWh",
                 "Vul de bruikbare capaciteit in kWh in (bijv. 32, niet 32000).")
        else:
            _chk(out, "battery_soc", "ok", "Batterij leest", f"{soc:.0f} % van {cap:g} kWh")
    # control on but nothing to write to
    ex = cfg.get("extras") or {}
    bcfg = ex.get("battery") or {}
    if (bat or {}).get("control") and not bcfg.get("power"):
        _chk(out, "battery_control", "warn", "Batterijsturing staat aan zonder vermogen-entiteit",
             "Er wordt niets geschreven.", "Kies bij Configureren → Apparaten → Thuisbatterij het vermogen-setpoint, of zet Batterijsturing uit.")
    if (bat or {}).get("control") and bcfg.get("power") and not bcfg.get("actual"):
        _chk(out, "battery_follow", "info", "Batterij wordt gestuurd zonder controle van het gemeten vermogen",
             "", "Kies het gemeten batterijvermogen in de batterij-instellingen: dan zet HeatMind de sturing uit als de batterij niet volgt.")
    # EV configured but no charge plan reaches the outlook (issue B): without a 'current' entity
    # HeatMind does not plan itself, and the plan/entity sensor must carry a HAEO 'forecast'
    # attribute. Without one the outlook falls back to last week's measured pattern — or stays blind
    # when no measured power sensor is configured either.
    ev = ex.get("ev") or {}
    if ev and not ev.get("current"):
        pe = ev.get("plan") or ev.get("entity")
        fc = None
        if pe and get_state is not None:
            try:
                fc = get_state(pe, attribute="forecast")
            except Exception:  # noqa: BLE001
                fc = None
        if not fc:
            # a measured W source for the week-profile fallback: 'power' or 'entity' (the HAEO
            # 'plan' sensor reports its state in kW, so it does not count as one)
            measured = ev.get("power") or ev.get("entity")
            _chk(out, "ev_plan", "info" if measured else "warn", "EV zonder laadplan in de vooruitblik",
                 (f"{pe} heeft geen forecast-attribuut; " if pe else "geen plan-sensor ingesteld; ")
                 + ("de vooruitblik gebruikt het gemeten EV-patroon van afgelopen week."
                    if measured else "de vooruitblik ziet het EV-verbruik niet (ev_h = 0)."),
                 "Zet bij Configureren → Apparaten → Elektrische auto een HAEO-sensor met forecast-attribuut bij 'plan', "
                 "of vul de laadstroom-entiteit in ('current') zodat HeatMind zelf plant.")
    # sell above buy: arbitrage without limit
    pn, sn = (bat or {}).get("price_now"), (bat or {}).get("sell_now")
    if pn is not None and sn is not None and sn > pn + 0.02:
        _chk(out, "sell_price", "warn", "Verkoopprijs hoger dan de koopprijs", f"koop {pn:.3f}, verkoop {sn:.3f} €/kWh",
             "Klopt de teruglever-entiteit (inclusief/exclusief belasting)? Zo niet, dan plant de batterij om te verkopen.")
    # grid meter sign: exporting solar must show negative
    gp = cfg.get("grid_power")
    if gp and get_state is not None:
        ents = [gp] if isinstance(gp, str) else list(gp)

        def _w(e):
            v = _val(get_state, e)
            try:
                u = str(get_state(e, "unit_of_measurement") or "").lower()
            except TypeError:
                u = ""
            return None if v is None else (v * 1000.0 if u == "kw" else v)
        vals = [_w(e) for e in ents]
        vals = [v for v in vals if v is not None]
        pv, house = _val(get_state, cfg.get("pv")), _val(get_state, cfg.get("house_power"))

        def _unit(e):
            try:
                return str(get_state(e, "unit_of_measurement") or "").lower()
            except TypeError:
                return ""
        energy = [e for e in ents + list(cfg.get("grid_export") or []) if _unit(e) in ("kwh", "wh", "mwh")]
        if energy:
            _chk(out, "grid_power", "error", "Netvermogen is een energiemeter (kWh), geen vermogen",
                 ", ".join(energy),
                 "Kies de vermogenssensor van de slimme meter (W of kW), bv. ..._power_consumption; een kWh-teller "
                 "telt als enorme afname en maakt de zekering, de stroomstoring-check en de batterij onbruikbaar.")
        elif not vals:
            _chk(out, "grid_power", "warn", "Netvermogen leest niet", ", ".join(ents), "Controleer de slimme-meter-entiteiten.")
        elif pv is not None and house is not None and pv > house + 1500 and sum(vals) > 500 and not cfg.get("grid_export"):
            _chk(out, "grid_power", "warn", "Netvermogen lijkt het verkeerde teken te hebben",
                 f"zon {pv:.0f} W, huis {house:.0f} W, net {sum(vals):.0f} W",
                 "Bij teruglevering hoort het netvermogen negatief te zijn. Meet je meter teruglevering apart? Vul die in bij 'teruglevering'.")
    # power-failure sensor and comparison entities
    gs = cfg.get("grid_status")
    if gs and get_state is not None:
        try:
            v = get_state(gs)
        except Exception:  # noqa: BLE001
            v = None
        if v in (None, "unknown", "unavailable"):
            _chk(out, "grid_status", "warn", "Netstatus-entiteit leest niet", gs,
                 "Zonder deze herkent HeatMind een stroomstoring niet.")
    cmp_ = (bat or {}).get("compare") or {}
    for key, title in (("compare_battery_soc", "HAEO-vergelijking"), ("compare_load", "HAFO-vergelijking")):
        if cfg.get(key) and not cmp_.get("soc" if key == "compare_battery_soc" else "load"):
            _chk(out, key, "info", f"{title}: geen voorspelling gevonden", str(cfg.get(key)),
                 "De entiteit heeft geen 'forecast'-attribuut met tijd en waarde, of loopt niet in de komende uren.")


def water_check(out, w):
    """Water meter: leak (fail), meter unavailable (warn), else the 24 h figures (ok)."""
    if not w or not w.get("configured"):
        return
    if not w.get("available"):
        _chk(out, "water", "warn", "Watermeter niet beschikbaar",
             "", "Controleer de watermeter-entiteit; lekdetectie en de COP-splitsing staan stil.")
        return
    lk = (w.get("leak") or {}).get("kind")
    if lk:
        _chk(out, "water", "fail", "Mogelijk waterlek", (w.get("leak") or {}).get("detail", ""),
             "Controleer kranen, toiletspoeling en leidingen; sluit de hoofdkraan als je het niet vindt.")
        return
    parts = [f"{w.get('litres_24h', 0):.0f} L in 24 u, {w.get('draws_24h', 0)} tappingen"]
    if w.get("hot_share") is not None:
        parts.append(f"{100 * w['hot_share']:.0f} % warm water")
    if w.get("cop_dhw") is not None:
        parts.append(f"COP warm water {w['cop_dhw']:.1f}")
    _chk(out, "water", "ok", "Watermeter: geen lek", ", ".join(parts))


def kalman_check(out, k, now):
    """The Kalman filter must get the known heat inputs every cycle (radiators, sun, internal, ventilation).
    Without them the per-room disturbance absorbs that heat and the plan counts it twice."""
    if not k:
        return
    if not k.get("ok"):
        _chk(out, "kalman_inputs", "fail", "Kalmanfilter krijgt geen warmte-invoer",
             k.get("error", ""), "Meld dit met het diagnostiekbestand: de voorspelling is zo minder goed.")
    elif now - float(k.get("t") or 0) > 3600:
        _chk(out, "kalman_inputs", "warn", "Kalmanfilter-invoer al een uur niet bijgewerkt", "", "")
    else:
        _chk(out, "kalman_inputs", "ok", "Kalmanfilter krijgt de bekende warmte",
             f"radiatoren {k.get('radiators', 0):.0f} W, passief {k.get('passive', 0):.0f} W, "
             f"zon/intern {k.get('known', 0):.0f} W, ventilatie {k.get('vent', 0):.0f} W"
             + (f", douche {k['shower']:.0f} W" if k.get("shower") else ""))


def _finite(v):
    import math
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


COOL_UNAVAIL_WARN_S = 6 * 3600


def cooling_check(out, cfg, get_state, act, now):
    """Cooling entities (climate / work-mode of the heat pump, extras 'cooling').

    Some heat pumps' climate entity drops out now and then (Tuya); in winter that has no effect,
    because heating does not go through it. So: unavailable for more than 6 h = warn, and fail only
    when cooling is in season (summer mode on). The first moment an entity was seen unavailable is
    kept in ``act['unavail_since']``.
    """
    ex = (cfg or {}).get("extras") or {}
    c = ex.get("cooling") or (cfg or {}).get("cooling") or {}
    if not c or not c.get("enabled"):
        return
    since = act.setdefault("unavail_since", {})
    ents = [e for e in (c.get("climate"), c.get("work_mode")) if e]
    if not ents:
        return
    bad = []
    for e in ents:
        if _available(get_state, e):
            since.pop(e, None)
            continue
        t0 = since.setdefault(e, float(now))
        if now - t0 > COOL_UNAVAIL_WARN_S:
            bad.append(f"{e} ({(now - t0) / 3600:.0f} u)")
    if not bad:
        _chk(out, "cooling_entities", "ok", "Koel-entiteiten beschikbaar")
        return
    summer = bool(act.get("cool_summer"))
    _chk(out, "cooling_entities", "fail" if summer else "warn",
         "Koel-entiteit al lang niet beschikbaar" + ("" if summer else " (winter: geen gevolg)"),
         ", ".join(bad),
         "Herstart of herlaad de integratie die koelt." + ("" if summer else
                                                            " In de winter loopt verwarmen er niet via; koelen wel."))


SHOWER_B_FLAG_W = 400.0


def shower_check(out, act):
    """Shower room: what was detected today, and a flag when its learned constant gain grows large.

    The shower room's constant gain may be a few hundred watts (pipes, a hot-water cupboard); above
    SHOWER_B_FLAG_W it would hide a real fault (heating left on, a leaking pipe), so it is shown.
    """
    day = act.get("shower_day")
    b = act.get("shower_b")
    if day is None and b is None:
        return
    log = act.get("shower_log") or []
    det = f"vandaag {day.get('events', 0)} douchebeurt(en), ≈ {day.get('kwh', 0.0):.1f} kWh warm water" if day else ""
    if log:
        wk = log[-7:]
        det += f"; 7 dagen gemiddeld {sum(d['events'] for d in wk) / len(wk):.1f} per dag"
    if b is not None and b > SHOWER_B_FLAG_W:
        _chk(out, "shower", "warn", f"Doucheruimte: constante warmte {b:.0f} W",
             det, "Boven 400 W: kijk of er verwarming aan staat of een leiding lekt; de storingsmelder ziet dit "
                  "anders niet meer.")
    else:
        _chk(out, "shower", "ok", "Doucheruimte" + (f": constante warmte {b:.0f} W" if b is not None else ""), det)
