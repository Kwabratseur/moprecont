"""Companion integrations: HAEO (electrical optimiser) and HAFO (load forecasts).

HeatMind plans the heat, HAEO plans the electricity. Two links:

1. HeatMind -> HAEO: ``sensor.mpc_heating_heat_pump_power_forecast`` publishes the planned electrical
   power of the heat pump (kW, ``forecast`` attribute of {time, value}, the format HAEO reads), so
   HAEO can use it as a Load element instead of guessing the heat pump from history.
2. HAEO -> HeatMind: HAEO's ``*_power_balance_shadow_price`` is the marginal cost of a kWh at a node
   (battery, PV and grid limits included). Used as the price sensor, HeatMind plans heat against what
   a kWh really costs in this house. Its ``forecast`` attribute is read like any price forecast.
   Internal-gain sensors with a ``forecast`` attribute (HAEO load outputs, HAFO forecasts) become a
   per-step internal-gains series instead of a constant.

``suggest()`` proposes config-flow values from what these (and common price/PV integrations)
already provide, so the many entities they create do not have to be found by hand.
"""
import datetime as _dt
import re

import numpy as np

from .sources import appliance_w

HP_FORECAST_ENTITY = "sensor.mpc_heating_heat_pump_power_forecast"

_SKIP_LOAD = re.compile(r"(^|_)(ev|car|solar|pv|grid|battery|heat_?pump|warmtepomp|base_load|load)(_|$)")


def _ts(v):
    if isinstance(v, _dt.datetime):
        return v.timestamp()
    if isinstance(v, str):
        try:
            return _dt.datetime.fromisoformat(v).timestamp()
        except ValueError:
            return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def to_watts(value, unit):
    u = (unit or "").strip()
    f = {"kW": 1000.0, "MW": 1e6, "W": 1.0}.get(u, 1.0)
    return float(value) * f


def forecast_series(state, grid, cap=None):
    """W per grid step from an entity's ``forecast`` attribute ({time|start|datetime, value}); None
    when it has none. Before the first point the state is used, after the last the last value."""
    if state is None:
        return None
    attrs = getattr(state, "attributes", None) or {}
    fc = attrs.get("forecast")
    if not isinstance(fc, list) or not fc:
        return None
    unit = attrs.get("unit_of_measurement")
    pts = []
    for f in fc:
        if not isinstance(f, dict):
            continue
        t = _ts(f.get("time", f.get("start", f.get("datetime"))))
        v = f.get("value")
        if t is None or v is None:
            continue
        try:
            pts.append((t, to_watts(v, unit)))
        except (TypeError, ValueError):
            continue
    if not pts:
        return None
    pts.sort()
    ts = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts])
    grid = np.asarray(grid, float)
    idx = np.searchsorted(ts, grid, side="right") - 1
    out = np.where(idx >= 0, vs[np.clip(idx, 0, len(vs) - 1)], np.nan)
    try:
        now_w = to_watts(float(state.state), unit)
    except (TypeError, ValueError):
        now_w = vs[0]
    out = np.where(np.isnan(out), now_w, out)
    out = np.maximum(out, 0.0)
    if cap is not None:
        out = np.minimum(out, float(cap))
    return out


def forecast_map(states):
    """{measured entity: HAFO forecast entity} from the HAFO helpers present (their ``source_entity``)."""
    out = {}
    for st in states or []:
        a = getattr(st, "attributes", None) or {}
        src = a.get("source_entity")
        if src and isinstance(a.get("forecast"), list):
            out.setdefault(src, st.entity_id)
    return out


_HP = re.compile(r"heat_?pump|warmtepomp|machine_power|compressor|(^|_)gas(_|$)|boiler|ketel|burner|brander|stadsverwarming|district_heat")
_EV = re.compile(r"(^|_)(ev|car|auto|laadpaal|charger|wallbox)(_|$)|\d+_\d+_\d+_\d+")
_TOTAL = re.compile(r"meter|total|consumption|verbruik|grid|net_|_rest|rest_|house|huis|switchboard")


def hafo_pairs(states, hp_power=None):
    """HAFO forecast helpers with what they are based on, sorted appliance-first:
    [{"source", "forecast", "name", "kind"}], kind = appliance | heat_pump | ev | total. Only appliances
    are internal heat; the heat pump, the EV and whole-house meters would count heat twice or outside."""
    names = {}
    for st in states or []:
        names[st.entity_id] = (getattr(st, "attributes", None) or {}).get("friendly_name") or st.entity_id
    out = []
    for src, fc in sorted(forecast_map(states).items()):
        key = f"{src} {fc} {names.get(src, '')}".lower()
        if hp_power and src == hp_power or _HP.search(key):
            kind = "heat_pump"
        elif _EV.search(key):
            kind = "ev"
        elif _TOTAL.search(key):
            kind = "total"
        else:
            kind = "appliance"
        out.append({"source": src, "forecast": fc, "name": names.get(src, src), "kind": kind})
    order = {"appliance": 0, "total": 1, "heat_pump": 2, "ev": 3}
    return sorted(out, key=lambda p: (order[p["kind"]], p["source"]))


def internal_series(states_get, entities, grid, now_total, cap=None, pairs=None):
    """Internal gains per step: an entity follows its own ``forecast`` attribute, else its HAFO forecast
    (``pairs``: measured -> forecast entity), else stays at its current value. None when nothing has a
    forecast (the plan then keeps the constant). The measured sensors stay the input of the fit."""
    total = np.zeros(len(grid))
    any_fc = False
    pairs = pairs or {}
    for e in entities:
        st = states_get(e)
        s = forecast_series(st, grid)
        if s is None and pairs.get(e):
            s = forecast_series(states_get(pairs[e]), grid)
        if s is not None:
            total += s
            any_fc = True
        else:
            try:
                total += (appliance_w(float(st.state), st.attributes.get("unit_of_measurement")) or 0.0) if st is not None else 0.0
            except (TypeError, ValueError):
                pass
    if not any_fc:
        return None
    if cap is not None:
        total = np.minimum(total, float(cap))
    return total


def hp_forecast(series):
    """Plan series (t0, step_s, P in W) -> (state kW, [{time, value kW}]) for HAEO."""
    if not isinstance(series, dict) or not series.get("P"):
        return None, []
    t0, dt = float(series.get("t0") or 0), float(series.get("step_s") or 900)
    fc = [{"time": _dt.datetime.fromtimestamp(t0 + i * dt, _dt.timezone.utc).isoformat(),
           "value": round(float(p) / 1000.0, 3)} for i, p in enumerate(series["P"])]
    return fc[0]["value"], fc


# ------------------------------------------------------------------ config-flow suggestions
def suggest(states):
    """{config key: suggested value} from the entities present. ``states``: iterable of State.

    - price: HAEO power-balance shadow price (marginal kWh cost incl. battery/PV), else a Nord Pool /
      EnergyZero / Tibber current price;
    - price_fallback: the HAEO grid import price number and the plain market price;
    - solcast_now / solcast_days: Solcast;
    - internal_gains: HAEO load outputs of single appliances (power with a forecast), else HAFO
      forecasts of appliance power sensors;
    - presence: all person.* entities;
    - weather: the first weather entity.
    """
    states = list(states or [])
    ids = {}
    for s in states:
        ids[s.entity_id] = s
    keys = sorted(ids)
    out = {}

    shadow = [e for e in keys if e.startswith("sensor.") and e.endswith("_power_balance_shadow_price")]
    market = [e for e in keys if e.startswith("sensor.") and (
        re.search(r"nordpool|energyzero_today_energy_(all_in_)?current_hour_price|tibber.*price|"
                  r"frank_energie.*current.*price|entsoe.*current", e))]
    market.sort(key=lambda e: (0 if "all_in" in e else 1, e))
    if shadow:
        out["price"] = shadow[0]
    elif market:
        out["price"] = market[0]
    fb = [e for e in keys if e == "number.grid_import_price"] + [m for m in market if m != out.get("price")]
    if fb:
        out["price_fallback"] = fb[:2]

    sol_days = [e for e in keys if re.search(r"solcast.*forecast_(today|tomorrow|day_\d)", e)]
    if sol_days:
        out["solcast_days"] = sol_days[:7]
    sol_now = [e for e in keys if re.search(r"solcast.*(power_now|forecast_this_hour)", e)]
    if sol_now:
        out["solcast_now"] = sol_now[0]

    haeo_loads = []
    for e in keys:
        st = ids[e]
        a = getattr(st, "attributes", {}) or {}
        if not (e.startswith("sensor.") and e.endswith("_power") and isinstance(a.get("forecast"), list)):
            continue
        name = e[len("sensor."):-len("_power")]
        if _SKIP_LOAD.search(name) or name.startswith("grid"):
            continue
        if a.get("unit_of_measurement") not in ("kW", "W"):
            continue
        haeo_loads.append(e)
    hafo = [e for e in keys if e.startswith("sensor.") and e.endswith("_power_forecast")
            and not _SKIP_LOAD.search(e[len("sensor."):-len("_power_forecast")])
            and e != HP_FORECAST_ENTITY]
    measured = [p["source"] for p in hafo_pairs(states) if p["kind"] == "appliance"]
    if measured:                  # measured sensors (fit) whose HAFO forecasts are used for planning
        out["internal_gains"] = measured
    elif haeo_loads:
        out["internal_gains"] = haeo_loads
    elif hafo:
        out["internal_gains"] = hafo

    persons = [e for e in keys if e.startswith("person.")]
    if persons:
        out["presence"] = persons
    weather = [e for e in keys if e.startswith("weather.")]
    if weather:
        out["weather"] = weather[0]
    return out
