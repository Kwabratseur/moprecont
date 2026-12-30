"""Near-realtime live snapshot for the HACS integration (the live.json equivalent of the AppDaemon app).

The AppDaemon app writes live.json every 60 s with fresh measured values; the full mpc.json only changes
per 15-min cycle. Here the coordinator refreshes a small ``live`` dict on the same 60 s cadence and the
status sensor exposes it as an attribute, so dashboards can poll near-realtime data without the iframe.

Pure python: the engine/coordinator feeds a state accessor in.
"""
import math
import time

from . import sources as src_mod


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def build_live(cfg, zones, get_state, marker_on, next_cycle_in_s=None, track=None, now=None):
    """Live snapshot (near-realtime measurements + mode), like the AppDaemon app's live.json.

    Args:
        cfg: effective config dict (t_out, hp_power, price, master, extras, ...).
        zones: engine zones (id, name, climate, sensor).
        get_state: accessor get_state(entity, attribute=None) -> state value or None.
        marker_on: whether switch.mpc_heating_active is on (this integration in control).
        next_cycle_in_s: seconds until the next 15-min MPC cycle (countdown for the dashboard).
        track: optional trust track (mode/fallback info).
        now: epoch seconds (defaults to time.time(); injectable for tests).

    Returns:
        Plain dict, JSON-serialisable, published as the ``live`` attribute of sensor.mpc_heating_status.
    """
    now = time.time() if now is None else float(now)
    ex = cfg.get("extras") or {}
    t_out = _num(get_state(cfg.get("t_out"))) if cfg.get("t_out") else None
    if t_out is None and cfg.get("t_out_fallback"):
        t_out = _num(get_state(cfg.get("t_out_fallback")))
    live = {
        "t": int(now),
        "mode": "active" if marker_on else "shadow",
        "marker": bool(marker_on),
        "t_out": None if t_out is None else round(t_out, 1),
        "price": _num(get_state(cfg.get("price"))) if cfg.get("price") else None,
        "hp_power_w": src_mod.watts(_num(get_state(cfg.get("hp_power"))), get_state(cfg.get("hp_power"), attribute="unit_of_measurement"))
        if cfg.get("hp_power") else None,
        "next_cycle_in_s": None if next_cycle_in_s is None else int(next_cycle_in_s),
        "zones": {},
        "fallback": None,
    }
    if track:
        live["fallback"] = track.get("fallback_reason")
        live["rmse_1h_mean"] = track.get("rmse_1h_mean")
    for z in zones or []:
        ent = z.get("climate")
        # every zone gets an entry (same order as the dashboard's zones), also without a thermostat
        st = get_state(ent) if ent else None
        sp = get_state(ent, attribute="temperature") if ent else None
        cur = get_state(ent, attribute="current_temperature") if ent else None
        hvac = get_state(ent, attribute="hvac_action") if ent else None
        sensor = z.get("sensor")
        if cur is None and sensor:
            cur = _num(get_state(sensor))
        live["zones"][z.get("id") or ent or z.get("name")] = {
            "name": z.get("name"),
            "state": st,
            "sp": None if _num(sp) is None else round(float(_num(sp)), 2),
            "t": None if _num(cur) is None else round(float(_num(cur)), 2),
            "hvac_action": hvac,
        }
    fan = (ex.get("fan") or {}).get("entity")
    if fan:
        live["fan_pct"] = _num(get_state(fan, attribute="percentage"))
        live["fan_state"] = get_state(fan)
    bl = (ex.get("blinds") or {}).get("entity")
    if bl:
        live["blinds_pos"] = _num(get_state(bl, attribute="current_position"))
    tank = ((ex.get("boiler") or cfg.get("boiler") or {}).get("tank"))
    if tank:
        live["tank_c"] = _num(get_state(tank))
    # extra present-moment values for the dashboard tiles (AppDaemon now_values shape, see publish)
    if cfg.get("supply_setpoint"):
        live["sup_sp"] = _num(get_state(cfg["supply_setpoint"]))
    if cfg.get("hp_outlet"):
        live["outlet"] = _num(get_state(cfg["hp_outlet"]))
    if cfg.get("master"):
        live["master_sp"] = _num(get_state(cfg["master"], attribute="temperature"))
    if cfg.get("ventilation"):
        live["Qv"] = _num(get_state(cfg["ventilation"]))
    if fan and get_state(fan) == "off":
        live["fan_pct"] = 0.0
    boiler = ex.get("boiler") or cfg.get("boiler") or {}
    if boiler.get("entity"):
        live["tank_sp"] = _num(get_state(boiler["entity"]))
    evc = ex.get("ev") or {}
    ev_pow = evc.get("power") or evc.get("entity") or evc.get("plan")   # measured car power (W)
    if ev_pow:
        live["ev_w"] = _num(get_state(ev_pow))
    if evc.get("soc"):
        live["ev_soc"] = _num(get_state(evc["soc"]))
    if cfg.get("hp_capacity_kw") and live.get("hp_power_w") and src_mod.space(cfg)["type"] == "heat_pump":
        q = src_mod.watts(_num(get_state(cfg["hp_capacity_kw"])), get_state(cfg["hp_capacity_kw"], attribute="unit_of_measurement"), 1000.0)
        if q is not None and live["hp_power_w"] > 150:
            c = q / live["hp_power_w"]
            live["cop"] = round(c, 2) if 0.8 < c < 9 else None
    bat = cfg.get("battery_soc")
    if bat:
        soc = _num(get_state(bat))
        live["battery_soc"] = None if soc is None else round(soc, 1)
    if bat and cfg.get("battery_capacity_kwh"):
        live["battery_soc"] = None if soc is None else round(soc, 1)
        live["battery_kwh"] = round(soc / 100.0 * float(cfg["battery_capacity_kwh"]), 2) if soc is not None else None
    return live
