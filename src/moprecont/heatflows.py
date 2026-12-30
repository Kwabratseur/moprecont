"""Heat flows through the house for the Sankey / house page (port of the AppDaemon heat_flows app),
computed on the FITTED RC model instead of hand-entered U-values and areas.

Every flow is a conductance of the model times a live temperature difference, so the picture is
exactly what the MPC plans with (and improves with every nightly fit):

  facade (walls + windows)  zone -> outdoor            "gevel/ramen" edges
  roof / ceiling            top zones -> attic/outdoor "dak" / "plafond" edges
  floor / crawl space       ground mass -> outdoor     "kruipruimte" edge (mass temperature from the
                                                       estimator, the zone mean without one)
  ventilation               rho·c · Qv · (T_in − T_out)
  between rooms             inner-wall and floor edges, positive = from the first to the second room
  between floors            the slab between mass layers

Gains: heat pump (measured thermal output, or electric × COP, while it is not loading the boiler),
electricity indoors (the internal-gains sensors, capped), sun through the windows (the model's
window gain), people. Storage = gains − losses (into the thermal mass, or model error).

Room temperatures use a fallback chain per room (temp_sources), so one dead sensor does not stop
the model: the primary (thermostat / room sensor), then extra sensors in tiers (mean within a tier),
then a wall-box model T = a + b·T_box + c·T_out. The source in use is reported per room
(sensor.hf_data_quality) with the extra error it brings.
"""
import numpy as np

RHO_C = 1204 / 3600            # W per (m³/h·K)
PERSON_W = (60, 70)            # W per person at night / by day
UNKNOWN_ERR_K = 1.5


def _f(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def zone_temp(room, get, t_out, src_cfg=None, wall_fit=None):
    """(temperature, source, extra error K) for a room along its fallback chain.

    get(entity, attribute=None) -> value. src_cfg: {"tiers": [[entity, ...], ...], "wall": [box, a, b, c]}.
    wall_fit: fitted {"a", "b", "c", "rmse"} for the wall box (wins over configured coefficients).
    """
    src_cfg = src_cfg or {}
    ent = room.get("climate") if room.get("controlled") else room.get("sensor")
    if ent:
        v = _f(get(ent, "current_temperature")) if ent.startswith("climate.") else _f(get(ent))
        if v is not None and 5.0 <= v <= 40.0:
            return v, "primary", 0.0
    tiers = list(src_cfg.get("tiers") or [])
    if room.get("controlled") and room.get("sensor"):
        tiers.insert(0, [room["sensor"]])
    for tier in tiers:
        vals = [_f(get(e)) for e in tier]
        vals = [v for v in vals if v is not None and 5.0 <= v <= 40.0]
        if vals:
            return float(np.mean(vals)), "fallback", 0.0
    wall = src_cfg.get("wall")
    if wall and t_out is not None:
        box = _f(get(wall[0]))
        if box is not None and 0.0 <= box <= 60.0:
            a, b, c = (wall_fit["a"], wall_fit["b"], wall_fit["c"]) if wall_fit else (wall[1], wall[2], wall[3])
            t = float(a) + float(b) * box + float(c) * float(t_out)
            if 5.0 <= t <= 40.0:
                return t, "wall model", float((wall_fit or {}).get("rmse") or UNKNOWN_ERR_K)
    return None, "geen", UNKNOWN_ERR_K


def fit_wall(T_room, T_box, T_out, min_n=200):
    """Least-squares T_room = a + b·T_box + c·T_out on matching samples, or None."""
    T_room, T_box, T_out = (np.asarray(x, float) for x in (T_room, T_box, T_out))
    ok = np.isfinite(T_room) & np.isfinite(T_box) & np.isfinite(T_out)
    if ok.sum() < min_n:
        return None
    X = np.column_stack([np.ones(ok.sum()), T_box[ok], T_out[ok]])
    coef, *_ = np.linalg.lstsq(X, T_room[ok], rcond=None)
    rmse = float(np.sqrt(np.mean((X @ coef - T_room[ok]) ** 2)))
    return {"a": round(float(coef[0]), 4), "b": round(float(coef[1]), 4), "c": round(float(coef[2]), 4),
            "rmse": round(rmse, 2), "n": int(ok.sum())}


def compute(mc, p, rooms, temps, t_out, t_att=None, Tm=None, qv=0.0, gains=None, sources=None,
            plant=None, hour=12, source="Warmtepomp"):
    """The heat balance (W) on the model's conductances. Keys match the house page contract.

    rooms: model order (id, name); temps: {room id: °C}; Tm: mass-node temperatures (estimator) or None.
    source: what the heat source is called (sources.system).
    gains: {"heating", "water", "dhw", "electric", "solar", "people"} in W; "water" is the part of "heating" that
    comes out of the heating water and not straight from the heat pump.
    """
    r = lambda v, n=1: round(float(v), n)                 # plain numbers: they end up in the attributes of a sensor
    gains = dict(gains or {})
    ids = [r["id"] for r in rooms][:mc.NZ]
    T = np.array([temps.get(i, np.nan) for i in ids], float)
    if t_out is None or not np.isfinite(T).any():
        return None
    T = np.where(np.isfinite(T), T, np.nanmean(T))
    t_att = t_out if t_att is None else t_att
    Tm = np.asarray(Tm, float) if Tm is not None else np.array([np.nanmean(T)] * mc.NF)
    node = lambda n: t_out if n == "out" else t_att if n == "attic" else (T[n] if n < mc.NZ else Tm[n - mc.NZ])
    walls = roof = floor = 0.0
    per_zone, flows, between = {}, {}, {}
    for a, b, G, kind in mc.network_edges(p):
        q = float(G) * (node(a) - node(b))
        if kind == "gevel/ramen":
            walls += q
            per_zone[ids[a]] = r(q, 1)
        elif kind in ("dak", "plafond"):
            roof += q
            per_zone[ids[a]] = r(per_zone.get(ids[a], 0.0) + q, 1)
        elif kind == "kruipruimte":
            floor += q
        elif kind in ("binnen", "vloer/plafond") and isinstance(a, int) and isinstance(b, int):
            flows[f"{ids[a]}>{ids[b]}"] = r(q, 1)
        elif kind == "vloer tussen":
            between[f"massa{a - mc.NZ}>massa{b - mc.NZ}"] = r(q, 1)
    t_in = float(np.mean(T))
    vent = RHO_C * float(qv or 0.0) * (t_in - t_out)
    losses = walls + roof + floor + vent
    g_heat = float(gains.get("heating") or 0.0)
    g_water = min(float(gains.get("water") or 0.0), g_heat)
    g_el = float(gains.get("electric") or 0.0)
    g_sun = float(gains.get("solar") or 0.0)
    g_ppl = float(gains.get("people") or 0.0)
    total = g_heat + g_el + g_sun + g_ppl
    srcs = sources or {}
    return {"flows": flows, "between_floors": between, "per_zone": per_zone,
            "gains": r(g_el + g_sun + g_ppl, 1), "losses": r(losses, 1),
            "storage": r(total - losses, 1),
            "gain_solar": r(g_sun, 1), "gain_electric": r(g_el, 1), "gain_people": r(g_ppl, 1),
            "gain_heating": r(g_heat, 1), "gain_water": r(g_water, 1), "dhw": r(float(gains.get("dhw") or 0.0), 1),
            "walls": r(walls, 1), "windows": 0.0, "roof": r(roof, 1), "floor": r(floor, 1),
            "vent": r(vent, 1), "infil": 0.0, "roofwin": 0.0,
            "dT": r(t_in - t_out, 2), "t_in": r(t_in, 2), "t_out": r(t_out, 2),
            "model_h": r(float(mc.model_h(p)), 1), "basis": "gefit RC-model",
            "t_sources": {k: v[0] for k, v in srcs.items()},
            "sources": [{"name": n, "w": r(max(v, 0.0), 1)} for n, v in
                        ((source, g_heat - g_water), ("Verwarmingswater", g_water), ("Elektriciteit binnen", g_el), ("Zon door ramen", g_sun),
                         ("Mensen", g_ppl))],
            "sinks": [{"name": n, "w": r(max(v, 0.0), 1)} for n, v in
                      (("Gevel en ramen", walls), ("Dak", roof), ("Vloer / kruipruimte", floor), ("Ventilatie", vent))]}


def split_rest(rest, lasting, outside=0.0):
    """What the heat balance leaves over now (W, + = more comes in than goes out), as {stored, outside, unexplained}.

    Heat that is left over now and comes back later the same day went into the floors, walls and furniture: over a day that
    is zero by itself. Only what stays on the same side for a whole day (``lasting``, the mean of 24 hours) is not storage.
    Of that, ``outside`` is known: electricity that the nightly fit found not to warm the rooms (drain water, a shed, a
    cooker hood). The rest nobody can explain. Without a day of history everything counts as stored."""
    if lasting is None or rest * lasting <= 0:
        return {"stored": rest, "outside": 0.0, "unexplained": 0.0}
    stays = min(abs(rest), abs(lasting)) * (1.0 if rest > 0 else -1.0)
    out = min(max(stays, 0.0), max(float(outside or 0.0), 0.0))
    return {"stored": rest - stays, "outside": out, "unexplained": stays - out}


def people_w(n_people, hour):
    return float(n_people) * (PERSON_W[0] if hour >= 23 or hour < 7 else PERSON_W[1]) + (20.0 if n_people else 0.0)


def data_quality(sources, p=None, mc=None, rooms=None):
    """sensor.hf_data_quality: worst tier, sources per room and the extra error (W) it brings."""
    worst = "ok"
    tiers = {s for s, _e in (sources or {}).values()}
    if "geen" in tiers:
        worst = "geen"
    elif "wall model" in tiers:
        worst = "wall model"
    elif "fallback" in tiers:
        worst = "fallback"
    hz = {}
    if p is not None and mc is not None and rooms:
        ids = [r["id"] for r in rooms]
        for a, _b, G, kind in mc.network_edges(p):
            if kind == "gevel/ramen" and a < len(ids):
                hz[ids[a]] = float(G)
    err_w = {z: round(e * hz.get(z, 0.0), 1) for z, (_s, e) in (sources or {}).items()}
    return worst, {"zone_sources": {z: s for z, (s, _e) in (sources or {}).items()},
                   "degraded_zones": [z for z, (s, _e) in (sources or {}).items() if s != "primary"],
                   "estimated_error_k": {z: round(e, 2) for z, (_s, e) in (sources or {}).items()},
                   "estimated_error_w_per_zone": err_w,
                   "estimated_error_w": round(sum(err_w.values()), 1)}
