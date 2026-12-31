"""One engine cycle as mpc.json and live.json, the data the HeatMind pages read.

The control page and Diorama (heatmind-dashboard) draw from two files: ``mpc.json``, new with every
plan, and ``live.json``, the readings in between. This module turns the output of
``moprecont.engine.EngineCore`` into them. It only maps: no Home Assistant, no files. HeatMind uses
the same mapping, so a simulated house (``bench/local_house.py``) shows what a real one would.
"""
import time

from . import sources as src_mod
from .const import API_VERSION

SOURCE = "mpc_heating (HACS)"      # who fed the page; the simulator passes its own name

STEP_S = 900  # 15-min grid, same as the AppDaemon app


def _arr(v, n):
    """Array of length n: interpolate first->last when two values are given, else repeat/null-fill."""
    if n <= 0:
        return []
    if isinstance(v, (list, tuple)):
        if len(v) == n:
            return list(v)
        if len(v) == 1:
            return [v[0]] * n
        # linear interpolation between first and last
        a, b = v[0], v[-1]
        if a is None and b is None:
            return [None] * n
        return [None if (a is None or b is None) else round(a + (b - a) * i / max(n - 1, 1), 3)
                for i in range(n)]
    return [v] * n


def _at(lst, i):
    return lst[i] if isinstance(lst, (list, tuple)) and 0 <= i < len(lst) else None


def _last(lst):
    for v in reversed(lst or []):
        if v is not None:
            return v
    return None


def _nulls(n):
    return [None] * n


RING_MAX_AGE_S = 1800

SCHED_HIST_MAX = 3          # 1.41.3: the last N battery schedules, for the dashboard slot overlay


def battery_sched_hist(act, bat, now=None):
    """Keep the last ``SCHED_HIST_MAX`` battery schedules in ``act`` and attach them to the battery
    block as ``sched_hist``: the dashboard draws them as slot blocks over each other on the 24 h
    power axis (current plan + previous ones at lower opacity)."""
    sch = (bat.get("cmd") or {}).get("schedule") if isinstance(bat, dict) else None
    if not (sch and sch.get("t")):
        return bat
    import time as _time
    hist = act.setdefault("bat_sched_hist", [])
    hist.append({"t0": int(now if now is not None else _time.time()), "t": sch.get("t") or [],
                 "dt": sch.get("dt") or [], "p": sch.get("p") or [], "soc": sch.get("soc") or [],
                 "floor": sch.get("floor") or [], "grid": sch.get("grid") or []})
    del hist[:-SCHED_HIST_MAX]
    bat["sched_hist"] = list(hist)
    return bat


def _system(cfg, fuel_price):
    """sources.system, with what a kWh of gas or heat costs now (a heat source on electricity pays the power price)."""
    out = src_mod.system(cfg)
    if out["heat"]["carrier"] != "electricity" and fuel_price:
        out["heat"]["price_kwh"] = fuel_price[0]
    return out


def mpc_json_payload(data, cfg, marker_on, now=None, params=None, track=None, ring=None, events=None, source=SOURCE):
    """Coordinator ``data`` -> mpc.json-shaped dict (the AppDaemon dashboard contract).

    Args:
        data: coordinator.data ({plan, live, zones, sensors, wrote, layout, ...}).
        cfg: effective config dict.
        marker_on: switch.mpc_heating_active state.
        now: epoch seconds (injectable for tests).
        params: fitted model params (engine._p); when given, the network tab gets real
            conductances/flows via mc.network_edges.
        track: engine trust/learn track (probes, rmse) for the learning block.
        ring: engine 48 h past ring ({key: [[t, v], ...]}); when present, the 'past' arrays and
            the per-zone T/sp history get the real 15-min history (n_past = 192) instead of a
            single sample.

    Returns:
        dict with the mpc.json keys (zones, past, future, goals, outlook, trust, kpi, model,
        level, health, report, now_values, overrides, events, toggle, ...).
    """
    now = time.time() if now is None else float(now)
    plan = data.get("plan") or {}
    live = data.get("live") or {}
    health = plan.get("health") or {}
    outlook = plan.get("outlook") or {}
    trust = plan.get("trust") or {}
    zones_plan = plan.get("zones") or {}
    measured = plan.get("measured") or {}
    setpoints = plan.get("setpoints") or {}
    layout = data.get("layout") or []
    n_future = int(plan.get("steps") or 96)
    ring = ring or {}
    n_past = 192 if any(ring.get(k) for k in ring) else 1
    t_now = int(now)
    t_past0 = t_now - (n_past - 1) * STEP_S

    def ring_series(key, max_age=RING_MAX_AGE_S):
        """Ring samples mapped onto the 15-min grid [t_past0 .. t_now] (last value <= t wins,
        at most ``max_age`` old, so a gap in the log stays a gap instead of a flat line)."""
        pts = ring.get(key) or []
        if not pts:
            return None
        out, j, v, tv = [], 0, None, None
        for i in range(n_past):
            t = t_past0 + i * STEP_S
            while j < len(pts) and pts[j][0] <= t:
                v, tv = pts[j][1], pts[j][0]
                j += 1
            out.append(v if tv is not None and t - tv <= max_age else None)
        return out

    def past1(key, cur):
        """Full-length past array from the ring, falling back to a single current sample."""
        s = ring_series(key)
        if s is not None:
            return s
        a = _nulls(n_past)
        a[-1] = cur
        return a

    series = plan.get("series") or {}
    inp_series = plan.get("inp_series") or {}
    track_all = track or {}
    zones = []
    for zi, r in enumerate([r for r in layout if r.get("controlled")]):
        nm = r["name"]
        zp = zones_plan.get(nm) or {}
        sp_plan = series.get("sp")[zi] if series.get("sp") and zi < len(series["sp"]) else \
            _arr([zp.get("sp_now"), zp.get("sp_end")], n_future)
        t_plan = series.get("T")[zi] if series.get("T") and zi < len(series["T"]) else _nulls(n_future)
        t_base = series.get("T_base")[zi] if series.get("T_base") and zi < len(series["T_base"]) else _nulls(n_future)
        lower = series.get("lower")[zi] if series.get("lower") and zi < len(series["lower"]) else None
        upper = series.get("upper")[zi] if series.get("upper") and zi < len(series["upper"]) else None
        zones.append({
            "id": r.get("id") or nm, "name": nm,
            "T": past1(f"{nm}|T", measured.get(nm)),
            "pred6": past1(f"{nm}|pred6", None), "pred1": past1(f"{nm}|pred1", None),
            "sp": past1(f"{nm}|sp", setpoints.get(nm)),
            "sp_plan_past": ring_series(f"{nm}|sp_plan") or _nulls(n_past),
            "sp_base_past": ring_series(f"{nm}|sp_base") or _nulls(n_past),
            "T_plan": t_plan, "T_base": t_base,
            "sp_plan": sp_plan,
            "sp_base": _arr([setpoints.get(nm)], n_future),
            "lower": lower or _arr([None if setpoints.get(nm) is None else setpoints[nm] - 1.0], n_future),
            "upper": upper or _arr([None if setpoints.get(nm) is None else setpoints[nm] + 1.0], n_future),
            "rmse_1h": _at(track_all.get("rmse_1h_all"), zi), "rmse_6h": _at(track_all.get("rmse_6h_all"), zi),
            "d": _last(ring_series(f"{nm}|d")) or 0.0, "d_hist": ring_series(f"{nm}|d") or _nulls(n_past),
        })
    NC = len(zones)
    sT = series.get("T") or []
    sTb = series.get("T_base") or []
    uncontrolled = [{"id": r.get("id") or r["name"], "name": r["name"], "sensor": r.get("entity"), "level": r.get("floor"),
                     "T": past1(f"{r['name']}|T", r.get("temp")),
                     "pred6": past1(f"{r['name']}|pred6", None), "pred1": past1(f"{r['name']}|pred1", None),
                     "T_plan": (sT[NC + j] if NC + j < len(sT) else _nulls(n_future)),
                     "T_base": (sTb[NC + j] if NC + j < len(sTb) else _nulls(n_future)),
                     "rmse_1h": _at(track_all.get("rmse_1h_all"), NC + j),
                     "rmse_6h": _at(track_all.get("rmse_6h_all"), NC + j),
                     "neighbours": list(r.get("neighbours") or []),
                     "d": _last(ring_series(f"{r['name']}|d")) or 0.0,
                     "d_hist": ring_series(f"{r['name']}|d") or _nulls(n_past)}
                    for j, r in enumerate(rr for rr in layout if not rr.get("controlled"))]

    extras = plan.get("extras") or {}
    past_keys = ("sup", "sup_plan", "sup_base", "P", "P_plan", "price", "To", "applied", "mode", "pv",
                 "master", "master_plan", "Qv", "cop", "cop_pred", "fan", "fan_plan", "blind", "tank",
                 "tank_sp", "dhw", "blind_plan", "co2", "co2_pred1", "fan_mpc", "blind_mpc", "ev",
                 "ev_soc", "bat_soc", "F", "F_plan", "Qh")
    past = {k: (ring_series(k) or _nulls(n_past)) for k in past_keys}
    past["price"] = past1("price", live.get("price"))
    past["To"] = past1("To", live.get("t_out"))
    past["P"] = past1("P", live.get("hp_power_w"))
    now_src = live.get("source") or {}
    past["F"] = past1("F", now_src.get("in_w") if src_mod.burns(cfg) else None)
    past["Qh"] = past1("Qh", now_src.get("heat_w"))
    past["fan"] = past1("fan", (extras.get("fan") or {}).get("level"))
    past["blind"] = past1("blind", (extras.get("blinds") or {}).get("position"))
    past["tank"] = past1("tank", (extras.get("boiler") or {}).get("tank"))
    past["bat_soc"] = past1("bat_soc", live.get("battery_soc"))
    past["master"] = past1("master", None)
    past["master_plan"] = ring_series("master_plan") or _nulls(n_past)
    past["co2"] = past1("co2", None)
    past["applied"] = [bool(v) if v is not None else None for v in past["applied"]]

    future_keys = ("master_plan", "dhw_sp", "Qv", "ev_plan", "sup", "sup_base", "Tw", "P", "cop",
                   "heating", "P_base", "price", "To", "pv", "fan", "fan_base", "blind", "blind_base",
                   "co2", "co2_base", "night", "price_eff", "F", "Qh", "F_base", "Qh_base")
    future = {k: _nulls(n_future) for k in future_keys}
    future["sup"] = series.get("sup") or _arr([plan.get("sup_now")], n_future)
    future["P"] = series.get("P") or _nulls(n_future)
    for key in ("P_base", "Tw", "cop", "heating", "price_eff", "sup_base", "Qv", "ev_plan", "night", "F", "Qh", "F_base", "Qh_base"):
        if series.get(key) is not None:
            future[key] = series[key]
    future["price"] = inp_series.get("price") or _arr([live.get("price")], n_future)
    future["To"] = inp_series.get("T_o") or _arr([live.get("t_out")], n_future)
    future["pv"] = inp_series.get("pv") or _nulls(n_future)   # W, uit het Solcast forecast-attribuut
    m = ring_series("master")
    future["master_plan"] = _arr([m[-1] if m else None], n_future)
    if extras.get("ev") and series.get("ev_plan") is None:
        future["ev_plan"] = _arr([extras["ev"].get("now_w")], n_future)
    if extras.get("fan"):
        fp = extras["fan"].get("plan")
        future["fan"] = (list(fp) + [None] * n_future)[:n_future] if fp else _arr([extras["fan"].get("level")], n_future)
        future["fan_plan"] = future["fan"]
        future["co2"] = _arr([ring.get("co2", [[None, None]])[-1][1]], n_future) if ring.get("co2") else _nulls(n_future)
    if extras.get("blinds"):
        bp = extras["blinds"].get("plan")
        future["blind"] = (list(bp) + [None] * n_future)[:n_future] if bp else _arr([extras["blinds"].get("position") if extras["blinds"].get("position") is not None else extras["blinds"].get("current")], n_future)
    if extras.get("boiler"):
        b = extras["boiler"]
        if b.get("sp_series"):
            future["dhw_sp"] = (list(b["sp_series"]) + [b["sp_series"][-1]] * n_future)[:n_future]
        else:
            future["dhw_sp"] = _arr([b.get("sp")], n_future)
        if b.get("tank_pred"):
            future["tank"] = (list(b["tank_pred"]) + [None] * n_future)[:n_future]

    overrides = [{"zone": k, "value": v.get("value"), "until": int(v.get("until") or 0)}
                 for k, v in (plan.get("overrides") or {}).items()]
    fit = plan.get("fit") or {}
    return {
        "api": API_VERSION,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now)),
        "mode": "active" if marker_on else "shadow",
        "reason": plan.get("fallback"),
        "snap": outlook.get("cold_snap"),
        "outlook_events": {k: outlook.get(k) for k in ("cold_snap", "heatwave", "price_stress", "mild") if outlook.get(k)},
        "step_s": STEP_S, "t_past0": t_past0, "t_now": t_now,
        "n_past": n_past, "n_future": n_future,
        "zones": zones, "uncontrolled": uncontrolled,
        "house": {"file": "config-entry", "rooms": len(layout),
                  "controlled": len(zones), "attic": bool((cfg.get("house") or {}).get("attic")),
                  "notes": []},
        "past": past, "future": future,
        "goals": (data.get("plan") or {}).get("goals") or {},
        "battery": (data.get("plan") or {}).get("battery"),
        "energy": (data.get("plan") or {}).get("energy"),
        "house_load": (data.get("plan") or {}).get("house_load"),
        "export_cap": {k: v for k, v in ((data.get("plan") or {}).get("export_cap") or {}).items() if k != "cmd"} or None,
        "battery_rails": {k: (data.get("wrote") or {}).get(k) for k in
                          ("battery", "battery_follow", "battery_dwell", "battery_disabled", "battery_resent",
                            "shed", "shed_restored")},
        "outlook": outlook,
        "pareto": outlook.get("pareto"),
        "learning": plan.get("learning") or learning_payload(track),
        "water": extras.get("water"),
        "split": extras.get("split"),
        "sources": plan.get("sources"),
        # what stands in the house (sources.system): every page draws its devices from this
        "system": _system(cfg, inp_series.get("price_gas")),
        "trust": {"alpha": trust.get("alpha"), "g": trust.get("g"), "rmse_1h_mean": trust.get("rmse_1h_mean"),
                  "quality": trust.get("quality"), "held": trust.get("held")},
        "cycles": data.get("cycles"),
        "kpi": _kpi_block(plan, outlook, track_all),
        "model": plan.get("model") or {"fit_time": fit.get("time"), "reason": fit.get("reason"),
                  "plant_info": None, "last_attempt": {},
                  "val_rmse_6h": ((trust or {}).get("fit_val") or {}).get("rmse_6h"),
                  "train_rmse_6h": None, "mismatch": 0,
                  "refits": (trust or {}).get("refits") or [], "plant": (params or {}).get("plant") or {}},
        "network": plan.get("network") or network_payload(layout, measured, params, live=live, ring_series=ring_series),
        "level": {"level": health.get("level"), "caps": health.get("caps"),
                  "next": health.get("next") or [],
                  "level_text": health.get("level_text") or {}, "level_gains": health.get("level_gains") or {}},
        "health": health.get("checks") or [],
        "report": health,
        "autonomy": outlook.get("autonomy") if isinstance(outlook.get("autonomy"), dict) else None,
        "battery_kwh": cfg.get("battery_capacity_kwh") or 0,
        "has_master": bool(cfg.get("master")),
        "now_values": live_now_values(live),
        "overrides": overrides,
        "events": [{"t": e.get("t"), "text": e.get("text")} for e in (events or [])][-12:],
        # lowest supply and felt comfort (moprecont 1.9)
        "supply": plan.get("supply"),
        "comfort_cost": plan.get("comfort_cost"),
        "savings": plan.get("savings"),
        "usual": plan.get("usual"),              # days heated as without the optimiser (moprecont 1.38)
        "felt": plan.get("felt"),
        # EV smart charging (moprecont 1.8): status, the reason now and the plan per quarter
        "ev_charge": _ev_charge_block(plan),
        # incident timeline (moprecont 1.7): open ones first, then the last 30, newest first
        "incidents": {"open": [{k: i.get(k) for k in ("id", "kind", "start", "end", "cause", "v")}
                               for i in ((plan.get("incidents") or {}).get("open") or [])],
                      "recent": [{k: i.get(k) for k in ("id", "kind", "start", "end", "cause", "v")}
                                 for i in ((plan.get("incidents") or {}).get("recent") or [])]},
        "toggle": "switch.mpc_heating_active",
        "hacs_marker": {"entity": "switch.mpc_heating_active", "active": bool(marker_on)},
        "presence": plan.get("presence"),
        "source": source,
    }


def _ev_charge_block(plan):
    ev = ((plan or {}).get("extras") or {}).get("ev") or {}
    if not ev.get("charge"):
        return None
    out = {k: ev.get(k) for k in ("soc", "connected", "control", "mode", "target_pct", "car_target_pct",
                                  "amps_set", "power_w")}
    out.update(ev["charge"])
    out["steps"] = [{"t": s["t"], "a": s["a"], "why": s.get("why")} for s in ev.get("steps") or []]
    out["entities"] = {"control": "switch.mpc_heating_ev_control", "mode": "select.mpc_heating_ev_mode",
                       "target": "number.mpc_heating_ev_target", "min": "number.mpc_heating_ev_min",
                       "opp": "number.mpc_heating_ev_opportunistic", "opp_price": "number.mpc_heating_ev_cheap_price",
                       "ready": "time.mpc_heating_ev_ready",
                       "days": [f"switch.mpc_heating_ev_day_{d}" for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")]}
    return out


def _kpi_block(plan, outlook, track):
    """KPI-chips bovenaan: plan vs de basissimulatie van de optimiser (plan_summary 'kpi'),
    voorspelfouten uit de tracking over de 48 u-ring."""
    k = dict((plan or {}).get("kpi") or {})
    if k.get("cost_base") is None:          # oude plannen: 'normaal' uit de pareto-basisrij
        prows = ((outlook or {}).get("pareto") or {}).get("rows") or []
        brow = next((r for r in prows if r.get("profile") == "Balans"), None) or {}
        k.setdefault("cost_base", brow.get("energie"))
        k.setdefault("kwh_base", brow.get("kwh"))
    k.setdefault("cost_plan", (plan or {}).get("cost"))
    k.setdefault("kwh_plan", (plan or {}).get("kwh"))
    track = track or {}
    k["rmse_1h"] = track.get("rmse_1h_mean")
    k["rmse_6h"] = track.get("rmse_6h_mean")
    for key in ("starts_plan_day", "starts_base_day", "under_kh_plan", "under_kh_base", "terminal"):
        k.setdefault(key, None)
    return k


def live_now_values(live):
    """mpc.json's now_values block from the live snapshot.

    Carries the AppDaemon now_values keys the dashboard tiles read (T/sp lists in zone order,
    sup, P, Qv, master, ev, ev_soc, fan, tank, tank_sp, bat_soc, hp_outlet, hp_power, price_live)
    next to the original HACS keys (t_out, hp_power_w, fan_pct, tank_c, ...).
    """
    zones = list((live.get("zones") or {}).values())
    sup = live.get("sup_sp") if live.get("sup_sp") is not None else live.get("outlet")
    nv = {"t_out": live.get("t_out"), "price": live.get("price"), "hp_power_w": live.get("hp_power_w"),
          "fan_pct": live.get("fan_pct"), "blinds_pos": live.get("blinds_pos"), "tank_c": live.get("tank_c"),
          "battery_soc": live.get("battery_soc"),
          # AppDaemon shape
          "T": [z.get("t") for z in zones], "sp": [z.get("sp") for z in zones],
          "sup": sup, "hp_outlet": live.get("outlet"), "P": live.get("hp_power_w"),
          "hp_power": live.get("hp_power_w"), "price_live": live.get("price"), "Qv": live.get("Qv"),
          "master": live.get("master_sp"), "ev": live.get("ev_w"), "ev_soc": live.get("ev_soc"),
          "fan": live.get("fan_pct"), "tank": live.get("tank_c"), "tank_sp": live.get("tank_sp"),
          "bat_soc": live.get("battery_soc"), "cop": live.get("cop"),
          # the heat source now: what goes in (W of electricity, gas or heat), the heat it gives, how that is known
          "source": live.get("source")}
    # per-zone entries (HACS shape) under their own key, plus flat only where no flat key exists
    # (a room called "master" or "sup" must not replace nv.master / nv.sup)
    nv["zones"] = {zid: {"t": z.get("t"), "sp": z.get("sp")} for zid, z in (live.get("zones") or {}).items()}
    for zid, z in nv["zones"].items():
        nv.setdefault(zid, z)
    return nv


def live_json_payload(data, marker_on, now=None, source=SOURCE):
    """live.json-shaped dict: the near-realtime snapshot + cycle countdown."""
    now = time.time() if now is None else float(now)
    live = data.get("live") or {}
    return {"t": int(now), "mode": "active" if marker_on else "shadow",
            "source": source,
            "cycle": {"next_in_s": live.get("next_cycle_in_s")},
            "now_values": live_now_values(live),
            "energy": live.get("energy")}


def network_payload(layout, measured, params=None, live=None, ring_series=None):
    """Network-tab payload: nodes = rooms with measured temperature; edges = neighbour pairs.

    With fitted ``params`` the conductances come from the model (mc.network_edges); live heat
    flows (W) come from live.hf.flows (compute_hf), history per edge from the past-ring.
    """
    nodes = [{"id": r["name"], "name": r["name"], "T": measured.get(r["name"]) if r.get("controlled")
              else r.get("temp"), "controlled": bool(r.get("controlled")), "floor": r.get("floor")}
             for r in layout]
    flows = ((live or {}).get("hf") or {}).get("flows") or {}
    if params is not None and params.get("g") is not None:
        # learned per-room solar gains: g[i] = share of the global solar input (basis = solcast PV,
        # global factor = plant sol_ratio); config-flow "solar" share is only the prior.
        g = list(params["g"])
        zi = 0
        for node in nodes:
            if node["controlled"] and zi < len(g):
                node["solar_share_learned"] = round(float(g[zi]), 4)
                zi += 1
    edges = []
    seen = set()
    for r in layout:
        for n in (r.get("neighbours") or []):
            key = tuple(sorted([r["name"], str(n)]))
            if key in seen:
                continue
            seen.add(key)
            edges.append({"a": r["name"], "b": str(n), "G": None, "kind": "neighbour", "flow": None})
    if params is not None:
        try:
            from .core import mpc_core as mc
            fitted = []
            for a, b, G, kind in mc.network_edges(params):
                na = params["rooms"][a]["name"] if isinstance(a, int) and a < len(params.get("rooms", [])) else a
                nb = params["rooms"][b]["name"] if isinstance(b, int) and b < len(params.get("rooms", [])) else b
                fitted.append({"a": na, "b": nb, "G": round(float(G), 1), "kind": kind, "flow": None})
            edges = fitted
        except Exception:
            pass
    # live warmtestroom per edge (uit compute_hf; sleutels zijn gesorteerde naam-paren)
    def ekey(a, b):
        na = nodes[a]["id"] if isinstance(a, int) and a < len(nodes) else a
        nb = nodes[b]["id"] if isinstance(b, int) and b < len(nodes) else b
        pair = sorted([str(na), str(nb)])
        return f"{pair[0]}>{pair[1]}"
    for e in edges:
        k = ekey(e["a"], e["b"])
        e["flow"] = flows.get(k)
    out = {"nodes": nodes, "edges": edges,
           "T_out": (live or {}).get("t_out"), "T_attic": None, "attic": False,
           "H_tr": None, "h_ref": None}
    if ring_series is not None:
        out["flow_hist"] = [ring_series(f"hf|{ekey(e['a'], e['b'])}") or [] for e in edges]
    return out


def learning_payload(track):
    """Learning-tab payload from the engine's trust/learn track (probes, rmse)."""
    track = track or {}
    probes = track.get("probes") or {}
    return {"active": False, "until": None, "days": None, "cost_eur": None, "kwh": None,
            "steps": None, "scaled": None, "dropped": None, "info": {}, "history": [],
            "auto": {"active": False, "today_kwh": None, "today_eur": None, "steps": None},
            "last_command": None, "learn_hist": list(track.get("learn_hist") or [])[-60:],
            "master_gate": track.get("master_gate"), "fan_fit": track.get("fan_fit"),
            "probes": [{"zone": k, "delta_k": v.get("delta_k")} for k, v in probes.items()],
            "rmse_1h_mean": track.get("rmse_1h_mean"), "rmse_1h_n": track.get("rmse_1h_n")}


MODEL_SCHEMA = 1


def _plain(value):
    """numpy to plain numbers, NaN and infinity to None: what JSON can hold."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return round(value, 6) if value == value and abs(value) != float("inf") else None
    return value if value is None or isinstance(value, (bool, int, str)) else str(value)


def model_json_payload(eng, now=None):
    """The complete learned model of an engine and the state it is in -> model.json, or None before the first plan.

    ``mpc.json`` shows the model rounded and in part. A program that continues this house in a simulation (HeatMind
    Lab) needs all of it: every fitted parameter, the temperature of the floors and walls that nobody measures,
    what stands in the house, how HeatMind is set, and which sensors hold the history. Nothing in here can be
    used to change the house."""
    from . import __version__
    from .fitpipe import plant_to_json
    from .plan import mc
    est, cfg = eng._est, eng.cfg or {}
    if eng._p is None or est is None or getattr(est, "x", None) is None:
        return None
    now = time.time() if now is None else float(now)
    house = cfg.get("house") or {}
    battery = eng._battery_settings(cfg) or {}
    car = (cfg.get("extras") or {}).get("ev") or {}
    controls = {}
    for state in _own_controls(eng):
        controls[state.entity_id] = state.state
    entities = {key: list(source) for key, source in eng._ring_sources().items() if source[0]}
    for key in ("grid_power", "grid_export", "pv_actual", "battery_actual"):
        for i, entity in enumerate(v for v in _as_list(cfg.get(key)) if v):
            entities[f"{key}{i or ''}"] = [entity, None]
    return _plain({
        "schema": MODEL_SCHEMA, "version": __version__, "t": int(now),
        "rooms": [{"id": r["id"], "name": r["name"], "floor": r["floor"], "controlled": r["controlled"],
                   "measured": r["controlled"] or r.get("measured", True) is not False, "neighbours": r.get("neighbours") or [],
                   "area": r.get("oppervlak_m2"), "emitter_types": r.get("emitter_types"), "shower": bool(r.get("shower")),
                   "envelope": float(eng._p["k_env"][0]) * float(mc.H_AIR_PRIOR[i])}
                  for i, r in enumerate(eng.house["rooms"])],
        "floors": list(mc.FLOOR_LEVELS),
        "params": mc.params_to_json(eng._p), "plant": plant_to_json(eng._plant),
        "building": {"attic": bool(mc.ATTIC), "sun_to_mass": mc.SUN_TO_MASS, "year": house.get("construction_year"),
                     "typology": house.get("typology")},
        "state": {"T": est.T[:mc.NZ], "mass": est.T[mc.NZ:], "d": est.d},
        "fit": {k: (eng.last_fit or {}).get(k) for k in ("time", "epoch", "reason")},
        # what the model was fitted on: without such a sensor that heat is part of the constant gain of a room
        "inputs": {"internal": bool(cfg.get("internal_gains")), "sun": bool(cfg.get("solcast_now") or cfg.get("solcast_days")),
                   "sun_measured": bool(cfg.get("solar_gain")), "ventilation": bool(cfg.get("ventilation"))},
        "equipment": {"battery_kwh": battery.get("cap"), "battery_charge_w": battery.get("max_c"), "battery_discharge_w": battery.get("max_d"),
                      "battery_eta": battery.get("eta"), "car_kwh": car.get("capacity_kwh"), "car_phases": car.get("phases"),
                      "car_max_a": car.get("max_a"), "fuse_a": cfg.get("main_fuse_a"), "phases": cfg.get("main_phases")},
        "controls": controls, "entities": entities})


def _as_list(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _own_controls(eng):
    """The states of the settings HeatMind made itself (profile, battery mode, night times)."""
    states = eng._states if eng._states is not None else eng._live_states()
    if states is None:
        return []
    return [s for kind in ("select", "number", "switch", "time") for s in states.async_all(kind)
            if s.entity_id.split(".", 1)[1].startswith("mpc_heating_") and s.state not in ("unknown", "unavailable")]
