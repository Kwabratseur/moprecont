"""RC-network payload for the dashboard (port of AppDaemon MPCEngine.network_json / performance /
param_summary / flow_history).

Built once per cycle from the model state: node temperatures from the Kalman estimator (rooms and
mass layers), capacities and time constants, the heat inputs per room (radiator, sun, internal,
ventilation, constant, Kalman disturbance), every conductance with the heat flowing through it
now, 24 h of edge flows from the past ring, model key figures and the fit history.

Pure python + numpy; ``mc`` is the configured core module (its globals NZ/NC/NX/FLOOR/... describe
the current house).
"""
import numpy as np

from . import heating_water as cv_mod

DT = 900


def edge_flows(mc, p, T, T_o, T_att):
    """Heat flow (W) through every network edge now, from the estimated temperatures."""
    temp = lambda n: T_o if n == "out" else T_att if n == "attic" else float(T[n])
    return [int(round(G * (temp(a) - temp(b)))) for a, b, G, _ in mc.network_edges(p)]


def param_summary(mc, p, plant, sc, t):
    """Compact summary of a fitted model for the parameter history (network view sparklines)."""
    r = lambda v, n=1: round(float(v), n)
    at = lambda key, i, scale=1.0: r(p[key][i] / scale) if len(p[key]) > i else None
    sc = sc or {}
    return {"t": int(t), "H_tr": r(mc.model_h(p)), "k_env": r(p["k_env"][0], 3), "H_floor": r(p["H_floor"][0]),
            "Hc": r(p["Hc"][0]), "H_slab": r(p["H_slab"][0]), "Hm0": at("Hm", 0), "Hm1": at("Hm", 1),
            "K0": at("K", 0), "K1": at("K", 1), "Cz": r(np.mean(p["Cz"]) / 1e6, 2),
            "Cm0": at("Cm", 0, 1e6), "Cm1": at("Cm", 1, 1e6), "g": r(np.sum(p["g"]), 2),
            "kI": r(p["kI"][0], 2), "eta": r((plant or {}).get("eta", 0), 3),
            "val": r(sc.get("rmse_all", float("nan")), 3),
            "C": [round(float(c) / 1e6, 2) for c in np.concatenate([p["Cz"], p["Cm"]])],
            "G": [round(G, 1) for _, _, G, _ in mc.network_edges(p)]}


def performance(mc, p, plant, cfg, week=None, val=None):
    """Key figures of the fitted model, to compare with reference bands on the dashboard."""
    cfg = cfg or {}
    qv = 60.0
    if week and week.get("Qv") is not None and np.isfinite(week["Qv"]).any():
        qv = float(np.nanmean(week["Qv"]))
    h_tr = mc.model_h(p)
    h_v = mc.RHO_C * qv
    C = float(np.sum(p["Cz"]) + np.sum(p["Cm"]))
    house = cfg.get("house") or {}
    calib = float(house.get("calibration") or cfg.get("calibration") or 1.0)
    out = {"H_tr": round(h_tr, 1), "H_vent": round(h_v, 1), "H_tot": round(h_tr + h_v, 1),
           "C_MJ": round(C / 1e6, 1), "tau_h": round(C / (h_tr + h_v) / 3600, 1),
           "eta": round(float((plant or {}).get("eta", 0)), 3), "area": cfg.get("floor_area"),
           "h_reference": cfg.get("h_reference"), "k_env": round(float(p["k_env"][0]), 3), "val": val}
    el = cfg.get("elements") or {}
    eff = {}
    k = float(p["k_env"][0]) / calib
    if el.get("wall_rc"):
        eff["wall_rc"] = round(max(0.0, 1 / (k / (el["wall_rc"] + 0.17)) - 0.17), 2)
    if el.get("window_u"):
        eff["window_u"] = round(el["window_u"] * k, 2)
    if el.get("floor_rc"):
        kf = float(p["H_floor"][0]) / (mc.H_FLOOR_PRIOR * calib)
        eff["floor_rc"] = round(max(0.0, 1 / (kf / (el["floor_rc"] + 0.17)) - 0.17), 2)
    out["elements"] = el
    out["effective"] = eff
    return out


def build_network(mc, p, plant, est, inp0, rooms, Q0=None, measured=None, cfg=None, week=None,
                  history=None, flow_hist=None, val=None, water=0.0):
    """The mpc.json 'network' block (AppDaemon network_json shape).

    Args:
        mc: configured core module.
        p, plant: fitted model and plant parameters.
        est: Kalman estimator (est.T = all node temperatures, est.d = disturbance per room).
        inp0: inputs now: {"T_o", "T_att", "S", "I", "Qv"} (floats), and where known Iz (W per room from linked
            appliances), Sh (hot water drawn, W) and Tp (excess temperature of the tank, K).
        rooms: house rooms in model order (controlled first): {"id", "name"}.
        Q0: emitter heat per room now (W) as the filter was told it, else the plan's first step (controlled rooms).
        measured: room name -> measured temperature (uncontrolled rooms show it next to the model).
        week: the 8-day dataset (mean ventilation for the key figures).
        history: parameter history (param_summary per fit).
        flow_hist: per edge the flows of the last 24 h (lists), or None.
        water: heat from the heating water (W) that the filter was not told about; it is part of what
            the filter finds as "storing (Kalman)", and is listed as "verwarmingswater" instead (the sum stays).
    """
    if est is None or getattr(est, "x", None) is None:
        return None
    T = np.asarray(est.T, float)
    T_o, T_att = float(inp0.get("T_o", 10.0)), float(inp0.get("T_att", inp0.get("T_o", 10.0)))
    S, I, Qv = float(inp0.get("S", 0.0)), float(inp0.get("I", 0.0)), float(inp0.get("Qv", 0.0))
    edges_raw = mc.network_edges(p)
    flows = edge_flows(mc, p, T, T_o, T_att)
    edges = [{"a": a, "b": b, "G": round(G, 1), "kind": kind, "flow": f}
             for (a, b, G, kind), f in zip(edges_raw, flows)]
    known, hv = mc.zone_heat_inputs(p, S, I, Qv, T[:mc.NZ], Iz=inp0.get("Iz"), Sh=inp0.get("Sh"), Tp=inp0.get("Tp"))
    inside = np.asarray(known, float) - np.asarray(p["g"], float) * S - np.asarray(p["b"], float)
    Cs = np.concatenate([p["Cz"], p["Cm"]])
    gsum = np.zeros(mc.NX)
    for a, b, G, _ in edges_raw:
        for n in (a, b):
            if isinstance(n, int):
                gsum[n] += G
    rad = np.zeros(mc.NZ)
    if Q0 is not None:
        q = np.asarray(Q0, float).ravel()
        rad[:min(len(q), mc.NZ)] = q[:mc.NZ]
    d = np.asarray(getattr(est, "d", np.zeros(mc.NZ)), float)
    from_water = cv_mod.per_room(d[:mc.NZ], water)
    lvl = mc.FLOOR_LEVELS
    measured = measured or {}
    nodes = []
    for i in range(mc.NX):
        room = i < mc.NZ
        f = int(mc.FLOOR[i]) if room else i - mc.NZ
        r = rooms[i] if room and i < len(rooms) else {}
        nd = {"id": i, "T": round(float(T[i]), 2), "C": round(float(Cs[i]) / 1e6, 2),
              "zid": r.get("id", f"z{i}") if room else f"mass{f}",
              "floor": f, "level": int(lvl[f]), "controlled": bool(room and i < mc.NC),
              "tau_h": round(float(Cs[i] / gsum[i] / 3600), 1) if gsum[i] > 0 else None,
              "name": r.get("name", f"zone {i}") if room else (
                  "Massa begane grond" if lvl[f] == 0 else f"Massa verdieping {lvl[f]}" if mc.NF > 2 else "Massa verdieping")}
        if room:
            nd["inputs"] = {"radiator": round(float(rad[i])),
                            "zon": round(float(p["g"][i] * S)),
                            "intern": round(float(inside[i])),
                            "ventilatie": round(float(hv * (T_o - T[i]))),
                            "constant (b)": round(float(p["b"][i])),
                            "storing (Kalman)": round(float(d[i]) - from_water[i]) if i < len(d) else 0}
            if i < len(from_water) and from_water[i] >= 0.5:
                nd["inputs"]["verwarmingswater"] = round(from_water[i])
            if i >= mc.NC:
                if not nd["inputs"]["radiator"]:
                    nd["inputs"].pop("radiator")
                m = measured.get(r.get("name"))
                nd["measured"] = None if m is None else round(float(m), 2)
        nodes.append(nd)
    sc_val = val
    hist = list(history or [])
    if not hist:
        hist = [param_summary(mc, p, plant, {"rmse_all": sc_val if sc_val is not None else float("nan")}, 0)]
    return {"nodes": nodes, "edges": edges, "T_out": round(T_o, 1), "T_attic": round(T_att, 1),
            "attic": bool(getattr(mc, "ATTIC", False)), "uncontrolled": mc.NZ - mc.NC,
            "layout": "auto", "floors": mc.NF,
            "H_tr": round(mc.model_h(p), 1), "h_ref": (cfg or {}).get("h_reference"),
            "flow_hist": flow_hist if flow_hist is not None else [[] for _ in edges],
            "perf": performance(mc, p, plant, cfg, week, val=sc_val),
            "history": hist}
