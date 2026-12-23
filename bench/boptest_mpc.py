"""The controller side of the BOPTEST benchmark: one identification and one MPC loop for every case.

The loop uses the same building blocks as HeatMind in a real house, so that the gate measures what a
user gets: the grey-box fit, the Kalman estimator on 15-minute measurements, ``optimise`` and the
master-thermostat gate (``control.gate_decision``). A test case only differs in its house description
and in which overwrites it offers (bench/boptest_env.py); nothing here is tuned per case.
"""
import time

import numpy as np

import moprecont.core.mpc_core as mc
from moprecont import control, fitpipe

DT, DAY = 900.0, 86400.0
# sun through the glass: effective glass (area x transmittance) per m2 of floor. A usual figure for a
# house whose windows are not described; the fit scales it per room (parameter g).
GLASS_PER_FLOOR = 0.09
MPC_WEIGHTS = {"w_track": 0.0, "w_move": 0.01, "w_cycle": 0.0}
# heat loss before anything is measured: W/K per m2 of floor through walls, windows and air, and the part
# of that through the ground floor; the measured heat balance scales it (calibration)
LOSS_PER_M2, GROUND_SHARE = 1.2, 0.15
HOUSE_M2 = 250.0
SUN_TO_MASS = 0.6       # share of the sunlight that warms floors and walls first (ISO 13790)
WATCH_DAYS = 2          # days with a rise of the comfort limit watched before the take-over
SHORT_K, MAX_DISTANCE_K = 0.005, 0.5       # K, see distance_to_limit()
LEADS = (0, 1, 2, 4, 8, 12, 18, 26)     # optimal start: quarters before a rise of the comfort limit
SUP_BASE, SUP_RANGE = 50.0, (35.0, 60.0)      # degC, radiators; floor heating gets a lower range
SUP_BASE_FLOOR, SUP_RANGE_FLOOR = 35.0, (25.0, 45.0)


def slices(spec):
    """The core plans a house. A larger building is planned as one of this many equal slices of at most HOUSE_M2:
    the temperatures stay the same, the floor area and every heat flow and power are divided."""
    return max(1.0, (sum(spec["zone_areas"]) + sum(z["oppervlak_m2"] for z in spec.get("passive", []))) / HOUSE_M2)


def zone_areas(spec):
    """Floor area per room of what is planned."""
    n = slices(spec)
    return [a / n for a in list(spec["zone_areas"]) + [z["oppervlak_m2"] for z in spec.get("passive", [])]]


def heat_balance(d):
    """Heat loss of the whole house (W/K) from the mean heat input and the mean temperature difference."""
    n = len(d["Tz"])
    gain = np.asarray(d["Qrad"], float).reshape(n, -1).sum(axis=1) + np.asarray(d["S"])[:n] + np.asarray(d["I"])[:n]
    return float(gain.mean() / np.mean(np.nanmean(d["Tz"], axis=1) - np.asarray(d["T_o"])[:n]))


def build_house(spec, loss=None):
    """Configure the core for a test case: its rooms (passive ones included) with priors by floor area.
    loss: measured heat loss of the house in W/K (heat_balance), which scales the priors."""
    areas, nc = zone_areas(spec), len(spec["zones"])
    ids = list(spec["zones"]) + [z["id"] for z in spec.get("passive", [])]
    emitters = ["floor"] if spec["floor"] else ["radiator"]
    zones = []
    for i, zid in enumerate(ids):
        z = {"id": zid, "floor": 0, "envelope": LOSS_PER_M2 * areas[i], "emitter": 50.0, "internal": areas[i] / sum(areas),
             "solar": areas[i] / sum(areas), "emitter_types": emitters, "oppervlak_m2": areas[i]}
        if i >= nc:                                    # a hall borders on every room
            z.update(controlled=False, measured=True, neighbours=ids[:nc])
        elif i:
            z["neighbours"] = [ids[i - 1]]
        zones.append(z)
    total = LOSS_PER_M2 * sum(areas)
    house = {"zones": zones, "attic": False, "floor_envelope": GROUND_SHARE * total, "calibration": 1.0,
             "construction_year": spec["year"], "sun_to_mass": SUN_TO_MASS}
    mc.configure(house)
    if loss is not None:
        # walls and ground scale with the measured loss; the core adds a fixed part for the roof
        roof = mc.model_h(mc.default_params()) - (1.0 + GROUND_SHARE) * total
        scale = float(np.clip((loss - roof) / ((1.0 + GROUND_SHARE) * total), 0.25, 4.0))
        mc.configure(dict(house, calibration=scale))
    return mc.default_params(), dict(mc.DEFAULT_PLANT, q_max=20000.0)


def forecast(env, t0, n):
    """Model inputs on the 15-minute grid from the case's own weather and occupancy files."""
    w = env.res.forecast(t0, n)
    return {"T_o": w["T_o"], "T_att": w["T_o"] + 3.0, "I": w["I"] / slices(env.spec), "Qv": np.zeros(n),
            "S": w["S"] * GLASS_PER_FLOOR * sum(zone_areas(env.spec))}


def supply_range(spec):
    return (SUP_BASE_FLOOR, SUP_RANGE_FLOOR) if spec["floor"] else (SUP_BASE, SUP_RANGE)


def excitation(k, nc, base, sup_base, rng, state):
    """Identification action of quarter k: every 4 h another setpoint per room and another supply
    temperature; every fourth block the heat is off, so losses and sun show without heating."""
    if k % 16 == 0:
        state["sp"] = base + rng.choice([-1.5, 0.0, 1.0, 2.0], nc)
        state["sup"] = sup_base + float(rng.choice([-10.0, -2.0, 6.0]))
    heat = (k // 16) % 4 != 2
    sp = state["sp"] if heat else np.full(nc, 12.0)
    return {"setpoints": sp, "supply": state["sup"], "heat": heat}


def identify(env, start, days, seed=3):
    """Excite the plant for ``days`` and return the fit dataset (row k: state at the start of quarter
    k, mean heat during quarter k)."""
    spec, nc, n = env.spec, len(env.spec["zones"]), int(round(days * 96))
    base = float(np.max(env.res.band(env.spec["comfort"][:nc], start, n)[0]))
    env.reset(start_time=start, period_s=n * DT)
    obs, rng, state, rows, part = env._obs(), np.random.default_rng(seed), {}, [], 1.0 / slices(spec)
    for k in range(n):
        a = excitation(k, nc, base, supply_range(spec)[0], rng, state)
        t_room = obs["temp"]
        obs, _, _, _, _ = env.step(a)
        m = obs["mean"]
        rows.append({"Tz": t_room, "Tmean": m["temp"], "Qrad": part * m["qrad"], "Qsrc": part * float(m["heat_input"]),
                     "q_energy": part * float(m["q_energy"]), "p_ele": part * float(m["p_ele"]), "t_sup": float(m["t_sup"]),
                     "sp": a["setpoints"], "sup_sp": a["supply"], "on": a["heat"]})
    env.close()
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    d.update(forecast(env, start, n))
    d["w"] = np.ones(n)
    return d


def limits(env, t0, n):
    """Lower comfort limit of the controlled rooms per quarter, (n, zones)."""
    return env.res.band(env.spec["comfort"][:len(env.spec["zones"])], t0, n)[0]


def rises(env, t0, n):
    """Quarters in [t0, t0 + n) at which the comfort limit of a room goes up: (n,) bool."""
    return (np.diff(limits(env, t0 - DT, n + 1), axis=0) > 0.3).any(axis=1)


def usual_shortage(env, before):
    """Watch the existing control before the take-over, as HeatMind does in a real house: how far (K) every
    room stays below its comfort limit after each rise of that limit, until the next rise (a day at most).
    Returns {quarter of the day of the rise: (quarters, zones)}, the mean over the last WATCH_DAYS days with a
    rise before time ``before``, or None when the limit did not rise in two weeks. Never looks back beyond the
    start of the year: a test case that starts at a negative time hangs."""
    first = max(before - 14 * DAY, 0.0)
    at = first + DT * np.flatnonzero(rises(env, first, int((before - first) / DT)))
    end = np.minimum(np.append(at[1:], np.inf), at + DAY)
    at, end = at[end <= before], end[end <= before]
    if not len(at):
        return None
    seen = at >= DAY * np.unique(at // DAY)[-WATCH_DAYS:][0]
    at, end = at[seen], end[seen]
    start = max(at[0] - 0.75 * DAY, 0.0)
    env.reset(start_time=start, period_s=end[-1] - start)
    temp, done = [], False
    while not done:
        obs, _, done, _, _ = env.step(None)
        temp += [q["temp_end"][:len(env.spec["zones"])] for q in obs["fine"]]
    env.close()
    short = np.maximum(limits(env, start, len(temp)) - np.array(temp), 0.0)
    runs = {}
    for a, b in zip(at, end):
        runs.setdefault(round(a % DAY / DT), []).append(short[round((a - start) / DT):round((b - start) / DT)])
    return {q: np.mean([r[:min(map(len, rs))] for r in rs], axis=0) for q, rs in runs.items()}


def after_rise(env, usual, t0, n):
    """The usual shortage laid behind every rise in the horizon and the last one before it, (n, zones). A rise
    at a time of day that was not watched takes the watched one nearest to it on the clock."""
    out = np.zeros((n, len(env.spec["zones"])))
    if not usual:
        return out
    day = round(DAY / DT)
    at = np.flatnonzero(rises(env, t0 - DAY, day + n)) - day
    for k, following in zip(at, [*at[1:], n]):
        clock = round(t0 / DT + k) % day
        short = usual[min(usual, key=lambda q: min((q - clock) % day, (clock - q) % day))]
        a, b = max(k, 0), min(k + len(short), following)
        if b > a:
            out[a:b] = short[a - k:b - k]
    return out


def distance_to_limit(needed):
    """How far (K) above its floor every room has to be planned so that it really stays there. A thermostat hunts and a
    model errs, so a room that is planned exactly on its limit is below it half of the time. needed: per
    quarter of the past week and per room the distance that would just have been enough. Returns the
    smallest distance at which the rooms would have been short by at most SHORT_K on average."""
    tried = np.arange(0.0, MAX_DISTANCE_K + 1e-9, 0.05)
    enough = np.array([np.maximum(np.asarray(needed) - m, 0.0).mean(axis=0) for m in tried]) <= SHORT_K
    return np.where(enough.any(axis=0), tried[np.argmax(enough, axis=0)], MAX_DISTANCE_K)


def held_at(sp, temp, share):
    """Where each thermostat really holds its room, with the production estimator: how far (K) below what was
    asked. The share of its capacity a room draws plays the role of the valve position. (offsets, samples)"""
    return mc.thermostat_offsets({"sp": np.asarray(sp, float), "Tz": np.asarray(temp, float), "valve": np.asarray(share, float),
                                  "dhw": np.zeros(len(sp))}, min_steps=16, max_spread=0.5)


def fit_plant(d, plant, spec):
    """Heating system from the measurements: supply curve, emitter capacity per room, where each
    thermostat holds its room, and the efficiency of the source."""
    plant, nc = dict(plant), len(spec["zones"])
    q = d["Qrad"].sum(axis=1)
    on = d["on"] & (q > 200.0)
    if on.sum() < 12:
        return plant, {"skipped": f"only {int(on.sum())} quarters with heat"}
    if spec["inputs"]["supply"]:
        A = np.column_stack([np.ones(on.sum()), d["sup_sp"][on]])
        a, b = np.linalg.lstsq(A, d["t_sup"][on], rcond=None)[0]
        plant["stooklijn"] = [float(a), float(b), 0.0]
    else:
        plant["stooklijn"] = [float(np.median(d["t_sup"][on])), 0.0, 0.0]
    # emitter capacity: the most heat a room got at the modelled water temperature (upper decile of the
    # quarters in which its emitter worked, so a thermostat that throttles does not hide it)
    tw = mc.water_temp(plant, d["sup_sp"], d["T_o"])
    ua = d["Qrad"] / np.maximum(tw[:, None] - d["Tmean"], 1.0)
    prior = list(plant["UA"]) + list(plant.get("UA_p") or [])
    cap = []
    for z in range(ua.shape[1]):
        work = ua[on & (d["Qrad"][:, z] > 0.05 * np.max(d["Qrad"][:, z])), z]
        cap.append(float(np.percentile(work, 90)) if len(work) > 12 else float(prior[z]))
    plant["UA"], plant["UA_p"] = cap[:nc], cap[nc:]
    off, n_off = held_at(d["sp"], d["Tmean"], np.where(d["on"][:, None], ua / np.asarray(cap), 0.0))
    off = [round(v, 2) if v is not None else mc.THERMOSTAT_OFFSET for v in off]       # as the nightly fit does
    plant["th_offset"], plant["q_loss"] = off, 0.0
    if d["q_energy"].sum() > 0:
        # what a pump with variable speed uses at full flow: the slope of the electricity against the largest
        # part of its capacity that a room draws (a pump at fixed speed has no slope)
        flow = np.clip(np.max(ua[:, :nc] / np.asarray(cap[:nc]), axis=1), 0.0, 1.0)[on]
        if on.sum() > 20 and np.std(flow) > 0.05:
            plant["pump_w"] = round(max(float(np.polyfit(flow, d["p_ele"][on], 1)[0]), 0.0), 1)
    info = {"stooklijn": plant["stooklijn"], "UA": cap, "th_offset": off, "th_offset_n": n_off,
            "pump_w": plant.get("pump_w", 0.0)}
    if d["q_energy"].sum() > 0:
        info["eta"] = float(np.clip(q.sum() / d["q_energy"].sum(), 0.3, 1.0))
    else:                                              # heat pump: scale the COP curve to the meter
        c = mc.cop(dict(plant, eta=1.0), mc.water_temp(plant, d["sup_sp"], d["T_o"]), d["T_o"])
        plant["eta"] = float(np.clip((q[on] / c[on]).sum() / max(d["p_ele"][on].sum(), 1.0), 0.1, 0.8))
        plant["standby"] = float(np.clip(np.percentile(d["p_ele"], 5), 0.0, 100.0))
        info["eta"] = plant["eta"]
    return plant, info


def leave_alone(spec, setpoints, own):
    """Setpoints to write; None for a thermostat whose own programme asks the same. Only where setpoints are all
    the plan steers: with a supply temperature or a heat demand to follow, the thermostats stay in our hands."""
    if spec["inputs"]["supply"] or spec["inputs"].get("heat_gate"):
        return [float(v) for v in setpoints]
    return [None if abs(v - o) < 0.005 else float(v) for v, o in zip(setpoints, own)]


def run_mpc(env, p, plant, eta, start, days, step_s=DT, usual=None, horizon_h=36.0, warmup_s=0.0):
    """Receding horizon: measure, estimate, optimise, apply the first step.
    warmup_s: time under the case's own control before ``start``.
    usual: what usual_shortage() measured on the existing control; None = no lag is accepted."""
    spec, nc = env.spec, len(env.spec["zones"])
    n, sub = int(horizon_h * 4), int(step_s / DT)
    sup0, sup_lim = supply_range(spec)
    env.reset(start_time=start, period_s=days * DAY, warmup_s=warmup_s)
    obs, est, sysd = env._obs(), mc.Estimator(p), mc.build_system(p)
    est.init(obs["temp"])
    offs, gas = np.asarray(plant["th_offset"], float), bool(env.res.heat)
    init, gate, log, plan_s, done = None, None, [], 0.0, False
    plant, seen = dict(plant), {"sp": [], "temp": [], "share": []}
    # the same house with nobody but its own control, as the model sees it: what a plan is compared with
    alone = est.T.copy()
    above, needed, warm = np.zeros(nc), [], np.ones(nc, bool)
    while not done:
        t = env.t
        if seen["sp"] and t % DAY < 1.0:
            # every night, as HeatMind does: measure again where the thermostats hold the rooms
            plant = fitpipe.kept_on_reject(plant, {}, held_at(**seen)[0], nc, mc.THERMOSTAT_OFFSET)
            offs = np.asarray(plant["th_offset"], float)
            above = distance_to_limit(needed[-7 * 96:])
        inp = forecast(env, t, n)
        lower, upper = env.res.band(spec["comfort"][:nc], t, n)
        limit = limits(env, t - DT, sub + 1)
        # the normal programme is a thermostat's: the setpoint goes up when the limit does, not before
        normal = np.column_stack([env.res.lower(z, t + DT * (np.arange(n) + 0.5)) for z in spec["comfort"][:nc]])
        normal = normal + offs
        if spec.get("q_cool"):          # the house cools itself; what the plan heats too much comes back as electricity
            inp["T_cool"] = np.column_stack([env.res.upper(z, t + DT * (np.arange(n) + 0.5)) for z in spec["comfort"][:nc]])
        price = np.array([env.price_mean(t + j * DT, DT) for j in range(n)])
        # After a rise of the limit the rooms may lag behind it, but not more than they used to, or than they would
        # today under the existing control. That comes from the same model as the plan, so where the model is too slow
        # the plan does not start hours early to be better than it really has to be.
        today = mc.simulate(sysd, p, plant, alone, est.d, inp, normal, np.full(n, sup0))["T"]
        alone = today[sub]
        floor = np.minimum(lower - after_rise(env, usual, t, n), today[1:, :nc])
        ctx = {"pref": lower + above, "lower": lower + above, "upper": np.maximum(upper, lower + above), "price_eff": price,
               "lead_set": LEADS, "align": True, "comfort_ref": floor + above}
        if gas:
            ctx.update(heat_carrier="gas", price_gas=np.array([env.heat_price(t + j * DT, DT) for j in range(n)]), gas_eta=eta, q_loss_w=0.0)
        s = time.time()
        opt = mc.optimise(sysd, p, plant, est.T, est.d, inp, normal + above, np.full(n, sup0), ctx,
                          sup_limits=sup_lim, init=init, weights=MPC_WEIGHTS)
        plan_s += time.time() - s
        init = dict(opt["decisions"], age=sub)
        need = float(opt["res"]["Q"][:sub].sum(axis=1).mean())
        gate = control.gate_decision(need, gate)
        action = {"setpoints": leave_alone(spec, opt["sp"][0], normal[0] - offs), "supply": float(opt["sup"][0]),
                  "heat": gate == "on"}
        predicted = opt["res"]["T"][sub, :nc]
        obs, _, done, _, _ = env.step(action)
        for j, q in enumerate(obs["fine"]):
            heat, room = q["qrad"] / slices(spec), q["temp"][:nc]
            seen["sp"].append(opt["sp"][0])
            seen["temp"].append(room)
            seen["share"].append(heat[:nc] / np.maximum(q["t_sup"] - room, 1.0) / np.asarray(plant["UA"][:nc]) * action["heat"])
            # a room that still warms up after a rise is late, which no distance solves; from the moment it is
            # (nearly) there it counts
            warm = (warm & ~(limit[j + 1] > limit[j] + 0.3)) | (room >= floor[j] - 0.3)
            needed.append(np.where(warm, floor[j] + above - room, 0.0))
            known, hv = mc.zone_heat_inputs(p, inp["S"][j], inp["I"][j], inp["Qv"][j], est.T[:mc.NZ])
            est.step(inp["T_o"][j], inp["T_att"][j],
                     mc.pad_q(heat) + known + hv * (inp["T_o"][j] - est.T[:mc.NZ]), q["temp_end"],
                     sun=p["g"] * inp["S"][j])
        log.append({**log_row(obs), "sp": [float(v) for v in opt["sp"][0]], "sup": action["supply"],
                    "heat": action["heat"], "T_pred": [float(v) for v in predicted],
                    "held": [float(v) for v in offs], "above": [float(v) for v in above],
                    "T_ref": [float(v) for v in floor[sub - 1]],
                    "stored_j": round(stored_j(p, opt), 0), "term_eur": round(float(opt["terminal"]), 4)})
    env.close()
    return env.kpis(), log, plan_s / max(len(log), 1)


def stored_j(p, opt):
    """Heat (J) left in the building mass (Cz+Cm) at the horizon end, relative to the baseline
    plan: the quantity the terminal value in optimise() prices. opt: an optimise() result."""
    cap = np.concatenate([p["Cz"], p["Cm"]])
    return float(cap @ (opt["res"]["T"][-1] - opt["base_res"]["T"][-1]))


def log_row(obs):
    """One control step for the results file: end temperatures, mean powers and the mean price."""
    m = obs["mean"]
    return {"t": obs["time"], "T": [float(v) for v in obs["temp"]], "P": float(m["p_ele"]),
            "q": float(m["q_energy"]), "qrad": [float(v) for v in m["qrad"]],
            "t_set": [float(v) for v in obs["t_set"]], "t_sup": float(m["t_sup"]), "price": float(obs["price"])}
