"""Benchmark moprecont against a BOPTEST test case (no Docker; FMU via fmpy).

Phases:
  1. weather scan: a passive FMU instance records the boundary conditions (perfect-forecast
     stand-in, as the BOPTEST framework provides forecasts);
  2. identification: the FMU is excited (setpoint/supply variations, like the learning mode)
     and moprecont's grey-box model is fitted on the recorded data with fit_building();
  3. evaluation over a cold week: (a) the BOPTEST baseline controller (no overrides),
     (b) moprecont in a receding-horizon loop (optimise() every control step, first block
     applied to the FMU's setpoint/supply overrides).

KPIs (energy, cost, comfort degree-hours) are measured on the FMU, identical weather for both
controllers. Usage:

    python -m bench.run_boptest --testcase twozone_apartment_hydronic \
        --start-day 350 --ident-days 3 --eval-days 7 --step 3600 --out /tmp/boptest_results.json

Requires: pip install "moprecont[bench]" and libgfortran.so.4 (see bench/boptest_env.py).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.boptest_env import BoptestEnv, record_weather  # noqa: E402
import moprecont.core.mpc_core as mc  # noqa: E402

DAY = 86400.0

# CI gate (--gate): the MPC is judged on THREE axes against the test case's own baseline controller
# on the short (2.5 d ident + 3 d eval) window, each a hard constraint:
#   cost     delta_cost_pct <= the per-case limit below (unchanged: the heat-pump, twozone, multizone
#            and bestest_air cases must beat the baseline; bestest_hydronic stays a no-regression
#            threshold until the fit-quality project lands)
#   energy   delta_energy_pct <= GATE_MAX_DELTA_ENERGY_PCT: load-shifting may move consumption in
#            time, but not structurally increase it
#   comfort  kh_under / kh_over may not exceed the baseline by more than GATE_COMFORT_REL_MARGIN
#            plus GATE_COMFORT_ABS_MARGIN_KH (issue #55: a cost-only gate rewards "savings" that are
#            really underheating — the COP-valuation variant scored -14.1 % cost with kh_under 68.4)
# The energy and comfort margins are relative to the baseline measured in the same run, so nothing is
# calibrated per test case. A case not listed in GATE_MAX_DELTA_COST_PCT keeps the old behaviour: no
# gate, passed=None. Consumers (bench/mcp_server.py) rely on the top-level "passed" key.
GATE_MAX_DELTA_COST_PCT = {
    "bestest_hydronic_heat_pump": 0.0,
    "twozone_apartment_hydronic": 0.0,
    "multizone_residential_hydronic": 0.0,
    "bestest_air": 0.0,
    "bestest_hydronic": 20.0,
}
GATE_MAX_DELTA_ENERGY_PCT = 10.0
GATE_COMFORT_REL_MARGIN = 0.25
GATE_COMFORT_ABS_MARGIN_KH = 2.0


def benchmark_gate(testcase, delta_cost_pct, delta_energy_pct, kpi_base, kpi_mpc):
    """Three-axis gate (cost, energy, comfort) of the MPC against the baseline of the same run.

    Returns a machine-readable dict; the top-level "passed" is True only when every axis passes,
    False when any axis fails, and None when the test case has no cost limit configured (the old
    skip behaviour). Non-finite deltas fail their axis instead of passing silently.
    """
    limit_cost = GATE_MAX_DELTA_COST_PCT.get(testcase)
    if limit_cost is None:
        return {"axes": {}, "passed": None, "limit_delta_cost_pct": None}
    axes = {
        "cost": {"delta_pct": delta_cost_pct, "limit_pct": limit_cost,
                 "passed": bool(math.isfinite(delta_cost_pct) and delta_cost_pct <= limit_cost)},
        "energy": {"delta_pct": delta_energy_pct, "limit_pct": GATE_MAX_DELTA_ENERGY_PCT,
                   "passed": bool(math.isfinite(delta_energy_pct)
                                  and delta_energy_pct <= GATE_MAX_DELTA_ENERGY_PCT)},
    }
    for key in ("kh_under", "kh_over"):
        base, mpc = float(kpi_base[key]), float(kpi_mpc[key])
        limit = base * (1.0 + GATE_COMFORT_REL_MARGIN) + GATE_COMFORT_ABS_MARGIN_KH
        axes[key] = {"base": base, "mpc": mpc, "limit": limit,
                     "passed": bool(math.isfinite(base) and math.isfinite(mpc) and mpc <= limit)}
    return {"axes": axes, "passed": all(a["passed"] for a in axes.values()),
            "limit_delta_cost_pct": limit_cost}


def build_house(n_zones, floor=False, emitter=None, area=25.0, year=1995):
    """Grey-box house with n_zones controlled zones (two floors, chain of neighbours)."""
    ets = emitter or (["floor"] if floor else ["radiator"])
    zones = []
    for i in range(n_zones):
        z = {"id": f"z{i}", "floor": 0 if i < (n_zones + 1) // 2 else 1,
             "envelope": 12.0, "emitter": 50.0, "internal": 1.0 / n_zones, "solar": 1.0 / n_zones,
             "emitter_types": ets, "oppervlak_m2": area}
        if i > 0:
            z["neighbours"] = [f"z{i - 1}"]
        zones.append(z)
    mc.configure({"zones": zones, "attic": True, "floor_envelope": 4.0, "calibration": 1.0,
                  "construction_year": year})
    return mc.default_params(), dict(mc.DEFAULT_PLANT, q_max=12000.0)


def excitation_setpoint(k, step_s, n_zones, base=(20.0,)):
    """Block-wise setpoint/supply excitation for the identification phase (learning-mode style).

    Every 6th 6 h block that falls in daylight hours (10-16 h) runs with the heat OFF: with the sun
    still on, the room's response isolates solar gain (g) from transmission losses (k_env), which a
    permanently-heating excitation cannot separate.
    """
    block = int((k * step_s) // (6 * 3600.0))
    hour = (k * step_s / 3600.0) % 24
    if block % 4 in (1, 2) and 10 <= hour < 16:
        return [12.0] * n_zones, 5.0
    shift = [0.0, 2.0, -1.5, 1.0][block % 4]
    sup = 38.0 + 5.0 * [1.0, -1.0, 0.5, -0.5][block % 4]
    sp = [base[min(i, len(base) - 1)] + shift for i in range(n_zones)]
    return sp, sup


def run_identification(env, weather, start_ident, days, step_s, n_zones, base, lumped=False,
                       cooldown_h=8.0):
    """Excite the plant and record the moprecont dataset (15-min grid). The last cooldown_h hours run
    with the heat off: that free-cooldown window is what estimate_tau uses for the mass prior.

    lumped=True: no per-zone heat output exists (e.g. multizone_residential) -> record the
    mean zone temperature and the total boiler/thermal power as a single-zone dataset.
    """
    n = int(days * DAY / 900.0)
    env.reset(start_time=start_ident, period_s=days * DAY)
    rec = {k: [] for k in ("T_o", "S", "I", "Tz", "Qrad", "Qsrc", "sp", "sup_sp")}
    k = 0
    while k < n:
        if k * 900.0 >= (days * DAY) - cooldown_h * 3600.0:
            # heat really off (cold supply, low setpoint): free cooldown for the tau estimate
            sp, sup = [12.0] * n_zones, 5.0
        else:
            sp, sup = excitation_setpoint(k, 900.0, n_zones, base)
        sp_full = [sp[0]] * len(env.spec["zones"]) if lumped else sp
        rec["sp"].append([sp[0]])               # the lumped model has one zone
        rec["sup_sp"].append(float(sup))
        sp = sp_full
        obs, _, terminated, _, _ = env.step({"setpoints": sp, "supply": sup})
        w = weather[k]
        rec["T_o"].append(w["t_out"])
        rec["S"].append(max(w["solar"], 0.0))
        rec["I"].append(float(np.sum(w["internal"])))
        rec["Qsrc"].append(float(obs["q_energy"]))     # heat source energy: the tau gate uses this
        if lumped:
            rec["Tz"].append([float(np.mean(obs["temp"]))])
            rec["Qrad"].append([float(obs["q_energy"])])
        else:
            rec["Tz"].append(list(obs["temp"]))
            rec["Qrad"].append(list(obs["qrad"]))
        k += 1
        if terminated:
            break
    env.close()
    d = {"T_o": np.array(rec["T_o"]), "T_att": np.array(rec["T_o"]) + 3.0,
         "S": np.array(rec["S"]), "I": np.array(rec["I"]), "Qv": np.full(len(rec["T_o"]), 120.0),
         "Qrad": np.array(rec["Qrad"]), "Tz": np.array(rec["Tz"]), "Qsrc": np.array(rec["Qsrc"]),
         "sp": np.array(rec["sp"]), "sup_sp": np.array(rec["sup_sp"])}
    # trust weights: down-weight the 2 h after each setpoint/supply change — the emitter heat lags
    # the command there and those steps would otherwise pull the fit (same idea as fitdata's
    # clipped-gains down-weighting in production)
    n = len(d["T_o"])
    w = np.ones(n)
    changed = np.any(np.abs(np.diff(d["sp"], axis=0)) > 0.05, axis=1) | (np.abs(np.diff(d["sup_sp"])) > 0.5)
    for k in np.flatnonzero(changed):
        w[k + 1:k + 9] = np.minimum(w[k + 1:k + 9], 0.3)
    d["w"] = w
    return d


def _json_safe(o):
    """Recursively make a structure strict-JSON safe: non-finite floats become None and numpy
    scalars become plain python numbers (gate info can hold inf/nan on degenerate windows)."""
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def horizon_stored_j(p, opt):
    """Heat (J) left in the building mass (Cz+Cm) at the horizon end, relative to the baseline
    plan — the quantity the terminal value in optimise() prices. opt: an optimise() result."""
    cap = np.concatenate([p["Cz"], p["Cm"]])
    return float(cap @ (opt["res"]["T"][-1] - opt["base_res"]["T"][-1]))


def fit_block(sc, p_fit, gate_info, tau_est, tau_mass_h_fit, fit_candidate):
    """The results.json "fit" block: the accepted candidate's scores plus the persisted gate and
    tau diagnostics (previously stdout-only). Non-finite values are sanitised to null."""
    return _json_safe({"rmse_all": sc["rmse_all"], "unc": sc.get("unc"),
                       "k_env": float(p_fit["k_env"][0]),
                       "fit_candidate": fit_candidate,
                       "gate": gate_info,
                       "tau_est": tau_est,
                       "cm_target_used": (gate_info or {}).get("cm_target_used"),
                       "tau_mass_h": tau_mass_h_fit})


def fit_with_gate(d, p0, plant, tau_s=None, val_days=0.75, iters=20, force=None):
    """Production-style fit acceptance (fitpipe.run): fit on all but the last val_days, then compare
    each candidate with the prior model on the held-out stretch — open-loop RMSE AND closed-loop RMSE
    (12 h segments on the short validation stretch) — and keep a fit only when clearly better.
    Returns (p, info). force: None/"auto" keeps the gate selection (default, unchanged behaviour);
    a candidate name ("no_anchor"/"cm_target") or "prior" overrides which model is returned, while
    the gate still scores every candidate (info stays complete)."""
    n_val = int(val_days * 96)
    train = {k: (v[:-n_val] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    val = {k: (v[-n_val - 1:] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    valid = ~np.isnan(val["Tz"][:, :mc.NC]).any(axis=1) & ~np.isnan(val["sp"]).any(axis=1)
    vstarts = mc.make_segments(len(val["T_o"]) - 1, 48, 24, valid)
    L_VAL = 48
    # short windows (CI gate: 2.5 d ident): fall back to 12 h training segments so the fit has >= 3
    n_train = len(train["T_o"])
    L_TRAIN = 96 if len(mc.make_segments(n_train - 1, 96, 48, ~np.isnan(train["Tz"][:, :mc.NC]).any(axis=1))) >= 3 else 48
    # two-stage mass anchor like production fitpipe (h_target from the *fitted* model, not the
    # prior): fit once unanchored, then tau*H uses the learned heat-loss coefficient
    p_stage1, _sc1 = None, None
    candidates = [("no_anchor", None, None)]
    if tau_s:
        candidates.append(("cm_target", "tau", tau_s))
    prior = {"rmse_all": float("inf"), "cl": float("inf")}
    if len(vstarts):
        prior = {"rmse_all": mc.score(p0, val, vstarts, L=L_VAL)["rmse_all"],
                 "cl": mc.closed_loop_score(p0, plant, val, vstarts, L=L_VAL)}
    best, best_plant, info = p0, plant, {"accepted": "prior", "prior": prior}
    made = {}                                   # name -> (p, plant) of every candidate that fitted

    def _diag(p_c, ct):
        """Per-candidate mass diagnostics: fitted total Cm (J/K), its mass tau (h) and the anchor
        target the fit actually used (None for the unanchored candidate)."""
        try:
            tau_h = round(mc.mass_tau_h(p_c), 2)
        except Exception:
            tau_h = None
        return {"cm_jk": float(np.sum(p_c["Cm"])),
                "tau_mass_h": tau_h,
                "cm_target_used": (float(ct) if ct else None)}

    for name, ct, tau in candidates:
        try:
            if ct == "tau":
                if p_stage1 is None:
                    p_stage1, _sc1 = mc.fit_building(train, iters=iters, cm_target=None, L=L_TRAIN)
                ct = tau * mc.model_h(p_stage1)
                info["cm_target_used"] = float(ct)      # the anchor target the fit actually uses
                p_c, sc = mc.fit_building(train, p_init=p_stage1, iters=iters, cm_target=ct, L=L_TRAIN)
            else:
                p_c, sc = mc.fit_building(train, iters=iters, cm_target=None, L=L_TRAIN)
                if p_stage1 is None:
                    p_stage1, _sc1 = p_c, sc
            # emitter calibration like production fitpipe: with which UA do the emulated thermostats
            # reproduce the measured temperatures? then refit once on the calibrated plant
            plant_c, cinfo = mc.calibrate_emitters(p_c, plant, train)
            if "UA" in cinfo:
                p_c, sc = mc.fit_building(train, p_init=p_c, iters=10, cm_target=ct, L=L_TRAIN)
                info.setdefault(name, {})["ua"] = [round(float(v), 1) for v in plant_c["UA"]]
            else:
                plant_c = plant
        except Exception as err:
            info[name] = {"error": str(err)}
            continue
        made[name] = (p_c, plant_c)
        if not len(vstarts):
            info.setdefault(name, {}).update({"rmse_train": sc["rmse_all"], "no_val": True,
                                              **_diag(p_c, ct)})
            if best is p0:
                best, best_plant, info["accepted"] = p_c, plant_c, name
            continue
        s_new = mc.score(p_c, val, vstarts, L=L_VAL)["rmse_all"]
        cl_new = mc.closed_loop_score(p_c, plant_c, val, vstarts, L=L_VAL)
        # update (not overwrite) so the emitter-calibration "ua" recorded above survives
        info.setdefault(name, {}).update({"rmse_train": sc["rmse_all"], "rmse_val": round(s_new, 3),
                                          "cl_val": round(cl_new, 3), "unc": sc.get("unc"),
                                          **_diag(p_c, ct)})
        # accept like fitpipe (open-loop clearly better, or closed-loop clearly better with open loop
        # not much worse); among accepted candidates pick the best CLOSED-LOOP score: on the eval window
        # the model that controls best wins, not the one with the lowest open-loop RMSE
        better = s_new < 0.95 * prior["rmse_all"] or (cl_new < 0.9 * prior["cl"] and s_new < 1.2 * prior["rmse_all"])
        if better and (best is p0 or (cl_new if math.isfinite(cl_new) else s_new) < info.get("_best_val", float("inf"))):
            best, best_plant, info["accepted"] = p_c, plant_c, name
            info["_best_val"] = cl_new if math.isfinite(cl_new) else s_new
    if force and force != "auto":
        # --fit-candidate: overrule the gate's selection (the gate still scored every candidate)
        if force == "prior":
            best, best_plant, info["accepted"] = p0, plant, "prior"
            info["forced"] = "prior"
        elif force in made:
            best, best_plant = made[force]
            info["accepted"] = force
            info["forced"] = force
        else:
            info["forced"] = f"{force} unavailable; auto selection kept"
    info.pop("_best_val", None)
    info["prior"] = {k: round(v, 3) for k, v in prior.items()}
    return best, best_plant, info


def run_baseline(env, start, days, step_s, schedule=None):
    env.reset(start_time=start, period_s=days * DAY)
    env.comfort_schedule = schedule
    log = []
    while True:
        obs, _, terminated, _, _ = env.step(None)
        log.append({"t": obs["time"], "T": list(obs["temp"]), "P": obs["p_hp"] + obs["p_pump"],
                    "q": obs["q_energy"], "t_set": list(obs["t_set"]), "price": env.price_at(obs["time"])})
        if terminated:
            break
    kpi = env.kpis()
    env.close()
    return kpi, log


def run_mpc(env, weather, schedule, p, plant, start, days, step_s, weather_start=0.0, horizon_h=36.0,
            apply_all=False):
    """Receding horizon: optimise() each control step on the fitted model, apply first block."""
    n_h = int(horizon_h * 4)                      # 36 h at 15 min
    env.reset(start_time=start, period_s=days * DAY)
    env.comfort_schedule = schedule
    sp_model = schedule.mean(axis=1, keepdims=True) if apply_all else schedule
    # rolling measured-temperature history on the 15-min grid for the state estimate
    hist_T = []
    w0 = int(weather_start / 900.0)
    log = []
    init = None
    t = start
    while t < start + days * DAY:
        k15 = int(t / 900.0) - w0
        t_obs = env._obs()["temp"]
        hist_T.append([float(np.mean(t_obs))] if apply_all else list(t_obs))
        Tz = np.array(hist_T)
        x0 = mc.start_state(Tz, len(Tz) - 1)
        # forecast inputs from the weather scan
        idx = np.clip(np.arange(k15, k15 + n_h), 0, len(weather) - 1)
        inp = {"T_o": np.array([weather[i]["t_out"] for i in idx]),
               "T_att": np.array([weather[i]["t_out"] for i in idx]) + 3.0,
               "S": np.clip([weather[i]["solar"] for i in idx], 0, None),
               "I": np.array([float(np.sum(weather[i]["internal"])) for i in idx]),
               "Qv": np.full(n_h, 120.0)}
        s_idx = np.clip(np.arange(int(t / 900.0) - int(start / 900.0),
                                  int(t / 900.0) - int(start / 900.0) + n_h), 0, len(schedule) - 1)
        sp_base = np.array([sp_model[i] for i in s_idx])        # (n_h, NC) baseline schedule
        sup_base = np.full(n_h, 38.0)
        price = np.array([env.price_at(start + j * 900.0) for j in range(n_h)])
        # lower band at schedule - 1 K, the same threshold the env's comfort KPI uses (boptest_env
        # _step_cost: under = sched - 1 - T). Previously this was schedule - 3 K, which let the MPC
        # collect cost "savings" in the 2 K between sp-3 and sp-1 that the KPI counts as underheating
        # (issue #55 baseline measurement: kh_under 5.5 -> 68.4 on bestest_hydronic). The objective may
        # be stricter than the KPI, never looser; upper (+2) and warm (+1.5) stay stricter than the
        # KPI's over threshold (sched + 3) on purpose.
        ctx = {"pref": sp_base, "lower": sp_base - 1.0, "upper": sp_base + 2.0,
               "warm": sp_base + 1.5, "price_eff": price}
        # thermally priced cases: plan on the price per delivered kWh (the env prices q_energy at
        # price x thermal_factor), not on a heat-pump COP (#27: heat source per end-use). Measured on the
        # CI gate window: multizone_residential_hydronic -22.4 -> -33.0 %, bestest_air -20.0 -> -26.6 %;
        # bestest_hydronic -14.1 -> +3.4 % (see #55: a terminal-value retention by the mass time
        # constant did not fix it and cost multizone its gain), so that case keeps the COP valuation
        if env.spec.get("thermal_plan"):
            th = (np.full(n_h, env.thermal_price) if env.thermal_price is not None
                  else price * env.thermal_factor)
            ctx.update(heat_carrier="gas", price_gas=th, gas_eta=1.0, q_loss_w=0.0)
        opt = mc.optimise(mc.build_system(p), p, plant, x0, np.zeros(mc.NZ), inp,
                          sp_base, sup_base, ctx, sup_limits=(25.0, 50.0), init=init)
        init = opt["decisions"]
        stored_j = horizon_stored_j(p, opt)      # heat (J) left in the mass at the horizon end
        term_eur = float(opt["terminal"])         # what the plan's terminal value prices it at
        b = min(int((t - start) // (2 * 3600.0)), len(opt["shift_blocks"]) - 1)
        shift = float(opt["shift_blocks"][b])
        zoff = np.array([opt["decisions"]["zoff"][z] for z in range(mc.NC)])
        if apply_all:
            sp_full = np.array([schedule[i] for i in s_idx])
            sp_now = np.clip(sp_full[0] + shift + float(zoff[0]),
                             sp_full[0] - 1.0 + 0.15, sp_full[0] + 2.0 + 0.15)
        else:
            sp_now = np.clip(sp_base[0] + shift + zoff, ctx["lower"][0] + 0.15, ctx["upper"][0] + 0.15)
        sup_now = float(np.clip(opt["sup"][0], 25.0, 50.0))
        obs, _, terminated, _, _ = env.step({"setpoints": list(sp_now), "supply": sup_now})
        log.append({"t": obs["time"], "T": list(obs["temp"]), "P": obs["p_hp"] + obs["p_pump"],
                    "sp": list(sp_now), "sup": sup_now, "q": obs["q_energy"],
                    "t_set": list(obs["t_set"]), "price": env.price_at(obs["time"]),
                    "stored_j": round(stored_j, 0), "term_eur": round(term_eur, 4)})
        t += step_s
        if terminated:
            break
    kpi = env.kpis()
    env.close()
    return kpi, log, opt


def main():
    from bench.scenarios import DEFAULT_SCENARIO, get_scenario, list_scenarios, price_profile
    ap = argparse.ArgumentParser()
    ap.add_argument("--testcase", default="twozone_apartment_hydronic")
    ap.add_argument("--scenario", default=DEFAULT_SCENARIO,
                    help="named scenario from bench/data/days.json (custom windows + official day-ahead "
                         "days); provides start-day/ident/eval defaults and the 24 h price profile. "
                         "Use --list-scenarios to see them")
    ap.add_argument("--list-scenarios", action="store_true", help="list scenarios (optionally with --tag) and exit")
    ap.add_argument("--tag", default=None, help="filter --list-scenarios by tag")
    ap.add_argument("--start-day", type=float, default=None)
    ap.add_argument("--ident-days", type=float, default=None)
    ap.add_argument("--eval-days", type=float, default=None)
    ap.add_argument("--step", type=float, default=3600.0)
    ap.add_argument("--no-fit", action="store_true",
                    help="skip identification, run MPC with the prior model (test cases without per-zone heat output)")
    ap.add_argument("--lumped-fit", action="store_true",
                    help="fit a single lumped zone on mean temperature + total thermal power, and apply "
                         "one shift to all zones (for test cases without per-zone heat output)")
    ap.add_argument("--fit-candidate", default="auto",
                    choices=["auto", "no_anchor", "cm_target", "prior"],
                    help="which fitted model the MPC eval runs on: auto = the gate's selection "
                         "(default; CI behaviour unchanged), or force one candidate / the prior model")
    ap.add_argument("--out", default="/tmp/boptest_results.json")
    ap.add_argument("--gate", action="store_true",
                    help="fast CI gate: short identification/eval and a pass/fail check of delta_cost "
                         "against GATE_MAX_DELTA_COST_PCT (exit 1 on failure)")
    args = ap.parse_args()
    if args.list_scenarios:
        for n in list_scenarios(tag=args.tag):
            sc = get_scenario(n)
            print(f"{n:28s} tags={','.join(sc.get('tags', [])):30s} start_day={sc.get('start_day')} "
                  f"ident={sc.get('ident_days')} eval={sc.get('eval_days')} price={sc.get('price')}")
        return
    sc = get_scenario(args.scenario)
    # scenario provides defaults; explicit CLI flags still win
    if args.start_day is None:
        args.start_day = float(sc.get("start_day", 350.0))
    if args.ident_days is None:
        args.ident_days = float(sc.get("ident_days", 3.0))
    if args.eval_days is None:
        args.eval_days = float(sc.get("eval_days", 7.0))
    prof = price_profile(sc)          # 24 h EUR/kWh
    print(f"scenario {args.scenario} tags={sc.get('tags', [])} price: "
          f"min={prof.min():.3f} max={prof.max():.3f} mean={prof.mean():.3f} EUR/kWh")
    if args.gate:
        # fast settings for CI: enough to see the controller's behaviour, not the full week
        args.ident_days = min(args.ident_days, 2.5)   # >= 3 fit segments of 24 h
        args.eval_days = min(args.eval_days, 3.0)
        if args.testcase == "bestest_air":
            args.start_day = 340.0

    from bench.boptest_env import TESTCASES
    spec = TESTCASES[args.testcase]
    n_zones = len(spec["zones"])

    start_ident = args.start_day * DAY
    start_eval = start_ident + args.ident_days * DAY
    total = (args.ident_days + args.eval_days) * DAY
    print(f"scanning weather {args.testcase} for {total / DAY:.0f} days ...")
    weather = record_weather(args.testcase, start_ident, total, step_s=900)
    print(f"  {len(weather)} steps, outdoor {min(w['t_out'] for w in weather):.1f}.."
          f"{max(w['t_out'] for w in weather):.1f} C")

    lumped = args.lumped_fit and not spec["qrad"]
    n_model = 1 if lumped else n_zones
    p0, plant = build_house(n_model, spec.get("floor", False), spec.get("emitter"),
                            spec.get("area", 25.0) * n_zones, spec.get("year", 1995))
    tau_est, gate_info = None, None
    if args.no_fit:
        p_fit, sc = p0, {"rmse_all": None, "unc": {}, "note": "prior model (no fit)"}
        print("no-fit mode: MPC runs on the prior model")
    else:
        print("identification (excitation + fit_building) ...")
        env = BoptestEnv(args.testcase, step_s=900, price_profile=prof)
        d = run_identification(env, weather, start_ident, args.ident_days, 900.0, n_model, (20.0, 18.0),
                               lumped=lumped)
        tau_est = mc.estimate_tau(d["Tz"], d["T_o"], d.get("Qsrc"))
        p_fit, plant, gate_info = fit_with_gate(d, p0, plant, tau_s=(tau_est or {}).get("tau_s"),
                                                iters=20, force=args.fit_candidate)
        if args.fit_candidate != "auto":
            print(f"  fit-candidate forced: {args.fit_candidate}")
        if tau_est:
            # report the anchor target the fit actually used (tau * H of the fitted stage-1 model,
            # the two-stage anchor in fit_with_gate); the prior-H variant is only a reference
            cm_used = (gate_info or {}).get("cm_target_used")
            cm_ref = tau_est["tau_s"] * mc.model_h(p0)
            used = (f"cm_target used {cm_used / 1e6:.1f}e6 J/K" if cm_used
                    else "cm_target n/a (anchor candidate did not run)")
            print(f"  cooldown tau: {tau_est['tau_h']:.1f} h over {tau_est['n']} steps "
                  f"-> {used} (prior-H reference {cm_ref / 1e6:.1f}e6)")
        acc = gate_info.get(gate_info["accepted"], {})
        sc = {"rmse_all": acc.get("rmse_val", acc.get("rmse_train")), "unc": acc.get("unc") or {},
              "gate": gate_info}
        print(f"  gate: accepted={gate_info['accepted']} prior_val={gate_info['prior']} "
              f"cand={ {k: v for k, v in gate_info.items() if k not in ('accepted', 'prior')} }")
        print(f"  accepted model: rmse_val={acc.get('rmse_val')} cl_val={acc.get('cl_val')} "
              f"k_env={float(p_fit['k_env'][0]):.2f} (prior {float(p0['k_env'][0]):.2f}) "
              f"Cm={float(np.sum(p_fit['Cm'])) / 1e6:.1f}e6")

    tau_mass_h_fit = None
    try:
        tau_mass_h_fit = round(mc.mass_tau_h(p_fit), 1)
        print(f"  mass tau (fitted) {tau_mass_h_fit:.1f} h")
    except Exception as e:  # noqa: BLE001
        print("  mass tau: n/a", e)
    print("baseline schedule scan ...")
    env = BoptestEnv(args.testcase, step_s=900, price_profile=prof)
    env.reset(start_time=start_eval, period_s=args.eval_days * DAY)
    schedule = []
    while True:
        obs, _, terminated, _, _ = env.step(None)
        schedule.append(list(obs["t_set"]))
        if terminated:
            break
    env.close()
    schedule = np.array(schedule)[: int(args.eval_days * DAY / 900.0)]

    print(f"baseline controller, {args.eval_days:.0f} days ...")
    env = BoptestEnv(args.testcase, step_s=args.step, price_profile=prof)
    kpi_base, log_base = run_baseline(env, start_eval, args.eval_days, args.step, schedule)
    print(f"  energy={kpi_base['energy_kwh']:.1f} kWh cost={kpi_base['cost_eur']:.2f} EUR "
          f"kh_under={kpi_base['kh_under']:.2f} kh_over={kpi_base['kh_over']:.2f}")

    print(f"moprecont MPC (receding horizon, step {args.step:.0f}s) ...")
    env = BoptestEnv(args.testcase, step_s=args.step, price_profile=prof)
    kpi_mpc, log_mpc, _ = run_mpc(env, weather, schedule, p_fit, plant,
                                  start_eval, args.eval_days, args.step, weather_start=start_ident,
                                  apply_all=lumped)
    print(f"  energy={kpi_mpc['energy_kwh']:.1f} kWh cost={kpi_mpc['cost_eur']:.2f} EUR "
          f"kh_under={kpi_mpc['kh_under']:.2f} kh_over={kpi_mpc['kh_over']:.2f}")

    out = {"testcase": args.testcase, "scenario": {"name": args.scenario, "tags": sc.get("tags", [])},
           "start_day": args.start_day,
           "ident_days": args.ident_days, "eval_days": args.eval_days, "step_s": args.step,
           "fit": fit_block(sc, p_fit, gate_info, tau_est, tau_mass_h_fit, args.fit_candidate),
           "baseline": kpi_base, "mpc": kpi_mpc, "ok": True,
           "delta_energy_pct": 100 * (kpi_mpc["energy_kwh"] - kpi_base["energy_kwh"]) / kpi_base["energy_kwh"],
           "delta_cost_pct": 100 * (kpi_mpc["cost_eur"] - kpi_base["cost_eur"]) / kpi_base["cost_eur"],
           "logs": {"baseline": log_base, "mpc": log_mpc}}
    gate_result = None
    if args.gate:
        gate_result = benchmark_gate(args.testcase, out["delta_cost_pct"], out["delta_energy_pct"],
                                     kpi_base, kpi_mpc)
        out["gate"] = gate_result
        out["ok"] = gate_result["passed"] is not False
    with open(args.out, "w") as f:
        json.dump(_json_safe(out), f, allow_nan=False)
    print(f"\nenergy {kpi_base['energy_kwh']:.1f} -> {kpi_mpc['energy_kwh']:.1f} kWh "
          f"({out['delta_energy_pct']:+.1f} %), cost {kpi_base['cost_eur']:.2f} -> "
          f"{kpi_mpc['cost_eur']:.2f} EUR ({out['delta_cost_pct']:+.1f} %)")
    print(f"comfort Kh under: {kpi_base['kh_under']:.2f} -> {kpi_mpc['kh_under']:.2f}, "
          f"over: {kpi_base['kh_over']:.2f} -> {kpi_mpc['kh_over']:.2f}")
    print(f"results written to {args.out}")
    if gate_result is not None:
        if gate_result["passed"] is None:
            print(f"GATE {args.testcase}: no gate limit configured, skip")
        else:
            for name, ax in gate_result["axes"].items():
                verdict = "PASS" if ax["passed"] else "FAIL"
                if name in ("cost", "energy"):
                    print(f"GATE {args.testcase} {name}: delta {ax['delta_pct']:+.1f}% vs limit "
                          f"{ax['limit_pct']:+.1f}% -> {verdict}")
                else:
                    print(f"GATE {args.testcase} {name}: {ax['mpc']:.2f} vs base {ax['base']:.2f} Kh "
                          f"(limit {ax['limit']:.2f}) -> {verdict}")
            print(f"GATE {'PASS' if gate_result['passed'] else 'FAIL'} {args.testcase}")
            if not gate_result["passed"]:
                sys.exit(1)


if __name__ == "__main__":
    main()
