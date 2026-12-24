"""Benchmark moprecont against a BOPTEST test case (no Docker; FMU via fmpy).

Phases:
  1. identification: the FMU is excited (setpoint/supply variations, like the learning mode)
     and moprecont's grey-box model is fitted on the recorded data with fit_building();
  2. evaluation over a cold week: (a) the BOPTEST baseline controller (no overrides),
     (b) moprecont in a receding-horizon loop (bench/boptest_mpc.py), replanning every quarter
     like HeatMind does.

Weather, internal gains and comfort bands come from the files in the FMU (a perfect forecast, as the
BOPTEST framework provides). KPIs (energy, cost, comfort degree-hours) are measured on the FMU in the
same way for both controllers (bench/boptest_env.py). Usage:

    python -m bench.run_boptest --testcase twozone_apartment_hydronic \
        --start-day 350 --ident-days 3 --eval-days 7 --out /tmp/boptest_results.json

The official BOPTEST test, exactly as the framework defines it (its two weeks, a week under the case's own
control before that, its electricity, gas and heat prices and its scores):

    python -m bench.run_boptest --testcase twozone_apartment_hydronic --period peak_heat_day --prices dynamic

Requires: pip install "moprecont[bench]" and libgfortran.so.4 (see bench/boptest_env.py).
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import boptest_mpc as bm  # noqa: E402
from bench.boptest_data import OFFICIAL_EVAL_DAYS, OFFICIAL_IDENT_DAYS, PRICES, Resources  # noqa: E402
from bench.boptest_env import WARMUP_S, BoptestEnv, ensure_fmu, ensure_spawn  # noqa: E402
import moprecont.core.mpc_core as mc  # noqa: E402

DAY = 86400.0

# CI gate (--gate): the MPC is judged on three axes against the case's own baseline controller in the
# same run, each a hard limit:
#   cost     delta_cost_pct <= the limit per case below. Every case must beat its baseline, except
#            bestest_hydronic, whose own control saves by staying cold: some regression is allowed;
#   energy   delta_energy_pct <= GATE_MAX_DELTA_ENERGY_PCT: load shifting may cost some energy, but
#            not structurally;
#   comfort  kh_under and kh_over (official BOPTEST bands) <= the baseline + 25 % + 2 Kh, because a
#            cost-only gate rewards underheating (issue #55).
# The energy and comfort limits follow from the baseline, so nothing is calibrated per case.
GATE_MAX_DELTA_COST_PCT = {
    "bestest_hydronic_heat_pump": 0.0,
    "twozone_apartment_hydronic": 0.0,
    "multizone_residential_hydronic": 0.0,
    "bestest_air": 0.0,
    "bestest_hydronic": 5.0,
    "singlezone_commercial_hydronic": 0.0,
    "multizone_office_simple_hydronic": 0.0,
    "multizone_office_simple_air": 0.0,
    "multizone_office_complex_air": 0.0,
}
GATE_MAX_DELTA_ENERGY_PCT = 10.0
GATE_COMFORT_REL_MARGIN = 0.25
GATE_COMFORT_ABS_MARGIN_KH = 2.0


def change_pct(value, base):
    """Change against the baseline in %; NaN when the baseline used nothing (a window of a few hours)."""
    return 100.0 * (value - base) / base if base > 1e-3 else float("nan")


def benchmark_gate(testcase, delta_cost_pct, delta_energy_pct, kpi_base, kpi_mpc):
    """Three-axis gate. "passed" is True only when every axis passes and None when the case has no
    limits; a non-finite value fails its axis."""
    limit_cost = GATE_MAX_DELTA_COST_PCT.get(testcase)
    if limit_cost is None:
        return {"axes": {}, "passed": None, "limit_delta_cost_pct": None}

    def axis(value, limit, **extra):
        return {**extra, "limit": limit, "passed": bool(math.isfinite(value) and value <= limit)}

    axes = {"cost": axis(delta_cost_pct, limit_cost, delta_pct=delta_cost_pct),
            "energy": axis(delta_energy_pct, GATE_MAX_DELTA_ENERGY_PCT, delta_pct=delta_energy_pct)}
    for key in ("kh_under", "kh_over"):
        base, mpc = float(kpi_base[key]), float(kpi_mpc[key])
        limit = base * (1.0 + GATE_COMFORT_REL_MARGIN) + GATE_COMFORT_ABS_MARGIN_KH
        axes[key] = axis(mpc, limit, base=base, mpc=mpc)
    return {"axes": axes, "passed": all(a["passed"] for a in axes.values()), "limit_delta_cost_pct": limit_cost}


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
    With a measured cooldown (tau_s) only the fit anchored to it can be accepted, because that is the only one
    HeatMind makes at night; the free fit is scored beside it for the diagnosis.
    Returns (p, info). force: None/"auto" keeps the gate selection (default);
    a candidate name ("no_anchor"/"cm_target") or "prior" overrides which model is returned, while
    the gate still scores every candidate (info stays complete)."""
    n_val = int(val_days * 96)
    train = {k: (v[:-n_val] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    # judged on the held-out stretch, with everything before it as a run-up for the mass temperature
    first = len(d["T_o"]) - n_val - 1
    valid = ~np.isnan(d["Tz"][first:, :mc.NC]).any(axis=1) & ~np.isnan(d["sp"][first:]).any(axis=1)
    vstarts = mc.make_segments(n_val, 48, 24, valid) + first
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
        prior = {"rmse_all": mc.score(p0, d, vstarts, L=L_VAL)["rmse_all"],
                 "cl": mc.closed_loop_score(p0, plant, d, vstarts, L=L_VAL)}
    best, best_plant, info = p0, plant, {"accepted": "prior", "prior": prior}
    made = {}                                   # name -> (p, plant, mass target) of every candidate that fitted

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
        made[name] = (p_c, plant_c, ct)
        eligible = name == "cm_target" or not tau_s
        if not len(vstarts):
            info.setdefault(name, {}).update({"rmse_train": sc["rmse_all"], "no_val": True,
                                              **_diag(p_c, ct)})
            if best is p0 and eligible:
                best, best_plant, info["accepted"] = p_c, plant_c, name
            continue
        s_new = mc.score(p_c, d, vstarts, L=L_VAL)["rmse_all"]
        cl_new = mc.closed_loop_score(p_c, plant_c, d, vstarts, L=L_VAL)
        # update (not overwrite) so the emitter-calibration "ua" recorded above survives
        info.setdefault(name, {}).update({"rmse_train": sc["rmse_all"], "rmse_val": round(s_new, 3),
                                          "cl_val": round(cl_new, 3), "unc": sc.get("unc"),
                                          **_diag(p_c, ct)})
        # accept like fitpipe: open-loop clearly better, or closed-loop clearly better with open loop not much worse
        better = s_new < 0.95 * prior["rmse_all"] or (cl_new < 0.9 * prior["cl"] and s_new < 1.2 * prior["rmse_all"])
        if better and eligible:
            best, best_plant, info["accepted"] = p_c, plant_c, name
    if force and force != "auto":
        # --fit-candidate: overrule the gate's selection (the gate still scored every candidate)
        if force == "prior":
            best, best_plant, info["accepted"] = p0, plant, "prior"
            info["forced"] = "prior"
        elif force in made:
            best, best_plant, _ct = made[force]
            info["accepted"] = force
            info["forced"] = force
        else:
            info["forced"] = f"{force} unavailable; auto selection kept"
    if info["accepted"] != "prior":
        # the choice is made; now learn from everything that was measured, the held-out day included
        try:
            best, sc = mc.fit_building(d, p_init=best, iters=iters, L=96, stride=12,
                                       cm_target=made[info["accepted"]][2])
            info[info["accepted"]].update({"rmse_all_data": round(sc["rmse_all"], 3), "unc": sc.get("unc")})
        except ValueError:                      # less than a day and a half of data: keep the accepted fit
            pass
    info["prior"] = {k: round(v, 3) for k, v in prior.items()}
    return best, best_plant, info


def learn(d, spec, no_fit=False, force=None):
    """Everything the MPC knows about the house, from the identification data: the heating system and the
    building model. Returns (p, plant, plant_info, score, gate_info, tau_est)."""
    p0, plant = bm.build_house(spec, bm.heat_balance(d))
    plant, plant_info = bm.fit_plant(d, plant, spec)
    if no_fit:
        return p0, plant, plant_info, {"rmse_all": None, "unc": {}, "note": "prior model (no fit)"}, None, None
    tau_est = mc.estimate_tau(d["Tz"], d["T_o"], d.get("Qsrc"))
    p, _plant, gate_info = fit_with_gate(d, p0, plant, tau_s=(tau_est or {}).get("tau_s"), iters=20, force=force)
    acc = gate_info.get(gate_info["accepted"], {})
    sc = {"rmse_all": acc.get("rmse_val", acc.get("rmse_train")), "unc": acc.get("unc") or {}, "gate": gate_info}
    return p, plant, plant_info, sc, gate_info, tau_est


def run_baseline(env, start, days, warmup_s=0.0):
    """The case's own controller: no overrides. Returns (kpis, log)."""
    env.reset(start_time=start, period_s=days * DAY, warmup_s=warmup_s)
    log, done = [], False
    while not done:
        obs, _, done, _, _ = env.step(None)
        log.append(bm.log_row(obs))
    env.close()
    return env.kpis(), log


def _simulate(job, testcase, step, prices, start, days, warmup_s):
    """One run of the simulator; a module-level function so that the runs can go side by side."""
    env = BoptestEnv(testcase, step_s=step, **prices)
    if job == "identify":
        return bm.identify(env, start, days)
    if job == "watch":
        return bm.usual_shortage(env, start)
    return run_baseline(env, start, days, warmup_s)




def official_window(days, period):
    """(start of the identification, of the test) in days for an official period: BOPTEST tests the two weeks
    around the day it names. The week before is learned from in a simulation of its own; the test itself
    starts from a week under the case's own control, as BOPTEST does for every controller."""
    test = float(days[period]) - OFFICIAL_EVAL_DAYS / 2
    return test - OFFICIAL_IDENT_DAYS, test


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
    ap.add_argument("--period", default=None,
                    help="official BOPTEST test period of the case, e.g. peak_heat_day or typical_heat_day; sets the "
                         "window (7 days before, 14 days test) and replaces --scenario")
    ap.add_argument("--prices", default="dynamic", choices=sorted(PRICES), help="official price scenario, with --period")
    ap.add_argument("--start-day", type=float, default=None)
    ap.add_argument("--ident-days", type=float, default=None)
    ap.add_argument("--eval-days", type=float, default=None)
    ap.add_argument("--step", type=float, default=900.0,
                    help="control step in s, a multiple of 900; HeatMind replans every quarter")
    ap.add_argument("--no-fit", action="store_true",
                    help="run the MPC on the prior building model (the heating system is still measured)")
    ap.add_argument("--lumped-fit", action="store_true",
                    help="obsolete and ignored: every case now has measured heat per room")
    ap.add_argument("--fit-candidate", default="auto",
                    choices=["auto", "no_anchor", "cm_target", "prior"],
                    help="which fitted model the MPC eval runs on: auto = the gate's selection "
                         "(default; CI behaviour unchanged), or force one candidate / the prior model")
    ap.add_argument("--out", default="/tmp/boptest_results.json")
    ap.add_argument("--gate", action="store_true",
                    help="fast CI gate: short identification/eval and a pass/fail check on cost, energy "
                         "and comfort against the baseline (exit 1 on failure)")
    args = ap.parse_args()
    if args.list_scenarios:
        for n in list_scenarios(tag=args.tag):
            sc = get_scenario(n)
            print(f"{n:28s} tags={','.join(sc.get('tags', [])):30s} start_day={sc.get('start_day')} "
                  f"ident={sc.get('ident_days')} eval={sc.get('eval_days')} price={sc.get('price')}")
        return
    folder = ensure_fmu(args.testcase)      # once, before three processes ask for it
    ensure_spawn(args.testcase)
    if args.period:
        days = Resources(folder).days
        if args.period not in days:
            ap.error(f"{args.testcase} has the official periods {', '.join(days)}")
        args.scenario = f"boptest_{args.period}_{args.prices}"
        first, test = official_window(days, args.period)
        scenario = {"tags": ["boptest", args.prices, args.period.split("_")[0]], "start_day": first,
                    "ident_days": OFFICIAL_IDENT_DAYS, "eval_days": OFFICIAL_EVAL_DAYS}
        prices, warmup = {"price_scenario": args.prices}, WARMUP_S
    else:
        scenario = get_scenario(args.scenario)
        prices, warmup = {"price_profile": price_profile(scenario)}, 0.0      # 24 h EUR/kWh
    # scenario provides defaults; explicit CLI flags still win
    if args.start_day is None:
        args.start_day = float(scenario.get("start_day", 350.0))
    if args.ident_days is None:
        args.ident_days = float(scenario.get("ident_days", 3.0))
    if args.eval_days is None:
        args.eval_days = float(scenario.get("eval_days", 7.0))
    print(f"scenario {args.scenario} tags={scenario.get('tags', [])}")
    if args.gate:
        # fast settings for CI: enough to see the controller's behaviour, not the full week
        args.ident_days = min(args.ident_days, 2.5)   # >= 3 fit segments of 24 h
        args.eval_days = min(args.eval_days, 3.0)
        if args.testcase == "bestest_air":
            args.start_day = 340.0

    start, start_eval = args.start_day * DAY, (args.start_day + args.ident_days) * DAY
    print("simulating: existing control before the take-over, identification, baseline ...", flush=True)
    # in an official test the existing control runs until the test starts, so that is when it is watched
    jobs = {"watch": (bm.DT, start_eval if args.period else start, 0.0), "identify": (bm.DT, start, args.ident_days),
            "baseline": (args.step, start_eval, args.eval_days)}
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
        runs = {job: pool.submit(_simulate, job, args.testcase, step, prices, t0, days, warmup)
                for job, (step, t0, days) in jobs.items()}
        usual, d, (kpi_base, log_base) = (runs[job].result() for job in jobs)

    env = BoptestEnv(args.testcase, step_s=args.step, **prices)
    p_fit, plant, plant_info, sc, gate_info, tau_est = learn(d, env.spec, args.no_fit, args.fit_candidate)
    tau_mass_h_fit = round(float(mc.mass_tau_h(p_fit)), 1)
    print(f"  heating system: {plant_info}")
    if gate_info:
        acc = gate_info.get(gate_info["accepted"], {})
        print(f"  accepted={gate_info['accepted']} rmse_val={acc.get('rmse_val')} cl_val={acc.get('cl_val')} "
              f"prior_val={gate_info['prior']} H={mc.model_h(p_fit):.0f} W/K tau={tau_mass_h_fit:.0f} h")
    print(f"moprecont MPC, {args.eval_days:.0f} days (receding horizon, step {args.step:.0f}s) ...", flush=True)
    kpi_mpc, log_mpc, plan_s = bm.run_mpc(env, p_fit, plant, plant_info.get("eta", 1.0), start_eval,
                                          args.eval_days, args.step, usual, warmup_s=warmup,
                                          progress=lambda done: print(f"  MPC day {done + 1} of {math.ceil(args.eval_days)}", flush=True))

    out = {"testcase": args.testcase, "scenario": {"name": args.scenario, "tags": scenario.get("tags", [])},
           "start_day": args.start_day,
           "ident_days": args.ident_days, "eval_days": args.eval_days, "step_s": args.step,
           "fit": fit_block(sc, p_fit, gate_info, tau_est, tau_mass_h_fit, args.fit_candidate),
           "plant": plant_info, "plan_s": round(plan_s, 3),
           "baseline": kpi_base, "mpc": kpi_mpc, "ok": True,
           "delta_energy_pct": change_pct(kpi_mpc["energy_kwh"], kpi_base["energy_kwh"]),
           "delta_cost_pct": change_pct(kpi_mpc["cost_eur"], kpi_base["cost_eur"]),
           "logs": {"baseline": log_base, "mpc": log_mpc}}
    gate_result = None
    if args.gate:
        gate_result = benchmark_gate(args.testcase, out["delta_cost_pct"], out["delta_energy_pct"], kpi_base, kpi_mpc)
        passed = gate_result["passed"]
        out["gate"] = gate_result
        out["ok"] = passed is not False
    with open(args.out, "w") as f:
        json.dump(_json_safe(out), f, allow_nan=False)
    print(f"\nenergy {kpi_base['energy_kwh']:.1f} -> {kpi_mpc['energy_kwh']:.1f} kWh "
          f"({out['delta_energy_pct']:+.1f} %), cost {kpi_base['cost_eur']:.2f} -> "
          f"{kpi_mpc['cost_eur']:.2f} EUR ({out['delta_cost_pct']:+.1f} %)")
    print(f"comfort Kh under: {kpi_base['kh_under']:.2f} -> {kpi_mpc['kh_under']:.2f}, "
          f"over: {kpi_base['kh_over']:.2f} -> {kpi_mpc['kh_over']:.2f}")
    print("official scores: " + ", ".join(f"{k} {kpi_base[k]:.4g} -> {kpi_mpc[k]:.4g}" for k in
                                          ("cost_tot", "ener_tot", "tdis_tot", "idis_tot", "pele_tot", "pheat_tot")))
    for who, kpi in (("baseline", kpi_base), ("mpc", kpi_mpc)):
        if kpi["solver_restarts"]:
            print(f"the simulator broke down during the {who} run and was repeated stricter "
                  f"({kpi['solver_restarts']:.0f} times)")
    print(f"results written to {args.out}")
    if gate_result is not None:
        for name, a in gate_result["axes"].items():
            value = a.get("delta_pct", a.get("mpc"))
            print(f"  {'ok  ' if a['passed'] else 'FAIL'} {name:9s} {value:+8.2f}  limit {a['limit']:+.2f}")
        if gate_result["passed"] is None:
            print(f"GATE {args.testcase}: no gate limits configured, skip")
        else:
            print(f"GATE {'PASS' if gate_result['passed'] else 'FAIL'} {args.testcase}")
        if gate_result["passed"] is False:
            sys.exit(1)


if __name__ == "__main__":
    main()
