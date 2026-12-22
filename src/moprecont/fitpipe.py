"""Nightly model fit of the HACS integration (port of AppDaemon MPCEngine.fit_model / _fit_apply).

Fit on all but the last 2 days, validate on those 2 days, keep the better model:

1. fan curve (ventilation m³/h against the fan percentage) and the master-thermostat release curve
   (probability it releases the heat pump against setpoint minus its own temperature);
2. heat pump: stooklijn (outlet against supply setpoint and outdoor temperature), COP efficiency,
   maximum output and emitter capacities, when the heat pump's thermal output and its internals
   (outlet, compressor) are measured;
3. where each thermostat really holds the temperature (th_offset), the window sun per PV watt
   (sol_ratio, per hour of the day);
4. the measured space-heating heat split over the zones, the building fit, the emitters calibrated
   in closed loop, and a refit with the new heat split;
5. accept or reject: open-loop and closed-loop validation RMSE of the new model against the
   current one; after three rejections in a row the bar comes down.

Pure python + numpy: the engine runs ``run`` in an executor and applies the result on the loop
(``apply``), so the model swaps between two cycles.
"""
import math
import time

import numpy as np

N_VAL = 2 * 96                  # validation window: the last 2 days


def fit_fan_curve(data):
    """Mechanical ventilation (m³/h) against the fan percentage: Qv = a + b·pct (least squares)."""
    if "fan" not in data or "Qv_raw" not in data:
        return None
    x, y = data["fan"], data["Qv_raw"]
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    if ok.sum() < 50 or np.ptp(x[ok]) < 15:
        return {"skipped": f"te weinig spreiding in de ventilatorstand ({int(ok.sum())} kwartieren)"}
    A = np.column_stack([np.ones(ok.sum()), x[ok]])
    a, b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    r2 = 1 - np.sum((A @ [a, b] - y[ok]) ** 2) / max(np.sum((y[ok] - y[ok].mean()) ** 2), 1e-9)
    if b <= 0.2:
        return {"skipped": f"onaannemelijke helling {b:.2f} m³/h per %"}
    if a < 0.0:
        return {"skipped": f"negatieve kant {a:.1f} m³/h (fan uit zou zuigen)"}
    if r2 < 0.3:
        return {"skipped": f"curve verklaart bijna niks (r² {r2:.2f}), standaardcurve gehouden"}
    return {"a": round(float(a), 1), "b": round(float(b), 3), "r2": round(float(r2), 3), "n": int(ok.sum())}


def _split_rows(data, indices):
    n = len(data["T_o"])
    indices = np.asarray(indices, int)
    out = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == n:
            out[key] = value[indices]
        elif isinstance(value, (list, tuple)) and len(value) == n:
            out[key] = np.asarray(value)[indices]
        else:
            # Metadata (caps, source names, topology, ...) is not a time series.
            out[key] = value
    return out


def _append_state_only(part, final_tz):
    if not len(part.get("T_o", [])):
        return part
    n = len(part["T_o"])
    for key, value in list(part.items()):
        if not isinstance(value, np.ndarray) or value.ndim == 0 or value.shape[0] != n:
            continue
        if np.issubdtype(value.dtype, np.number) or np.issubdtype(value.dtype, np.bool_):
            row = np.full((1,) + value.shape[1:], np.nan,
                          dtype=np.result_type(value.dtype, float))
        else:
            row = np.array([None], dtype=object).reshape((1,) + value.shape[1:])
        part[key] = np.concatenate([value, row], axis=0)
    if "Tz" in part:
        part["Tz"][-1] = final_tz
    if "Tz_end" in part:
        part["Tz_end"][-1] = final_tz
    return part


def _split(data):
    """Disjoint transition train/validation slices.

    Row k contains the interval action and heat for transition k -> k+1.  The
    training slice stops before the first validation row; no boundary interval
    is duplicated.  When an explicit end-state channel exists, validation gets
    one state-only final row so its last measured target remains scoreable.
    """
    n = len(data["T_o"])
    val_start = max(0, n - N_VAL)
    train = _split_rows(data, range(0, val_start))
    val = _split_rows(data, range(val_start, n))
    if "Tz_end" in data and len(val["T_o"]):
        _append_state_only(val, np.asarray(data["Tz_end"][-1]))
    return train, val


def _training_caps(caps, train):
    """Narrow configured capabilities using training-only measurement coverage."""
    out = dict(caps or {})
    channels = {"hp_thermal": "Qhp", "hp_electric": "Pel",
                "hp_internal": "Tw_meas", "supply_control": "sup_sp"}
    for capability, channel in channels.items():
        if capability not in out:
            continue
        values = np.asarray(train.get(channel, []), float)
        covered = bool(values.size and np.isfinite(values).mean() >= 0.5
                       and np.nanmax(np.abs(np.where(np.isfinite(values), values, 0.0))) > 0.0)
        out[capability] = bool(out[capability] and covered)
    return out


def run(mc, data, p_old, plant_old, caps, cfg, state, reason="nacht", now=None):
    """Fit a new model and decide whether it replaces the current one.

    Args:
        mc: configured core module.
        data: fitdata.build output (8 days).
        p_old, plant_old: the current model.
        caps: fitdata.caps(cfg).
        cfg: effective config (h_reference).
        state: {"fitted": bool (a fitted model exists), "mismatch": rejections in a row}.

    Returns:
        dict: ok, error, accepted, p_new, plant, pinfo, sc_new, sc_train, th, gate, fan_fit, rec.
    """
    t0 = time.time() if now is None else now
    out = {"ok": False, "t": int(t0), "reason": reason}
    if len(data["T_o"]) < N_VAL + 2 * 96:
        out["error"] = "te weinig historie (minder dan 4 dagen)"
        return out
    # Split before *any* fitted quantity is computed.  Validation-only fan,
    # master-thermostat, solar, cap or heat data must not change a deployed
    # parameter through an earlier preprocessing step.
    train, val = _split(data)
    val_measured_qrad = val.get("Qrad")
    try:
        out["fan_fit"] = fit_fan_curve(train)
    except Exception as err:
        out["fan_fit"] = {"skipped": repr(err)}
    out["gate"] = None
    if "master_on" in train and np.isfinite(train["master_on"]).any():
        try:
            gate = mc.gating_curve(train["master_sp"] - train["master_T"], train["master_on"])
            if gate:
                gate["t"] = int(t0)
                out["gate"] = gate
        except Exception:
            pass
    # without any heat input the building fit would explain the house without heating: refuse
    if float(np.nansum(np.nan_to_num(train["Qhp"]))) < 1000.0 * 4:      # < 1 kWh in the whole window
        out["error"] = "geen warmte-invoer in de historie (warmtepompvermogen / ventielstanden leeg)"
        return out
    caps = _training_caps(caps, train)
    try:
        if caps.get("hp_thermal") and caps.get("hp_internal"):
            plant, pinfo = mc.fit_plant(train, plant_old)
        else:
            plant = dict(plant_old)
            pinfo = {"skipped": "geen thermisch warmtepompvermogen en/of aanvoer-/compressordata"}
        pinfo["heat_source"] = train.get("heat_source")
        th, th_n = mc.thermostat_offsets(train)
        plant["th_offset"] = [round(v, 2) if v is not None else mc.THERMOSTAT_OFFSET for v in th]
        pinfo["th_offset_n"] = th_n
        if train.get("S_proxy"):
            # sun input is the PV signal itself: ratio 1 by construction, the rooms' g carry the scale
            plant["sol_ratio"], plant["sol_ratio_h"] = 1.0, None
            pinfo["sol_ratio"] = {"skipped": "geen raamwinstsensor: zon via het PV-signaal, per kamer geleerd (g)"}
        elif train.get("solcast") is not None:
            sfit = mc.fit_solar_ratio(train["grid"], train["S"], train["solcast"])
            if sfit:
                plant["sol_ratio"], plant["sol_ratio_h"] = sfit["ratio"], sfit["hourly"]
                pinfo["sol_ratio"] = sfit
        for part in (train, val):
            part["Qrad"] = mc.measured_emitter_heat(plant, part)
        href = (cfg or {}).get("h_reference")
        h_target = float(href) - mc.RHO_C * float(np.nanmean(train["Qv"])) if href else None
        # lumped time constant from the night cooldowns in the history; the total mass is then
        # anchored to tau*H in the fit instead of relying on the flat Cm prior alone
        tau_est = mc.estimate_tau(train["Tz"], train["T_o"], train.get("Qhp"))
        h_eff = h_target if h_target else mc.model_h(p_old)
        cm_target = tau_est["tau_s"] * h_eff if tau_est else None
        pinfo["tau_est"] = None if tau_est is None else {"tau_h": round(tau_est["tau_h"], 1),
                                                          "n": tau_est["n"]}
        pinfo["cm_target"] = None if cm_target is None else round(float(cm_target), -5)
        p_new, sc_train = mc.fit_building(train, p_init=p_old, h_target=h_target, cm_target=cm_target)
        plant, cinfo = mc.calibrate_emitters(p_new, plant, train)
        pinfo.update(cinfo)
        if "UA" in cinfo:
            for part in (train, val):
                part["Qrad"] = mc.measured_emitter_heat(plant, part)
            p_new, sc_train = mc.fit_building(train, p_init=p_new, h_target=h_target, cm_target=cm_target, iters=10)
        if sc_train.get("unc"):
            pinfo["unc"] = sc_train["unc"]
        pinfo["h_model"] = round(mc.model_h(p_new), 1)
        pinfo["h_target"] = None if h_target is None else round(h_target, 1)
        if out["fan_fit"] is not None:
            pinfo["fan_curve"] = out["fan_fit"]
        if train.get("internal"):
            pinfo["internal_gains"] = train["internal"]
    except Exception as err:
        out["error"] = str(err) or repr(err)
        return out
    fitted = bool(state.get("fitted"))
    # New and old models are scored against exactly the same held-out targets.
    # Prefer a supplied measured Qrad; otherwise use the prior plant once as a
    # fixed reference allocation, never a different candidate-dependent target
    # for each score.
    if val_measured_qrad is not None and np.isfinite(np.asarray(val_measured_qrad, float)).any():
        fixed_qrad = val_measured_qrad
    else:
        fixed_qrad = mc.measured_emitter_heat(plant_old, val)
    fixed_qrad = np.asarray(fixed_qrad, float)
    if fixed_qrad.ndim > 0 and fixed_qrad.shape[0] != len(val["T_o"]):
        row = np.full((1,) + fixed_qrad.shape[1:], np.nan)
        fixed_qrad = np.concatenate([fixed_qrad, row], axis=0)
    val_target = dict(val, Qrad=fixed_qrad)
    sc_new = mc.score(p_new, val_target, L=96)
    sc_old = mc.score(p_old, val_target, L=96) if fitted else {"rmse_all": float("inf")}
    new, old = sc_new.get("rmse_all", float("inf")), sc_old.get("rmse_all", float("inf"))
    vstarts = mc.make_segments(len(val_target["T_o"]) - 1, 96, 24,
                               ~np.isnan(val_target["Tz"][:, :mc.NC]).any(axis=1))
    # Keep the production fitpipe's established emulated-thermostat metric and
    # thresholds unchanged.  The bench opts into the Kalman one-step score
    # explicitly; silently changing this caller would recalibrate production
    # acceptance decisions without validating the new thresholds.
    cl_new = mc.closed_loop_score_sim(p_new, plant, val_target, vstarts) if len(vstarts) else float("nan")
    cl_old = (mc.closed_loop_score_sim(p_old, plant_old, val_target, vstarts)
              if len(vstarts) and fitted else float("inf"))
    sc_new["rmse_closed_loop"] = round(cl_new, 3) if math.isfinite(cl_new) else None
    pinfo["cl_val_new"] = sc_new["rmse_closed_loop"]
    pinfo["cl_val_old"] = round(cl_old, 3) if math.isfinite(cl_old) else None
    # a new model has to be clearly better (a 2-day validation has a few % noise): >= 5 % open loop, or
    # >= 10 % closed loop while open loop is at most 10 % worse; after 3 rejections 2 % / 5 %
    thr = (0.95, 0.9) if int(state.get("mismatch") or 0) < 3 else (0.98, 0.95)
    accepted = bool(math.isfinite(new) and (
        new < thr[0] * old or not fitted
        or (math.isfinite(cl_new) and cl_new < thr[1] * cl_old and new < 1.1 * old)))
    rec = {"t": int(t0), "reason": reason, "accepted": accepted,
           "val_new": round(new, 3) if math.isfinite(new) else None,
           "val_old": round(old, 3) if math.isfinite(old) else None,
           "seconds": round(time.time() - t0, 1) if now is None else None, "thr": round(thr[0], 3)}
    out.update({"ok": True, "accepted": accepted, "p_new": p_new, "plant": plant, "pinfo": pinfo,
                "sc_new": sc_new, "sc_train": sc_train, "th": th, "rec": rec,
                "new": new, "old": old, "cl_new": cl_new, "cl_old": cl_old})
    return out


def kept_on_reject(plant_cur, plant_new, th, nc, default):
    """Direct measurements the building validation does not judge, kept when the model is rejected:
    the thermostat offsets (where measured) and the sun-per-PV profile."""
    plant = dict(plant_cur)
    cur = list(plant.get("th_offset") or [default] * nc)
    cur += [default] * (nc - len(cur))
    plant["th_offset"] = [round(v, 2) if v is not None else cur[z] for z, v in enumerate(th[:nc])]
    for k in ("sol_ratio", "sol_ratio_h"):
        if k in plant_new:
            plant[k] = plant_new[k]
    return plant


def message(res):
    """Event text for a fit attempt (AppDaemon wording)."""
    reason = res.get("reason")
    if not res.get("ok"):
        return f"Refit ({reason}) mislukt: {res.get('error')}"
    new, old = res["new"], res["old"]
    if res["accepted"]:
        was = f" (was {old:.2f} K)" if math.isfinite(old) else " (eerste fit)"
        return f"Model refit ({reason}) overgenomen: validatie-RMSE {new:.2f} K{was}"
    gain = (1 - new / old) * 100 if math.isfinite(old) and old > 0 else 0.0
    cl_new, cl_old = res["cl_new"], res["cl_old"]
    cl_txt = (f"; gesloten lus {cl_new:.3f} tegen {cl_old:.3f} K"
              if math.isfinite(cl_new) and math.isfinite(cl_old) else "")
    need = round((1 - res["rec"].get("thr", 0.95)) * 100)
    return (f"Model refit ({reason}) niet overgenomen: validatie {new:.2f} K tegen huidig {old:.2f} K "
            f"({gain:+.1f} % beter, minstens {need} % nodig in de open lus{cl_txt}). "
            "Thermostaat-offsets en zonverhouding zijn wel bijgewerkt.")


def plant_to_json(plant):
    """Plant dict -> JSON-safe dict (floats / lists of floats)."""
    out = {}
    for k, v in (plant or {}).items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        elif isinstance(v, np.ndarray):
            v = [float(x) for x in v]
        elif isinstance(v, (list, tuple)):
            v = [x.item() if isinstance(x, (np.floating, np.integer)) else x for x in v]
        if isinstance(v, dict):
            out[k] = plant_to_json(v)
        elif isinstance(v, (int, float, str, list, bool)) or v is None:
            out[k] = v
    return out


def plant_from_json(d, default, nc):
    """Stored plant -> plant dict on top of the defaults; None when it does not fit the house
    (emitter list of another length after a change of the room description)."""
    if not d:
        return None
    topology = d.get("water_topology")
    storage_keys = ("storage_c", "storage_T0", "storage_ua", "storage_off_ua", "emitter_q0")
    if topology and (not isinstance(topology, dict)
                     or not topology.get("supported_single_tank", True)) \
            and any(key in d for key in storage_keys):
        return None
    if "storage_c" in d:
        try:
            capacity = float(d["storage_c"])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(capacity) or capacity < 0.0:
            return None
    ua = d.get("UA")
    if ua is not None and len(ua) != nc:
        return None
    up = d.get("UA_p")
    if up is not None and len(up) != len(default.get("UA_p") or []):
        d = {k: v for k, v in d.items() if k != "UA_p"}           # rooms changed: back to the priors
    th = d.get("th_offset")
    if th is not None and len(th) != nc:
        d = {k: v for k, v in d.items() if k != "th_offset"}
    plant = dict(default)
    plant.update(d)
    return plant
