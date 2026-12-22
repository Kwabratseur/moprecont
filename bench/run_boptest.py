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

from bench.boptest_env import (  # noqa: E402
    BoptestEnv, controlled_zone_ids, record_weather, runtime_manifest,
    zone_bindings,
)
from bench.boptest_kpi import DEFAULT_YEAR_S  # noqa: E402
import moprecont.core.mpc_core as mc  # noqa: E402
from moprecont import criteria as crit  # noqa: E402

DAY = 86400.0

# Twozone valve/pump recorder channels.  The mapping value is the observation
# key; the recorder stores start, end and interval-average versions of it.
_VALVE_REC_CHANNELS = {
    "valve_command": "valve_command",
    "valve_filter": "valve_filter_state",
    "valve_actual": "valve_actual",
    "valve_phi": "valve_phi",
    "valve_flow": "valve_flow",
    "valve_latch": "valve_latch",
    "pump_request": "pump_request",
    "pump_filter": "pump_filter_state",
    "pump_flow": "pump_flow",
}
_VALVE_REC_KEYS = tuple(
    name + suffix for name in _VALVE_REC_CHANNELS
    for suffix in ("_start", "_end", "")
)

# Multizone circulation-pump PI recorder channels (issue #55).  The mapping
# value is the observation key; the recorder stores start, end and
# interval-average versions under the dataset base name.  Note that the
# dataset names drop the ``pump_pi_`` prefix (``pump_integral_start``/``end``
# and ``pump_integral``, not ``pump_pi_integral_start``).
_PUMP_REC_CHANNELS = {
    "pump_integral": "pump_pi_integral",
    "pump_setpoint": "pump_setpoint",
    "pump_measurement": "pump_pi_measurement",
    "pump_output": "pump_pi_output",
    "pump_error": "pump_error",
    "pump_flow_actual": "pump_flow_actual",
    "pump_pi_input": "pump_pi_input",
}
_PUMP_REC_KEYS = tuple(
    name + suffix for name in _PUMP_REC_CHANNELS
    for suffix in ("_start", "_end", "")
)
# Constant pump-PI parameters/powers: interval mean only (start/end optional).
_PUMP_REC_MEAN_CHANNELS = (
    "pump_pi_k", "pump_pi_ti", "pump_pi_ni", "pump_pi_ymin", "pump_pi_ymax",
    "pump_pi_gain", "pump_nominal", "pump_pi_rise_time", "pump_power",
    "pump_pi_emission_power",
)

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


def _gate_kpi_view(kpi):
    """Select the versioned official comfort axes without changing gate math.

    The legacy schedule/active values remain in the result under explicit
    ``*_legacy`` names.  A missing official KPI is an error, never a silent
    fallback to the old measurement contract.
    """
    required = ("kh_under_boptest", "kh_over_boptest", "comfort_metric_version")
    missing = [key for key in required if key not in kpi]
    if missing:
        raise ValueError(f"official BOPTEST KPI fields are missing: {missing}")
    view = dict(kpi)
    view["kh_under_legacy"] = kpi.get("kh_under")
    view["kh_over_legacy"] = kpi.get("kh_over")
    view["kh_under"] = kpi["kh_under_boptest"]
    view["kh_over"] = kpi["kh_over_boptest"]
    return view


def build_house(n_zones, floor=False, emitter=None, area=25.0, year=1995, extra_zones=None,
                zone_ids=None):
    """Grey-box house with controlled zones plus optional passive rooms.

    ``zone_ids`` preserves the bench's declared controlled-zone identities so
    official KPI signals can be bound by name rather than by array position.
    The default remains the historical ``z0..zN`` naming for other callers.
    """
    ets = emitter or (["floor"] if floor else ["radiator"])
    if isinstance(area, (list, tuple, np.ndarray)):
        areas = [float(v) for v in area]
        if len(areas) != n_zones:
            raise ValueError(f"expected {n_zones} zone areas, got {len(areas)}")
    else:
        areas = [float(area)] * n_zones
    default_area = float(np.mean(areas)) if areas else 25.0
    ids = list(zone_ids) if zone_ids is not None else [f"z{i}" for i in range(n_zones)]
    if len(ids) != n_zones or len(set(ids)) != len(ids):
        raise ValueError("zone_ids must contain one unique ID per controlled zone")
    extra_ids = [str(z["id"]) for z in (extra_zones or [])]
    if set(ids).intersection(extra_ids):
        raise ValueError("controlled and passive zone IDs must be distinct")
    zones = []
    for i in range(n_zones):
        z = {"id": ids[i], "floor": 0 if i < (n_zones + 1) // 2 else 1,
             "envelope": 12.0, "emitter": 50.0, "internal": 1.0 / n_zones, "solar": 1.0 / n_zones,
             "emitter_types": ets, "oppervlak_m2": areas[i]}
        if i > 0:
            z["neighbours"] = [ids[i - 1]]
        zones.append(z)
    # Passive rooms follow all controlled zones, as required by mpc_core.
    for extra in (extra_zones or []):
        z = dict(extra)
        z.setdefault("oppervlak_m2", default_area)
        zones.append(z)
    mc.configure({"zones": zones, "attic": True, "floor_envelope": 4.0, "calibration": 1.0,
                  "construction_year": year})
    return mc.default_params(), dict(mc.DEFAULT_PLANT, q_max=12000.0)


def excitation_setpoint(k, step_s, n_zones, base=(20.0,), supply_pattern=None):
    """Block-wise setpoint/supply excitation for the identification phase (learning-mode style).

    Two of every four 6 h blocks that fall in daylight hours (10-16 h) run with the heat OFF: with
    the sun still on, the room's response isolates solar gain (g) from transmission losses (k_env),
    which a permanently-heating excitation cannot separate.
    """
    block = int((k * step_s) // (6 * 3600.0))
    hour = (k * step_s / 3600.0) % 24
    if block % 4 in (1, 2) and 10 <= hour < 16:
        return [12.0] * n_zones, 5.0
    shift = [0.0, 2.0, -1.5, 1.0][block % 4]
    if supply_pattern is not None:
        # Cover the low/off and high ends of the supply range as well as the
        # mid-range; a fit only on 33--43 C cannot extrapolate to the FMU off state.
        sup = supply_pattern[block % 4]
    else:
        sup = 38.0 + 5.0 * [1.0, -1.0, 0.5, -0.5][block % 4]
    sp = [base[min(i, len(base) - 1)] + shift for i in range(n_zones)]
    return sp, sup


def excitation_actuator(k, step_s, actuator_spec):
    """Generic on/off and partial-flow excitation for the identification blocks."""
    if not actuator_spec:
        return None
    block = int((k * step_s) // (6 * 3600.0))
    phase = (k * step_s) % (6 * 3600.0)
    if block % 4 == 3:
        # The last block contains both a settled high-supply on period and an
        # off period, so the water curve and the closed path are both observed.
        if phase >= 3 * 3600.0:
            return 0.0
        return 1.0 if actuator_spec["kind"] == "binary" else 0.5
    if actuator_spec["kind"] == "binary":
        return 1.0
    return [1.0, 0.5, 1.0, 0.5][block % 4]


def run_identification(env, weather, start_ident, days, step_s, n_zones, base, lumped=False,
                       cooldown_h=8.0, setpoint_fn=None, actuator_fn=None,
                       overwrite_fn=None, initial_overwrites=None, n_controlled=None,
                       causal=False):
    """Record the moprecont dataset on the 15-min grid.

    The default mode excites the plant and uses the last ``cooldown_h`` hours
    for the free-cooldown mass prior.  ``causal=True`` instead records the
    FMU's own baseline controller (``env.step(None)``) without setpoint,
    supply, actuator or external overwrites.  The resulting dataset is a
    causal reference trajectory, never an oracle identification trajectory.

    lumped=True: no per-zone heat output exists (e.g. multizone_residential) -> record the
    mean zone temperature and the total boiler/thermal power as a single-zone dataset.
    """
    if abs(float(step_s) - 900.0) > 1e-9:
        raise ValueError("the identification recorder uses a fixed 900 s model grid")
    n_controlled = n_zones if n_controlled is None else int(n_controlled)
    n = int(days * DAY / 900.0)
    if causal and initial_overwrites:
        raise ValueError("a causal baseline reference cannot start with external overwrites")
    env.reset(start_time=start_ident, period_s=days * DAY)
    active_overwrites = {} if causal else dict(initial_overwrites or {})
    if initial_overwrites and not causal:
        env._apply_overwrites(initial_overwrites)
    rec = {k: [] for k in ("time", "T_o", "Qv", "S", "I", "S_rad", "S_con", "I_rad", "I_con", "I_lat",
                            "Tz", "Tz_end", "Qrad", "Qsrc", "Qheat", "Qcool",
                            "Pheat", "Pcool", "sp", "sup_sp", "t_sup",
                            "Tw", "Tw_zone", "Tw_start", "Tw_end", "water_mass", "water_mass_start", "Psrc", "Pelec", "Qenergy", "dt_s",
                            "pi_integral_start", "pi_integral_end", "pi_output_start", "pi_output_end",
                            "pi_k", "pi_ti", "pi_ni", "pi_ymin", "pi_ymax",
                            "pi_offset", "pi_gain", "pi_t_min", "pi_t_max",
                            "coo_integral_start", "coo_integral_end", "coo_output_start", "coo_output_end",
                            "coo_k", "coo_ti", "coo_ni", "coo_ymin", "coo_ymax", "coo_offset", "coo_gain",
                            "coo_t_min", "coo_t_max", "coo_reverse", "coo_setpoint_start", "coo_setpoint_end",
                            "coo_measurement_start", "coo_measurement_end", "t_set_cool", "t_set_cool_raw",
                            "cooling_mode_start", "cooling_mode_end", "fan_control_start", "fan_control_end",
                            "supply_control_start", "supply_control_end",
                            "Tz_interval", "actuator", "actuator_start", "actuator_meas", "actuator_excited",
                            "overwrite_excited", "fan_filter_start", "fan_flow", "cooldown", "cooldown_valid")}
    for key in _VALVE_REC_KEYS:
        rec[key] = []
    for key in _PUMP_REC_KEYS + _PUMP_REC_MEAN_CHANNELS:
        rec[key] = []

    def rec_value(value):
        if value is None:
            return np.nan
        return np.array(value, copy=True)

    actuator_spec = env.spec.get("inputs", {}).get("actuator")
    original_actuator_spec = actuator_spec
    internal_fcu_control = bool(env.spec.get("internal_fcu_control", False))
    if original_actuator_spec is None:
        actuator_role = "none"
    elif original_actuator_spec.get("direct_source"):
        actuator_role = "source_command"
    elif original_actuator_spec.get("key") == "fan" or env.spec.get("fan_dynamics"):
        actuator_role = "fan_command"
    else:
        actuator_role = "pump_flow"
    if internal_fcu_control:
        actuator_policy = "internal_pi"
    elif original_actuator_spec is not None and not original_actuator_spec.get("override", True):
        actuator_policy = "supply_derived"
    elif original_actuator_spec is None:
        actuator_policy = "legacy_always_on"
    else:
        actuator_policy = "explicit_override"
    # A future measured actuator trajectory is only a valid validation input
    # when MPC can actually deploy that actuator.  Decide this before clearing
    # the identification actuator: clearing a non-override pump must not turn
    # its measured flow into an oracle forecast.
    actuator_deployable = bool(
        not internal_fcu_control
        and (actuator_spec is None or actuator_spec.get("override", True))
    )
    # Supply excitation is independent of whether the pump itself can be
    # overridden.  Keep the original spec for the supply pattern: a
    # non-override pump must still identify the 20 C off state, while its
    # measured flow remains the only flow used for validation.
    supply_pattern_spec = actuator_spec
    if internal_fcu_control:
        # The internal PI owns the fan in the deployed system.  Forcing the
        # identification fan externally would make the PI integrator and the
        # measured heat belong to different controllers.  Keep the declared
        # FMU fan dynamics, but identify the building and PI from the internal
        # closed-loop trajectory instead of an oracle actuator replay.
        actuator_spec = None
    # Validation must use the same deployable actuator information as MPC.
    # A non-override pump's future measurement is an oracle, not a forecast.
    if actuator_spec and not actuator_spec.get("override", True):
        actuator_spec = None
    # Only the FMU with exposed water states needs the dedicated water/
    # actuator excitation, unless the case explicitly requests source/fan
    # excitation without water states.  Other cases keep the legacy building
    # identification.
    if (actuator_spec and not env.spec.get("water_temp")
            and not actuator_spec.get("excite", False)):
        actuator_spec = None
    supply_limits = env.supply_limits() if hasattr(env, "supply_limits") else None
    supply_pattern = ([20.0, 43.0, 33.0, 45.0]
                      if supply_pattern_spec and env.spec.get("inputs", {}).get("supply") else None)
    pi_spec = env.spec.get("pi")
    cool_pi_spec = env.spec.get("pi_cool")
    setpoint_fn = setpoint_fn or excitation_setpoint
    actuator_fn = actuator_fn or excitation_actuator

    def cool_snapshot(obs):
        """Read the cooling PI and the real/discrete controller state at one endpoint."""
        if not cool_pi_spec:
            return {}
        values = {
            "integral": float(env._get(cool_pi_spec["integral"])),
            "output": float(env._get(cool_pi_spec["output"])),
            "setpoint": float(env._get(cool_pi_spec["setpoint"])) - 273.15,
            "measurement": float(env._get(cool_pi_spec["measurement"])) - 273.15,
            "mode": bool(obs.get("cooling_mode", False)),
            "reverse": (bool(env._get_boolean(cool_pi_spec["reverse"]))
                        if cool_pi_spec.get("reverse") else True),
            "fan": float(obs.get("fan_control", 0.0)),
            "supply": float(obs.get("supply_control", 0.0)),
            "t_set": float(np.mean(obs.get("t_set_cool", 24.0))),
            "switch_setpoint": float(np.mean(obs.get("t_set_cool_raw", obs.get("t_set_cool", 24.0)))),
        }
        for name in ("k", "ti", "ni", "ymin", "ymax", "offset", "gain", "t_min", "t_max"):
            if name not in cool_pi_spec:
                values[name] = np.nan
            elif name in ("offset", "t_min", "t_max"):
                values[name] = float(env._get(cool_pi_spec[name])) - 273.15
            else:
                values[name] = float(env._get(cool_pi_spec[name]))
        return values

    obs_start = env._obs()
    k = 0
    while k < n:
        if env.spec.get("fan_dynamics"):
            # Normalized filter states at each interval start are dynamic
            # state for closed-loop validation, not a forecast input.
            rec["fan_filter_start"].append(list(obs_start["fan_filter_state"]))
        # State and weather at the start of the interval; Qrad/Qsrc below are
        # the interval averages for the transition k -> k+1.
        rec["time"].append(float(obs_start["time"]))
        if lumped:
            rec["Tz"].append([float(np.mean(obs_start["temp"]))])
        else:
            rec["Tz"].append(list(obs_start["temp"]))
        cooldown = False if causal else k * 900.0 >= (days * DAY) - cooldown_h * 3600.0
        rec["cooldown"].append(bool(cooldown))
        if causal:
            # Record what the FMU controller actually requested/measured.  In
            # particular, do not leave the excitation setpoint in sp/sup_sp:
            # those channels are model inputs during closed-loop validation.
            sp_obs = np.asarray(obs_start.get("t_set", base), float).ravel()
            if sp_obs.size == 0 or not np.isfinite(sp_obs).any():
                sp_obs = np.asarray(base, float).ravel()
            if sp_obs.size == 1:
                sp = [float(sp_obs[0])] * n_controlled
            else:
                sp = [float(v) for v in sp_obs[:n_controlled]]
                if len(sp) < n_controlled:
                    sp.extend([sp[-1]] * (n_controlled - len(sp)))
            sup = float(np.mean(obs_start.get("t_sup", np.nan)))
            actuator = (float(np.mean(obs_start.get("actuator", np.nan)))
                        if original_actuator_spec is not None and not internal_fcu_control else None)
        elif cooldown:
            # Close the circulation path as well as lowering the setpoint;
            # cold supply alone is not off in the hydronic FMU.
            sp, sup = [12.0] * n_controlled, 5.0
            actuator = 0.0 if actuator_spec else None
        else:
            sp, sup = setpoint_fn(k, 900.0, n_controlled, base, supply_pattern=supply_pattern)
            actuator = (None if internal_fcu_control
                        else actuator_fn(k, 900.0, actuator_spec))
            block = int((k * 900.0) // (6 * 3600.0))
            hour = (k * 900.0 / 3600.0) % 24
            if block % 4 in (1, 2) and 10 <= hour < 16:
                actuator = 0.0 if actuator_spec else actuator
        if internal_fcu_control:
            # Never let a custom probe actuator_fn re-enable an external fan
            # overwrite for a plant whose deployed controller owns that fan.
            actuator = None
        if not env.spec.get("inputs", {}).get("supply"):
            # There is no supply actuator in this case.  Record the measured
            # supply/water state instead of inventing a 38 C setpoint that the
            # FMU never receives; the real source/fan actuator is excited.
            sup = float(obs_start.get("t_sup", sup))
        if not causal and actuator_spec and supply_limits and env.spec["inputs"].get("supply"):
            sup = float(np.clip(sup, *supply_limits))
        if not causal and actuator_spec is None and env.spec.get("inputs", {}).get("supply"):
            # The bench's documented low/off supply convention is also used
            # as a model input when no safe pump override exists.
            actuator = 0.0 if sup <= 20.0 else 1.0
        sp_full = [sp[0]] * n_controlled if lumped else sp
        rec["sp"].append([sp_full[0]] if lumped else list(sp_full))
        rec["sup_sp"].append(float(sup))
        # Actual supply temperature is a measurement, not the requested
        # supply setpoint.  It is needed to identify emitter heat when the
        # FMU does not expose a separate water-volume state.
        rec["t_sup"].append(float(np.mean(obs_start.get("t_sup", np.nan))))
        if internal_fcu_control:
            # Record the actual internal fan command, not a synthetic 1.0.
            internal_command = obs_start.get("fan_control", obs_start.get("actuator", np.nan))
            rec["actuator"].append(float(np.mean(internal_command)))
        else:
            rec["actuator"].append(float(actuator) if actuator is not None else 1.0)
        if original_actuator_spec is not None:
            # Measured actuator state at the interval start.  This is the only
            # actuator channel allowed to initialize a strict rollout; future
            # commands remain candidate-generated.
            rec["actuator_start"].append(float(np.mean(obs_start.get("actuator", np.nan))))
        else:
            rec["actuator_start"].append(np.nan)
        rec["actuator_excited"].append(
            False if causal else bool(actuator_spec and actuator is not None))
        sp = sp_full
        if causal:
            # None delegates every input to the FMU's own baseline controller.
            action = None
        else:
            action = {"setpoints": sp, "supply": sup}
            if actuator_spec and actuator is not None:
                action[actuator_spec["key"]] = actuator
            if overwrite_fn is not None:
                overwrites = overwrite_fn(k, step_s, obs_start) or {}
                action["overwrites"] = overwrites
                active_overwrites.update(overwrites)
        # Any active external overwrite makes this an identification-only
        # transition for deployment validation, including a setpoint or supply
        # overwrite that is not the scalar actuator channel.  A causal baseline
        # run has no external overwrite by construction.
        rec["overwrite_excited"].append(
            False if causal else (
                # For a non-deployable pump, the recorded setpoint/supply
                # trajectory is also identification-only: supply_derived would
                # otherwise reconstruct a future flow from an excited
                # setpoint.  Internal-PI overwrites retain their explicit
                # per-row overwrite semantics; explicit deployable actuator
                # policies retain their existing validation semantics.
                (not actuator_deployable and actuator_policy == "supply_derived")
                or any(value is not None for value in active_overwrites.values())))
        cool0 = cool_snapshot(obs_start)
        if pi_spec:
            pi_i0 = float(env._get(pi_spec["integral"]))
            pi_y0 = float(env._get(pi_spec["output"]))
            pi_params = {}
            for name in ("k", "ti", "ni", "ymin", "ymax", "offset", "gain", "t_min", "t_max"):
                if name not in pi_spec:
                    pi_params[name] = np.nan
                elif name in ("offset", "t_min", "t_max"):
                    # Modelica temperature parameters are K; the bench model
                    # and all fitted plant parameters use degrees Celsius.
                    pi_params[name] = float(env._get(pi_spec[name])) - 273.15
                else:
                    pi_params[name] = float(env._get(pi_spec[name]))
        if env.spec.get("valve_dynamics"):
            for name, obs_key in _VALVE_REC_CHANNELS.items():
                rec[name + "_start"].append(rec_value(obs_start.get(obs_key, np.nan)))
        if env.spec.get("pump_pi"):
            for name, obs_key in _PUMP_REC_CHANNELS.items():
                rec[name + "_start"].append(rec_value(obs_start.get(obs_key, np.nan)))
        obs_after, _, terminated, _, _ = env.step(action)
        if pi_spec:
            rec["pi_integral_start"].append(pi_i0)
            rec["pi_integral_end"].append(float(env._get(pi_spec["integral"])))
            rec["pi_output_start"].append(pi_y0)
            rec["pi_output_end"].append(float(env._get(pi_spec["output"])))
            for name in ("k", "ti", "ni", "ymin", "ymax", "offset", "gain", "t_min", "t_max"):
                rec["pi_" + name].append(pi_params[name])
        cool1 = cool_snapshot(obs_after)
        if cool_pi_spec:
            for key, short in (("integral", "integral"), ("output", "output"),
                               ("setpoint", "setpoint"), ("measurement", "measurement")):
                rec["coo_" + short + "_start"].append(cool0[key])
                rec["coo_" + short + "_end"].append(cool1[key])
            for name in ("k", "ti", "ni", "ymin", "ymax", "offset", "gain", "t_min", "t_max"):
                rec["coo_" + name].append(cool0[name])
            rec["t_set_cool"].append(cool0["t_set"])
            rec["t_set_cool_raw"].append(cool0["switch_setpoint"])
            rec["coo_reverse"].append(float(cool0["reverse"]))
            rec["cooling_mode_start"].append(float(cool0["mode"]))
            rec["cooling_mode_end"].append(float(cool1["mode"]))
            rec["fan_control_start"].append(cool0["fan"])
            rec["fan_control_end"].append(cool1["fan"])
            rec["supply_control_start"].append(cool0["supply"])
            rec["supply_control_end"].append(cool1["supply"])
        temp_end = np.asarray(obs_after["temp"], float)
        rec["Tz_end"].append([float(np.mean(temp_end))] if lumped else list(temp_end))
        interval = obs_after.get("interval", obs_after)
        if env.spec.get("valve_dynamics"):
            for name, obs_key in _VALVE_REC_CHANNELS.items():
                rec[name + "_end"].append(rec_value(obs_after.get(obs_key, np.nan)))
                rec[name].append(rec_value(interval.get(obs_key, obs_after.get(obs_key, np.nan))))
        if env.spec.get("pump_pi"):
            for name, obs_key in _PUMP_REC_CHANNELS.items():
                rec[name + "_end"].append(rec_value(obs_after.get(obs_key, np.nan)))
                rec[name].append(rec_value(interval.get(obs_key, obs_after.get(obs_key, np.nan))))
            for obs_key in _PUMP_REC_MEAN_CHANNELS:
                rec[obs_key].append(rec_value(interval.get(obs_key, obs_after.get(obs_key, np.nan))))
        if env.spec.get("fan_dynamics"):
            rec["fan_flow"].append(float(interval.get("fan_flow", obs_start.get("fan_flow", 0.0))))
        if original_actuator_spec is not None:
            # Measurement provenance is explicit: a missing output is NaN, not
            # a silently invented 1.0 or a copy of the identification command.
            measured_actuator = interval.get("actuator", obs_after.get("actuator", np.nan))
        else:
            # Cases without an actuator channel retain the legacy always-on
            # exogenous trajectory; this is not a measured flow assertion.
            measured_actuator = actuator if actuator is not None else 1.0
        if measured_actuator is None:
            measured_actuator = np.nan
        rec["actuator_meas"].append(float(np.mean(measured_actuator)))
        water = np.asarray(interval.get("water", []), float)
        rec["Tw"].append(list(water) if water.size else [np.nan])
        water_zone = np.asarray(interval.get("water_zone", obs_start.get("water_zone", [])), float)
        rec["Tw_zone"].append(list(water_zone) if water_zone.size else [np.nan])
        water_start = np.asarray(obs_start.get("water", []), float)
        water_end = np.asarray(obs_after.get("water", []), float)
        water_mass = np.asarray(interval.get("water_mass", obs_after.get("water_mass", [])), float)
        water_mass_start = np.asarray(obs_start.get("water_mass", []), float)
        rec["Tw_start"].append(list(water_start) if water_start.size else [np.nan])
        rec["Tw_end"].append(list(water_end) if water_end.size else [np.nan])
        rec["water_mass"].append(list(water_mass) if water_mass.size else [np.nan])
        rec["water_mass_start"].append(list(water_mass_start) if water_mass_start.size else [np.nan])
        rec["Psrc"].append(float(interval.get("p_hp", 0.0)))
        # Total interval electric power billed by the KPI: p_hp + p_pump + p_ele.
        # If the spec defines none of these channels, the electric axis is
        # unavailable: record NaN, never invent a zero reading.
        _spec = env.spec
        _has_power = any(_spec.get(k) for k in ("p_hp", "p_pump", "p_ele"))
        if _has_power:
            rec["Pelec"].append(float(interval.get("p_hp", 0.0))
                                + float(interval.get("p_pump", 0.0))
                                + float(interval.get("p_ele", 0.0)))
        else:
            rec["Pelec"].append(np.nan)
        # Keep fuel/input energy separate from source heat so boiler
        # efficiency can be identified instead of assumed to be one.
        rec["Qenergy"].append(float(interval.get("q_energy", np.nan)))
        rec["dt_s"].append(float(interval.get("dt_s", 900.0)))
        temp_interval = np.asarray(interval.get("temp", obs_start["temp"]), float)
        rec["Tz_interval"].append([float(np.mean(temp_interval))] if lumped else list(temp_interval))
        w = weather[k]
        rec["T_o"].append(w["t_out"])
        rec["Qv"].append(float(interval.get("Qv", obs_start.get("Qv", 120.0))))
        rec["S"].append(max(w["solar"], 0.0))
        rec["I"].append(float(np.sum(w["internal"])))
        for key, obs_key in (("S_rad", "solar_rad"), ("S_con", "solar_con"),
                             ("I_rad", "internal_rad"), ("I_con", "internal_con"),
                             ("I_lat", "internal_lat")):
            rec[key].append(float(np.sum(w[obs_key])) if obs_key in w else np.nan)
        q_source = float(interval.get("source_heat", interval["q_energy"]))
        if (q_source == 0.0 and not env.spec.get("source_heat")
                and np.asarray(interval.get("qrad", [])).size):
            q_source = float(np.sum(interval["qrad"]))
        if cooldown:
            if actuator_role == "pump_flow" and original_actuator_spec is not None:
                measured_flow = float(np.mean(measured_actuator))
                flow_off = np.isfinite(measured_flow) and abs(measured_flow) <= 0.05
            else:
                # A compressor/fan command is not a circulation-flow measurement;
                # the measured source heat is the available off-state evidence.
                flow_off = True
            heat_off = np.isfinite(q_source) and abs(float(q_source)) <= 300.0
            rec["cooldown_valid"].append(bool(flow_off and heat_off))
        else:
            rec["cooldown_valid"].append(False)
        rec["Qsrc"].append(q_source)  # heat source over k -> k+1
        if lumped:
            rec["Qrad"].append([q_source])
        else:
            rec["Qrad"].append(list(interval["qrad"]))
        # Keep thermal heat and input power separate.  In particular the air
        # FCU's signed room heat is not its gas/electric input power.
        q_heat = interval.get("q_heat", interval.get("qrad", []))
        q_cool = interval.get("q_cool", np.zeros_like(q_heat))
        rec["Qheat"].append(list(q_heat) if np.asarray(q_heat).size else [0.0])
        rec["Qcool"].append(list(q_cool) if np.asarray(q_cool).size else [0.0])
        rec["Pheat"].append(float(interval.get("p_heat", q_source)))
        rec["Pcool"].append(float(interval.get("p_cool", 0.0)))
        obs_start = obs_after
        k += 1
        if terminated:
            break
    env.close()
    d = {"time": np.array(rec["time"]), "T_o": np.array(rec["T_o"]), "T_att": np.array(rec["T_o"]) + 3.0,
         "S": np.array(rec["S"]), "I": np.array(rec["I"]), "Qv": np.array(rec["Qv"]),
         "Qrad": np.array(rec["Qrad"]), "Tz": np.array(rec["Tz"]),
         "Tz_end": np.array(rec["Tz_end"]), "Qsrc": np.array(rec["Qsrc"]),
         "Qheat": np.array(rec["Qheat"]), "Qcool": np.array(rec["Qcool"]),
         "Pheat": np.array(rec["Pheat"]), "Pcool": np.array(rec["Pcool"]),
         "sp": np.array(rec["sp"]), "sup_sp": np.array(rec["sup_sp"]),
         "t_sup": np.array(rec["t_sup"]),
         "Tw": np.array(rec["Tw"]), "Tw_zone": np.array(rec["Tw_zone"]),
         "Tw_start": np.array(rec["Tw_start"]),
         "Tw_end": np.array(rec["Tw_end"]), "water_mass": np.array(rec["water_mass"]),
         "water_mass_start": np.array(rec["water_mass_start"]),
         "Psrc": np.array(rec["Psrc"]), "Pelec": np.array(rec["Pelec"]), "Qenergy": np.array(rec["Qenergy"]),
         "dt_s": np.array(rec["dt_s"]),
         "pi_integral_start": (np.array(rec["pi_integral_start"]) if rec["pi_integral_start"]
                               else np.full(len(rec["T_o"]), np.nan)),
         "pi_integral_end": (np.array(rec["pi_integral_end"]) if rec["pi_integral_end"]
                             else np.full(len(rec["T_o"]), np.nan)),
         "pi_output_start": (np.array(rec["pi_output_start"]) if rec["pi_output_start"]
                             else np.full(len(rec["T_o"]), np.nan)),
         "pi_output_end": (np.array(rec["pi_output_end"]) if rec["pi_output_end"]
                           else np.full(len(rec["T_o"]), np.nan)),
         "pi_k": (np.array(rec["pi_k"]) if rec["pi_k"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_ti": (np.array(rec["pi_ti"]) if rec["pi_ti"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_ni": (np.array(rec["pi_ni"]) if rec["pi_ni"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_ymin": (np.array(rec["pi_ymin"]) if rec["pi_ymin"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_ymax": (np.array(rec["pi_ymax"]) if rec["pi_ymax"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_offset": (np.array(rec["pi_offset"]) if rec["pi_offset"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_gain": (np.array(rec["pi_gain"]) if rec["pi_gain"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_t_min": (np.array(rec["pi_t_min"]) if rec["pi_t_min"] else np.full(len(rec["T_o"]), np.nan)),
         "pi_t_max": (np.array(rec["pi_t_max"]) if rec["pi_t_max"] else np.full(len(rec["T_o"]), np.nan)),
         "Tz_interval": np.array(rec["Tz_interval"]),
         "actuator": np.array(rec["actuator"]), "actuator_start": np.array(rec["actuator_start"]),
         "actuator_meas": np.array(rec["actuator_meas"]),
         "actuator_excited": np.array(rec["actuator_excited"], dtype=bool),
         "overwrite_excited": np.array(rec["overwrite_excited"], dtype=bool),
         "actuator_deployable": actuator_deployable,
         "causal_reference": bool(causal),
         "cooldown": np.array(rec["cooldown"], dtype=bool),
         "cooldown_valid": np.array(rec["cooldown_valid"], dtype=bool)}
    if env.spec.get("valve_dynamics"):
        for key in _VALVE_REC_KEYS:
            d[key] = np.asarray(rec[key])
        # Metadata is deliberately not a time series: train/validation slicing
        # must not mistake a fixed FMU parameter vector for measured rows.
        d["valve_metadata"] = {
            "nominal_flow": np.asarray(obs_start.get("valve_nominal_flow", []), float).copy(),
            "nominal_zone_flow": np.asarray(obs_start.get("valve_nominal_zone_flow", []), float).copy(),
            "spec": env.spec["valve_dynamics"],
        }
    # Pump-PI channels follow the pi_* fallback: always present in the dataset,
    # NaN-filled for cases without a pump_pi spec so the schemas stay
    # consistent and other test cases keep their behaviour.
    for key in _PUMP_REC_KEYS + _PUMP_REC_MEAN_CHANNELS:
        d[key] = (np.array(rec[key]) if rec[key]
                  else np.full(len(d["T_o"]), np.nan))
    d["water_topology"] = obs_start.get("water_topology")
    d["supply_limits"] = (env.supply_limits() if hasattr(env, "supply_limits") else None)
    d["thermal_price"] = getattr(env, "thermal_price", None)
    d["thermal_factor"] = getattr(env, "thermal_factor", 0.5)
    d["time_step_s"] = 900.0
    d["actuator_role"] = actuator_role
    d["actuator_policy"] = actuator_policy
    d["actuator_off_supply"] = (20.0 if env.spec.get("inputs", {}).get("supply") else None)
    for key in ("S_rad", "S_con", "I_rad", "I_con", "I_lat"):
        if np.isfinite(np.asarray(rec[key], float)).any():
            d[key] = np.array(rec[key], float)
    if rec["fan_filter_start"]:
        d["fan_filter_start"] = np.array(rec["fan_filter_start"], float)
        d["fan_flow"] = np.array(rec["fan_flow"], float)
    for key in ("coo_integral_start", "coo_integral_end", "coo_output_start", "coo_output_end",
                "coo_k", "coo_ti", "coo_ni", "coo_ymin", "coo_ymax", "coo_offset", "coo_gain",
                "coo_t_min", "coo_t_max", "coo_reverse", "coo_setpoint_start", "coo_setpoint_end",
                "coo_measurement_start", "coo_measurement_end", "t_set_cool", "t_set_cool_raw",
                "cooling_mode_start", "cooling_mode_end", "fan_control_start", "fan_control_end",
                "supply_control_start", "supply_control_end"):
        d[key] = (np.array(rec[key]) if rec[key]
                  else np.full(len(d["T_o"]), np.nan))
    # trust weights: down-weight the 2 h after each setpoint/supply change — the emitter heat lags
    # the command there and those steps would otherwise pull the fit (same idea as fitdata's
    # clipped-gains down-weighting in production)
    n = len(d["T_o"])
    w = np.ones(n)
    changed = (np.any(np.abs(np.diff(d["sp"], axis=0)) > 0.05, axis=1)
               | (np.abs(np.diff(d["sup_sp"])) > 0.5)
               | (np.abs(np.diff(d["actuator"])) > 0.05))
    for k in np.flatnonzero(changed):
        w[k + 1:k + 9] = np.minimum(w[k + 1:k + 9], 0.3)
    d["w"] = w
    return d


def run_cooling_identification(testcase, start_ident, days=1.0, step_s=900.0,
                               integration_step_s=60.0):
    """Record an identification-only active-cooling probe for the air FCU.

    The normal building identification is deliberately separate.  This probe
    uses the FMU's own overwrite inputs to cross the raw cooling hysteresis,
    then releases the supply override so the cooling PI/map is observed.  It
    must start at midnight and uses a one-day window by default.
    """
    from bench.boptest_env import TESTCASES
    if testcase != "bestest_air" or "pi_cool" not in TESTCASES[testcase]:
        raise ValueError("active-cooling probe requires the bestest_air four-pipe FCU")
    if step_s != 900.0:
        raise ValueError("the identification recorder uses a 900 s grid")
    if days < 0.5 or (start_ident / DAY) % 1.0 != 0.0:
        raise ValueError("cooling probe needs at least half a day from midnight")
    weather = record_weather(testcase, start_ident, days * DAY, step_s=900,
                             integration_step_s=900.0)
    env = BoptestEnv(testcase, step_s=900, integration_step_s=integration_step_s)

    def setpoint_fn(k, step, n_zones, base, supply_pattern=None):
        hour = k * step / 3600.0
        return [23.0 if hour < 8.25 else 15.0] * n_zones, 5.0

    def actuator_fn(k, step, actuator_spec):
        return 1.0 if k * step / 3600.0 < 8.25 else 0.05

    def overwrite_fn(k, step, obs):
        hour = k * step / 3600.0
        if 8.0 <= hour < 8.25:
            # Cross the raw 24 C switch without fitting the building to this
            # artificial pulse; the measured heat remains in the FCU fit.
            return {"fcu_oveTSup": 29.0 + 273.15}
        if hour >= 8.25:
            # Release the supply and lower only the cooling PI setpoint.  The
            # raw CombiTimeTable still drives the hysteresis switch.
            return {"fcu_oveTSup": None, "con_oveTSetCoo": 23.0 + 273.15}
        return {}

    try:
        return run_identification(
            env, weather, start_ident, days, step_s, 1, (20.0,), lumped=False,
            cooldown_h=0.0, setpoint_fn=setpoint_fn, actuator_fn=actuator_fn,
            overwrite_fn=overwrite_fn, initial_overwrites={"con_oveTSetCoo": 24.0 + 273.15})
    finally:
        env.close()


def run_cooling_cop_identification(testcase, start_ident, days=1.0, step_s=900.0,
                                   integration_step_s=60.0):
    """Record a separate, identification-only probe for the FCU cooling COP.

    This probe deliberately uses the measured cooling-mode feedback to excite
    both sides of the FMU switch.  Its rapidly changing mode transitions are
    useful for the algebraic ``Qcool / Pcool`` ratio, but are not valid data for
    the 900 s cooling-PI trajectory fit or for deployment validation.  Keep the
    existing :func:`run_cooling_identification` probe for the PI fit and pass
    this dataset separately as ``cooling_cop_data``.
    """
    from bench.boptest_env import TESTCASES
    if testcase != "bestest_air" or "pi_cool" not in TESTCASES[testcase]:
        raise ValueError("cooling COP probe requires the bestest_air four-pipe FCU")
    if step_s != 900.0:
        raise ValueError("the identification recorder uses a 900 s grid")
    if days < 0.5 or (start_ident / DAY) % 1.0 != 0.0:
        raise ValueError("cooling COP probe needs at least half a day from midnight")
    weather = record_weather(testcase, start_ident, days * DAY, step_s=900,
                             integration_step_s=900.0)
    env = BoptestEnv(testcase, step_s=900, integration_step_s=integration_step_s)
    try:
        heat_limits = env.input_limits("con_oveTSetHea")
        cool_limits = env.input_limits("con_oveTSetCoo")
        supply_limits = env.input_limits("fcu_oveTSup")
        if heat_limits is None or cool_limits is None or supply_limits is None:
            raise ValueError("cooling COP probe requires heating, cooling and supply input limits")
        heat_max = float(heat_limits[1])
        cool_min = float(cool_limits[0])
        supply_max = float(supply_limits[1])

        def setpoint_fn(k, step, n_zones, base, supply_pattern=None):
            # Keep the heating PI at its physical maximum and do not introduce
            # a clock-dependent setback into this identification-only probe.
            return [heat_max] * n_zones, 5.0

        def actuator_fn(k, step, actuator_spec):
            # The internal FCU PI owns the fan in the deployed system.
            return None

        def overwrite_fn(k, step, obs):
            # Native FMU overwrite units are K.  When cooling is active, release
            # the supply override so the FMU's own cooling map is observed;
            # otherwise apply its maximum to excite the switch.  This feedback
            # is only for COP identification, never a deployment policy.
            if obs.get("cooling_mode", False):
                return {"fcu_oveTSup": None}
            return {"fcu_oveTSup": supply_max + 273.15}

        return run_identification(
            env, weather, start_ident, days, step_s, 1, (20.0,), lumped=False,
            cooldown_h=0.0, setpoint_fn=setpoint_fn, actuator_fn=actuator_fn,
            overwrite_fn=overwrite_fn,
            initial_overwrites={
                "con_oveTSetHea": heat_max + 273.15,
                "con_oveTSetCoo": cool_min + 273.15,
            })
    finally:
        env.close()


def _json_safe(o):
    """Recursively make a structure strict-JSON safe: non-finite floats become None and numpy
    scalars become plain python numbers (gate info can hold inf/nan on degenerate windows)."""
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_safe(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def horizon_stored_j(p, opt, plant=None):
    """Heat (J) left in the building and optional water storage at horizon end.

    The euro terminal term is a separate tail cost-to-go; this diagnostic keeps
    the physical stored-energy difference for logs and tests.
    """
    cap = np.concatenate([p["Cz"], p["Cm"]])
    stored = float(cap @ (opt["res"]["T"][-1] - opt["base_res"]["T"][-1]))
    if plant is not None and float(plant.get("storage_c", 0.0)) > 0.0:
        tw = opt["res"].get("Tw_end")
        base_tw = opt["base_res"].get("Tw_end")
        if tw is not None and base_tw is not None:
            stored += float(plant["storage_c"]) * (float(tw) - float(base_tw))
    return stored


def _forecast_indices(origin, n, available, label):
    """Return forecast row indices without silently clipping a short forecast."""
    origin_float = float(origin)
    origin = int(round(origin_float))
    if abs(origin_float - origin) > 1e-6:
        raise ValueError(f"{label} forecast origin is not on the 900 s grid: {origin_float}")
    idx = np.arange(origin, origin + int(n), dtype=int)
    if origin < 0 or len(idx) == 0 or idx[-1] >= available:
        raise ValueError(f"{label} forecast exceeds recorded rows: start={origin}, "
                         f"need={int(n)}, available={available}; extend the scan explicitly")
    return idx


def _schedule_forecast_indices(origin, n, available, label):
    """Return control-start and comfort-end rows on the 900 s schedule grid.

    ``origin`` is the interval-start row.  Actuation uses row ``origin+j``;
    the temperature at the end of that model step is compared with row
    ``origin+j+1``.  The control-step duration must not shift this grid.
    """
    return (_forecast_indices(origin, n, available, label + " control"),
            _forecast_indices(origin + 1.0, n, available, label + " comfort"))


def _control_schedule_forecast_indices(origin, n, available, control_substeps, label):
    """Return control-start/end schedule rows and endpoint comfort weights.

    The FMU override is held for a whole control interval, while the grey-box
    model integrates on 900 s substeps.  Repeating the schedule on the control
    grid prevents a baseline setpoint change inside an interval from becoming
    a phantom comfort excursion in the plan.
    """
    control_substeps_float = float(control_substeps)
    if (not math.isfinite(control_substeps_float) or control_substeps_float < 1
            or control_substeps_float != math.floor(control_substeps_float)):
        raise ValueError(f"{label} control_substeps must be a positive integer")
    control_substeps = int(control_substeps_float)
    if n % control_substeps:
        raise ValueError(f"{label} horizon must contain whole control intervals")
    origin_float = float(origin)
    origin = int(round(origin_float))
    if abs(origin_float - origin) > 1e-6 or origin < 0:
        raise ValueError(f"{label} forecast origin is not on the 900 s grid: {origin_float}")
    j = np.arange(int(n), dtype=int)
    starts = origin + (j // control_substeps) * control_substeps
    ends = origin + (j // control_substeps + 1) * control_substeps
    if len(starts) == 0 or starts[0] < 0 or ends[-1] >= available:
        raise ValueError(f"{label} forecast exceeds recorded rows: start={origin}, "
                         f"need={int(n)}, available={available}; extend the scan explicitly")
    weights = np.where((j + 1) % control_substeps == 0, float(control_substeps), 0.0)
    return starts, ends, weights


def _schedule_actuator(values, indices, label):
    """Select a finite, normalized exogenous actuator trajectory on the schedule grid."""
    arr = np.asarray(values, float)
    if arr.ndim != 1:
        raise ValueError(f"{label} actuator schedule must be one-dimensional")
    selected = arr[np.asarray(indices, dtype=int)]
    if not np.all(np.isfinite(selected)):
        raise ValueError(f"{label} actuator schedule contains missing/non-finite flow values")
    return np.clip(selected, 0.0, 1.0)


def _add_split_weather_inputs(inp, weather, indices):
    """Copy explicit radiant/convective channels into a forecast without edge holds."""
    for key, obs_key in (("S_rad", "solar_rad"), ("S_con", "solar_con"),
                         ("I_rad", "internal_rad"), ("I_con", "internal_con"),
                         ("I_lat", "internal_lat")):
        present = [obs_key in weather[i] for i in indices]
        if any(present):
            if not all(present):
                raise ValueError(f"inconsistent {obs_key} channel in weather forecast")
            inp[key] = np.array([float(np.sum(weather[i][obs_key])) for i in indices])
    return inp


# --------------------------------------------------------------------------- strict policy validation
# Reusable helpers that extract run_mpc's forecast/context construction and
# first-action selection so strict candidate-in-the-loop validation
# (mc.candidate_policy_rollout) uses the exact same horizon, comfort bands,
# tail, thermal pricing, actuator/off-supply and block semantics as production.
# Measured sp/sup_sp/actuator_meas/Qrad are NEVER forecast inputs.


def make_mpc_forecast(env, weather, schedule, start, supply_limits, sp_model,
                      n_h, tail_n, control_substeps, apply_all=False,
                      actuator_spec=None, off_supply=None, explicit_actuator=False,
                      thermal_plan=False, thermal_price=None, thermal_factor=1.0,
                      plant=None, fan_only=False, valve_mode=False,
                      official_comfort=False, official_year_start=None):
    """Create a ``forecast_fn`` callable for :func:`mc.candidate_policy_rollout`.

    Builds the full exogenous horizon+tail forecast bundle from the bench's
    weather, schedule, and price data, using the same construction as
    ``run_mpc``.  The returned callable ``forecast_fn(k, state, init)`` maps an
    absolute step index ``k`` (on the 900 s grid) to the forecast bundle
    starting at that step.  Measured sp/sup_sp/actuator_meas/Qrad are never
    included; only exogenous weather/schedule/price inputs are returned.
    """
    if apply_all and official_comfort:
        # Fail before constructing a forecast (and before any FMU work in the
        # caller) when a mean-temperature model cannot represent per-zone KPIs.
        _validate_official_lumped_spec(env.spec)
    if valve_mode:
        # Valve/pump dynamics own the actuator; a scalar off-supply surrogate
        # would describe a different plant and must not enter the action.
        off_supply = None
        explicit_actuator = False

    def forecast_fn(k, state, init):
        k = int(k)
        limits = supply_limits(state) if callable(supply_limits) else supply_limits
        # Weather forecast for the horizon (no edge-padding: _forecast_indices raises).
        idx = _forecast_indices(k, n_h, len(weather), "weather")
        inp = {"T_o": np.array([weather[i]["t_out"] for i in idx]),
               "T_att": np.array([weather[i]["t_out"] for i in idx]) + 3.0,
               "S": np.clip([weather[i]["solar"] for i in idx], 0, None),
               "I": np.array([float(np.sum(weather[i]["internal"])) for i in idx]),
               "Qv": np.array([float(weather[i].get("Qv", 120.0)) for i in idx]),
               "T_set_cool": np.array([float(np.mean(weather[i].get("t_set_cool", 24.0))) for i in idx]),
               "T_set_cool_raw": np.array([float(np.mean(weather[i].get("t_set_cool_raw", weather[i].get("t_set_cool", 24.0)))) for i in idx])}
        _add_split_weather_inputs(inp, weather, idx)
        # Schedule: control at interval start, comfort at interval end.
        s_idx, comfort_s_idx, comfort_weight = _control_schedule_forecast_indices(
            k, n_h, len(schedule), control_substeps, "schedule")
        sp_base = np.array([sp_model[i] for i in s_idx])
        sp_comfort = np.array([sp_model[i] for i in comfort_s_idx])
        sup_base = np.full(n_h, float(np.clip(38.0, *limits)))
        price = np.array([env.price_average(start + k * 900.0 + j * 900.0, 900.0)
                          for j in range(n_h)])
        # Tail (terminal cost-to-go) forecast.
        tail_idx = _forecast_indices(k + n_h, tail_n, len(weather), "weather tail")
        tail_s_idx, tail_comfort_s_idx, tail_comfort_weight = _control_schedule_forecast_indices(
            k + n_h, tail_n, len(schedule), control_substeps, "schedule tail")
        tail_inp = {"T_o": np.array([weather[i]["t_out"] for i in tail_idx]),
                    "T_att": np.array([weather[i]["t_out"] for i in tail_idx]) + 3.0,
                    "S": np.clip([weather[i]["solar"] for i in tail_idx], 0, None),
                    "I": np.array([float(np.sum(weather[i]["internal"])) for i in tail_idx]),
                    "Qv": np.array([float(weather[i].get("Qv", 120.0)) for i in tail_idx]),
                    "T_set_cool": np.array([float(np.mean(weather[i].get("t_set_cool", 24.0))) for i in tail_idx]),
                    "T_set_cool_raw": np.array([float(np.mean(weather[i].get("t_set_cool_raw", weather[i].get("t_set_cool", 24.0)))) for i in tail_idx])}
        _add_split_weather_inputs(tail_inp, weather, tail_idx)
        tail_sp = np.array([sp_model[i] for i in tail_s_idx])
        tail_sp_comfort = np.array([sp_model[i] for i in tail_comfort_s_idx])
        tail_sup = np.full(tail_n, float(np.clip(38.0, *limits)))
        tail_price = np.array([env.price_average(start + (k + n_h + j) * 900.0, 900.0)
                               for j in range(tail_n)])
        official_h = official_t = None
        if official_comfort:
            origin = _official_year_origin(env, start, official_year_start)
            row_comfort_s_idx = _forecast_indices(
                k + 1.0, n_h, len(schedule), "schedule row comfort"
            )
            tail_row_comfort_s_idx = _forecast_indices(
                k + n_h + 1.0, tail_n, len(schedule), "schedule tail row comfort"
            )
            official_h = _official_band_fields(
                env, s_idx, comfort_s_idx, start, apply_all=apply_all,
                year_start=origin, score_end_s_idx=row_comfort_s_idx,
            )
            official_h["comfort_guard_all_rows"] = True
            official_t = _official_band_fields(
                env, tail_s_idx, tail_comfort_s_idx, start, apply_all=apply_all,
                year_start=origin, score_end_s_idx=tail_row_comfort_s_idx,
            )
            official_t["tail_comfort_guard_all_rows"] = True
        # Hard control band (same as run_mpc: _control_band_intersection).
        control_lower, control_upper = _control_band_intersection(sp_base, sp_comfort)
        forecast = {
            **inp,
            "sp_base": sp_base, "sup_base": sup_base,
            "pref": sp_comfort, "lower": sp_comfort - 1.0,
            "upper": sp_comfort + 3.0, "warm": sp_comfort + 3.0,
            "control_lower": control_lower, "control_upper": control_upper,
            # Legacy preference/warm tracking remains controlled-zone behavior;
            # official per-signal score bands are added separately when enabled.
            "price_eff": price, "comfort_weight": comfort_weight,
            "control_substeps": int(control_substeps),
            "tail_n": tail_n, "tail_inp": tail_inp,
            "tail_sp": tail_sp, "tail_sup": tail_sup,
            "tail_price_eff": tail_price,
            "tail_pref": tail_sp_comfort, "tail_lower": tail_sp_comfort - 1.0,
            "tail_upper": tail_sp_comfort + 3.0, "tail_warm": tail_sp_comfort + 3.0,
            "tail_comfort_weight": tail_comfort_weight,
            "terminal_comfort_guard": True,
        }
        if official_h is not None:
            forecast.update(official_h)
            forecast.update({
                "tail_lower": official_t["lower"],
                "tail_upper": official_t["upper"],
                "tail_score_lower": official_t["score_lower"],
                "tail_score_upper": official_t["score_upper"],
                "tail_comfort_guard_all_rows": official_t["tail_comfort_guard_all_rows"],
            })
        if explicit_actuator and actuator_spec is not None:
            levels = actuator_spec.get("levels") or (
                [0.0, 1.0] if actuator_spec.get("kind") == "binary"
                else [0.0, 0.25, 0.5, 0.75, 1.0])
            initial_actuator = state.get("plant", {}).get("actuator0")
            if initial_actuator is None:
                raise ValueError("explicit actuator rollout requires measured actuator_start")
            forecast["actuator"] = {
                "base": np.full(n_h, float(initial_actuator)), "levels": levels}
            forecast["tail_actuator"] = np.full(tail_n, float(initial_actuator))
        if off_supply is not None:
            forecast["actuator_off_supply"] = off_supply
        if thermal_plan:
            th = (np.full(n_h, thermal_price) if thermal_price is not None
                  else price * thermal_factor)
            th_tail = (np.full(tail_n, thermal_price) if thermal_price is not None
                       else tail_price * thermal_factor)
            policy_plant = state.get("plant") or plant
            gas_eta = (float(policy_plant.get("heat_eta", 1.0))
                       if policy_plant is not None else 1.0)
            # q_loss is the constant pipe/standby loss (W) that plan_terms adds
            # when Qsrc does not already contain circuit losses; with an
            # identified circuit-loss model simulate()'s Qsrc contains them.
            q_loss_w = _plant_q_loss_w(policy_plant)
            forecast.update(heat_carrier="gas", price_gas=th, gas_eta=gas_eta,
                            q_loss_w=q_loss_w, tail_price_gas=th_tail)
        return forecast
    return forecast_fn


def make_first_mpc_action(supply_limits=(20.0, 50.0), actuator_spec=None,
                          explicit_actuator=False, apply_all=False,
                          off_supply=None, schedule=None, control_substeps=1,
                          sp_model=None, index_offset=0, valve_mode=False,
                          pump_endogenous=False):
    """Create an ``action_fn`` callable for :func:`mc.candidate_policy_rollout`.

    Extracts the first held action from an optimise result using the same
    semantics as ``run_mpc``'s production action selection, then broadcasts
    it to the control block (constant hold for the FMU interval).

    Modes:
    - ``apply_all``: lumped control via ``_common_setpoint_command`` (requires
      ``schedule`` and ``sp_model``).
    - ``explicit_actuator``: actuator is part of the action (from ``opt``).
    - ``off_supply``: actuator derived from supply (``sup > off_supply``).
    - ``pump_endogenous``: the endogenous pump PI owns the circulation flow;
      no supply-derived binary actuator is emitted (the simulator regenerates
      the flow from the propagated plant state).
    - Internal PI / valve dynamics: the actuator is controlled internally by
      the plant; no actuator is included in the action (the simulator
      regenerates it from predicted temperatures).
    """
    if apply_all and (schedule is None or sp_model is None):
        raise ValueError("apply_all action mode requires schedule and sp_model")
    if valve_mode:
        off_supply = None
        explicit_actuator = False
    if pump_endogenous:
        # A supply-derived binary actuator would override the endogenous pump
        # PI and disable the endogenous model in the rollout's block simulate().
        off_supply = None

    def action_fn(opt, forecast, state):
        n_block = int(state.get("n_block", 1))
        k = int(state.get("k", 0)) + int(index_offset)
        limits = supply_limits(state) if callable(supply_limits) else supply_limits
        planned_sp = opt.get("sp")
        if apply_all and (mc.NC != 1 or mc.NZ != 1):
            raise ValueError("apply_all/lumped control requires a genuine one-zone optimizer model")

        if apply_all:
            # Lumped control: apply the planned mean through a common shift,
            # preserving zone-to-zone schedule differences (run_mpc semantics).
            # The action is for one complete FMU control interval, not one
            # 900 s model row.  Index that whole interval even when the final
            # scoring block is partial; the returned action is subsequently
            # sliced to state['n_block'].
            s_idx, comfort_s_idx, _ = _control_schedule_forecast_indices(
                k, control_substeps, len(schedule), control_substeps, "schedule")
            sp_full = np.array([schedule[i] for i in s_idx])
            sp_comfort_full = np.array([schedule[i] for i in comfort_s_idx])
            if forecast.get("official_command", forecast.get("score_map") is not None):
                full_lower = np.asarray(forecast["control_lower"], float)[0]
                full_upper = np.asarray(forecast["control_upper"], float)[0]
                if full_lower.shape != sp_full[0].shape \
                        or full_upper.shape != sp_full[0].shape:
                    raise ValueError("lumped official control band does not match the action zones")
            else:
                full_lower, full_upper = _control_band_intersection(
                    sp_full[0], sp_comfort_full[0])
            full_lower = full_lower + mc.THERMOSTAT_OFFSET
            full_upper = full_upper + mc.THERMOSTAT_OFFSET
            if planned_sp is None:
                sp_base = np.asarray(forecast.get("sp_base"), float)
                if sp_base.ndim != 2 or sp_base.shape[1] != 1 or not len(sp_base):
                    raise ValueError("lumped fallback requires an (time, 1) sp_base trajectory")
                shift = float(opt.get("shift_blocks", [0.0])[0])
                zoff = np.asarray(opt.get("decisions", {}).get("zoff", np.zeros(mc.NC)),
                                  float).ravel()
                if zoff.size != 1:
                    raise ValueError("lumped fallback requires exactly one zone offset")
                planned_mean = float(np.clip(
                    sp_base[0, 0] + shift + float(zoff[0]),
                    full_lower[0], full_upper[0]))
            else:
                planned_sp_arr = np.asarray(planned_sp, float)
                if planned_sp_arr.ndim != 2 or planned_sp_arr.shape[1] != 1 \
                        or not len(planned_sp_arr):
                    raise ValueError("lumped optimizer must return an (time, 1) setpoint trajectory")
                planned_mean = float(planned_sp_arr[0, 0])
            sp_now = _common_setpoint_command(sp_full[0], planned_mean,
                                             full_lower, full_upper)
        else:
            if planned_sp is None:
                sp_base = forecast.get("sp_base")
                shift = float(opt.get("shift_blocks", [0.0])[0])
                zoff = np.asarray(opt.get("decisions", {}).get("zoff", np.zeros(mc.NC)),
                                  float).ravel()
                planned_sp_arr = np.clip(
                    sp_base[0] + shift + zoff,
                    forecast["control_lower"][0] + mc.THERMOSTAT_OFFSET,
                    forecast["control_upper"][0] + mc.THERMOSTAT_OFFSET)
            else:
                planned_sp_arr = np.asarray(planned_sp, float)[0]
                planned_sp_arr = np.clip(
                    planned_sp_arr,
                    forecast["control_lower"][0] + mc.THERMOSTAT_OFFSET,
                    forecast["control_upper"][0] + mc.THERMOSTAT_OFFSET)
            sp_now = planned_sp_arr

        sup_now = float(np.clip(opt["sup"][0], *limits))
        sp_block = np.repeat(np.asarray(sp_now, float).reshape(1, -1), n_block, axis=0)
        sup_block = np.full(n_block, sup_now)
        action = {"sp": sp_block, "sup": sup_block}

        # Actuator semantics: explicit decision, supply-derived, or internal.
        if explicit_actuator and actuator_spec is not None and opt.get("actuator") is not None:
            action["actuator"] = np.full(n_block, float(opt["actuator"][0]))
        elif off_supply is not None:
            # Supply-derived on/off flow: never from a future measured value.
            action["actuator"] = (sup_block > float(off_supply) + 1e-6).astype(float)
        # Internal PI / valve dynamics: no actuator in the action; the
        # simulator regenerates it from predicted temperatures and the
        # propagated plant state.
        return action
    return action_fn


def make_policy_validation_callback(forecast_context, block_h=2):
    """Create a ``policy_validation`` callback for :func:`fit_with_gate`.

    ``forecast_context`` is a dict with the full forecast data:
    ``weather`` (list of per-step weather dicts), ``schedule`` (baseline
    setpoint schedule array), ``env`` (for ``price_average``), ``start_ident``
    (absolute start time of the identification/weather grid), ``n_h``,
    ``tail_n``, ``control_substeps``, ``supply_limits``, ``sp_model``,
    ``apply_all``, actuator/thermal/valve mode flags, etc.

    The returned callable has signature ``(p, plant, bundle) -> dict`` where
    ``bundle`` contains ``val`` (held-out target data), ``starts``, ``val_start``
    (offset mapping ``val`` indices to absolute weather/schedule rows), and
    ``forecast`` (the forecast context).  It delegates to
    :func:`mc.candidate_policy_rollout` with a forecast_fn that maps validation
    slice indices to absolute weather rows via ``val_start``.

    Measured sp/sup_sp/actuator_meas/Qrad are NEVER forecast inputs; they are
    scoring targets only (read from ``val`` by the rollout, never by the
    forecast_fn).

    The result keeps free-run ``errors`` for deployment/trajectory diagnostics
    and adds ``model_errors`` from action-matched, teacher-forced replay for a
    real validation bundle.  ``model_valid`` is false if that model metric
    cannot be computed; it is reported separately from free-run ``valid``.
    ``model_starts``/``model_segment_len`` cover all held-out model-validation
    segments, independently of the smaller free-run optimizer subset.
    """
    fc = dict(forecast_context or {})
    weather = fc.get("weather")
    schedule = fc.get("schedule")
    env = fc.get("env")
    start_ident = float(fc.get("start_ident", 0.0))
    n_h = int(fc.get("n_h", 0))
    tail_n = int(fc.get("tail_n", 0))
    control_substeps = int(fc.get("control_substeps", 1))
    supply_limits = fc.get("supply_limits", (20.0, 50.0))
    sp_model = fc.get("sp_model")
    apply_all = bool(fc.get("apply_all", False))
    actuator_spec = fc.get("actuator_spec")
    off_supply = fc.get("off_supply")
    explicit_actuator = bool(fc.get("explicit_actuator", False))
    fan_only = bool(fc.get("fan_only", False))
    valve_mode = bool(fc.get("valve_mode", False))
    if valve_mode:
        off_supply = None
        explicit_actuator = False
    thermal_plan = bool(fc.get("thermal_plan", False))
    thermal_price = fc.get("thermal_price")
    thermal_factor = float(fc.get("thermal_factor", 1.0))
    plant_ctx = fc.get("plant")
    no_supply = bool(fc.get("no_supply", False))
    official_comfort = bool(fc.get("official_comfort", False))
    official_year_start = fc.get("official_year_start")

    def deployment_limits(state):
        if not no_supply:
            return supply_limits
        value = state.get("plant", {}).get("supply_T0")
        if value is None or not np.isfinite(value):
            raise ValueError("no-supply rollout requires measured t_sup at the segment start")
        value = float(value)
        return (value, value)

    # The optimiser and the action extractor must use the same deployment
    # limits.  In particular, do not let optimise() fall back to its generic
    # 28--55 C default when the FMU declares a different supply range.
    optimise_options = dict(fc.get("optimise_options") or {})
    optimise_options["sup_limits"] = supply_limits

    if weather is None or schedule is None or env is None or sp_model is None:
        raise ValueError(
            "forecast_context must include weather, schedule, env and sp_model")
    if n_h < 1:
        raise ValueError("forecast_context n_h must be positive")

    def forecast_fn_factory(val_start):
        def forecast_fn(k, state, init):
            # Map validation slice index k to absolute weather/schedule row.
            abs_k = int(val_start) + int(k)
            limits = deployment_limits(state)
            idx = _forecast_indices(abs_k, n_h, len(weather), "weather")
            inp = {"T_o": np.array([weather[i]["t_out"] for i in idx]),
                   "T_att": np.array([weather[i]["t_out"] for i in idx]) + 3.0,
                   "S": np.clip([weather[i]["solar"] for i in idx], 0, None),
                   "I": np.array([float(np.sum(weather[i]["internal"])) for i in idx]),
                   "Qv": np.array([float(weather[i].get("Qv", 120.0)) for i in idx]),
                   "T_set_cool": np.array([float(np.mean(weather[i].get("t_set_cool", 24.0))) for i in idx]),
                   "T_set_cool_raw": np.array([float(np.mean(weather[i].get("t_set_cool_raw", weather[i].get("t_set_cool", 24.0)))) for i in idx])}
            _add_split_weather_inputs(inp, weather, idx)
            s_idx, comfort_s_idx, comfort_weight = _control_schedule_forecast_indices(
                abs_k, n_h, len(schedule), control_substeps, "schedule")
            sp_base = np.array([sp_model[i] for i in s_idx])
            sp_comfort = np.array([sp_model[i] for i in comfort_s_idx])
            sup_base = np.full(n_h, float(np.clip(38.0, *limits)))
            price = np.array([env.price_average(start_ident + abs_k * 900.0 + j * 900.0, 900.0)
                              for j in range(n_h)])
            # Tail forecast.
            tail_idx = _forecast_indices(abs_k + n_h, tail_n, len(weather), "weather tail")
            tail_s_idx, tail_comfort_s_idx, tail_comfort_weight = _control_schedule_forecast_indices(
                abs_k + n_h, tail_n, len(schedule), control_substeps, "schedule tail")
            tail_inp = {"T_o": np.array([weather[i]["t_out"] for i in tail_idx]),
                        "T_att": np.array([weather[i]["t_out"] for i in tail_idx]) + 3.0,
                        "S": np.clip([weather[i]["solar"] for i in tail_idx], 0, None),
                        "I": np.array([float(np.sum(weather[i]["internal"])) for i in tail_idx]),
                        "Qv": np.array([float(weather[i].get("Qv", 120.0)) for i in tail_idx]),
                        "T_set_cool": np.array([float(np.mean(weather[i].get("t_set_cool", 24.0))) for i in tail_idx]),
                        "T_set_cool_raw": np.array([float(np.mean(weather[i].get("t_set_cool_raw", weather[i].get("t_set_cool", 24.0)))) for i in tail_idx])}
            _add_split_weather_inputs(tail_inp, weather, tail_idx)
            tail_sp = np.array([sp_model[i] for i in tail_s_idx])
            tail_sp_comfort = np.array([sp_model[i] for i in tail_comfort_s_idx])
            tail_sup = np.full(tail_n, float(np.clip(38.0, *limits)))
            tail_price = np.array([env.price_average(start_ident + (abs_k + n_h + j) * 900.0, 900.0)
                                   for j in range(tail_n)])
            official_h = official_t = None
            if official_comfort:
                origin = _official_year_origin(env, start_ident, official_year_start)
                row_comfort_s_idx = _forecast_indices(
                    abs_k + 1.0, n_h, len(schedule), "schedule row comfort"
                )
                tail_row_comfort_s_idx = _forecast_indices(
                    abs_k + n_h + 1.0, tail_n, len(schedule), "schedule tail row comfort"
                )
                official_h = _official_band_fields(
                    env, s_idx, comfort_s_idx, start_ident, apply_all=apply_all,
                    year_start=origin, score_end_s_idx=row_comfort_s_idx,
                )
                official_h["comfort_guard_all_rows"] = True
                official_t = _official_band_fields(
                    env, tail_s_idx, tail_comfort_s_idx, start_ident, apply_all=apply_all,
                    year_start=origin, score_end_s_idx=tail_row_comfort_s_idx,
                )
                official_t["tail_comfort_guard_all_rows"] = True
            control_lower, control_upper = _control_band_intersection(sp_base, sp_comfort)
            forecast = {
                **inp,
                "sp_base": sp_base, "sup_base": sup_base,
                "pref": sp_comfort, "lower": sp_comfort - 1.0,
                "upper": sp_comfort + 3.0, "warm": sp_comfort + 3.0,
                "control_lower": control_lower, "control_upper": control_upper,
                # Legacy preference/warm tracking is retained; official score
                # bands, when enabled, are a separate per-signal view.
                "price_eff": price, "comfort_weight": comfort_weight,
                "control_substeps": int(control_substeps),
                "tail_n": tail_n, "tail_inp": tail_inp,
                "tail_sp": tail_sp, "tail_sup": tail_sup,
                "tail_price_eff": tail_price,
                "tail_pref": tail_sp_comfort, "tail_lower": tail_sp_comfort - 1.0,
                "tail_upper": tail_sp_comfort + 3.0, "tail_warm": tail_sp_comfort + 3.0,
                "tail_comfort_weight": tail_comfort_weight,
                "terminal_comfort_guard": True,
            }
            if official_h is not None:
                forecast.update(official_h)
                forecast.update({
                    "tail_lower": official_t["lower"],
                    "tail_upper": official_t["upper"],
                    "tail_score_lower": official_t["score_lower"],
                    "tail_score_upper": official_t["score_upper"],
                    "tail_comfort_guard_all_rows": official_t["tail_comfort_guard_all_rows"],
                })
            # An endogenous pump PI owns the circulation flow: never inject a
            # measured future actuator array or a supply-derived binary proxy
            # into the forecast, or the rollout's block simulate() would leave
            # the endogenous model.
            pump_active = bool(
                (state.get("plant") or {}).get("pump_pi") is not None
                or (plant_ctx or {}).get("pump_pi") is not None)
            if explicit_actuator and actuator_spec is not None and not pump_active:
                levels = actuator_spec.get("levels") or (
                    [0.0, 1.0] if actuator_spec.get("kind") == "binary"
                    else [0.0, 0.25, 0.5, 0.75, 1.0])
                initial_actuator = state.get("plant", {}).get("actuator0")
                if initial_actuator is None:
                    raise ValueError("explicit actuator rollout requires measured actuator_start")
                forecast["actuator"] = {
                    "base": np.full(n_h, float(initial_actuator)), "levels": levels}
                forecast["tail_actuator"] = np.full(tail_n, float(initial_actuator))
            if off_supply is not None and not pump_active:
                forecast["actuator_off_supply"] = off_supply
            if pump_active:
                # The FMU pump controller follows the baseline living-room
                # setpoint schedule (exogenous, independent of MPC
                # setpoint/supply overrides), not a constant and never a
                # measured future dataset value.  Provide the trajectory for
                # the horizon and the tail from the baseline schedule scan's
                # living-zone column, on the same interval-start rows as
                # sp_base/tail_sp; the core routes non-context forecast keys
                # into the simulator inputs and tail_* keys into the tail
                # inputs.
                pump_pi = ((state.get("plant") or {}).get("pump_pi")
                           or (plant_ctx or {}).get("pump_pi") or {})
                pump_zone = pump_pi.get("zone")
                if pump_zone is None:
                    raise ValueError("pump model active but the plant has no pump_pi zone")
                pump_zone = int(pump_zone)
                sp_base_arr = np.asarray(sp_base, float)
                tail_sp_arr = np.asarray(tail_sp, float)
                if sp_base_arr.ndim != 2 or sp_base_arr.shape[1] <= pump_zone:
                    raise ValueError("pump_pi zone does not match the schedule columns")
                forecast["pump_setpoint"] = sp_base_arr[:, pump_zone]
                forecast["tail_pump_setpoint"] = tail_sp_arr[:, pump_zone]
                # Bench-side tail routing that also works with cores that only
                # honour an explicit tail_inp dict (identical values).
                tail_inp["pump_setpoint"] = tail_sp_arr[:, pump_zone]
            if thermal_plan:
                th = (np.full(n_h, thermal_price) if thermal_price is not None
                      else price * thermal_factor)
                th_tail = (np.full(tail_n, thermal_price) if thermal_price is not None
                           else tail_price * thermal_factor)
                policy_plant = state.get("plant") or plant_ctx
                gas_eta = (float(policy_plant.get("heat_eta", 1.0))
                           if policy_plant is not None else 1.0)
                # q_loss is the constant pipe/standby loss (W) that plan_terms
                # adds when Qsrc does not already contain circuit losses.
                q_loss_w = _plant_q_loss_w(policy_plant)
                forecast.update(heat_carrier="gas", price_gas=th, gas_eta=gas_eta,
                                q_loss_w=q_loss_w, tail_price_gas=th_tail)
            return forecast
        return forecast_fn

    def policy_validation(p, plant, bundle):
        val = bundle["val"]
        starts = bundle["starts"]
        val_start = int(bundle["val_start"])
        rollout_optimise = None
        if no_supply:
            def rollout_optimise(sys, p, plant_arg, x0, d0, inp, sp_base, sup_base, ctx, **kwargs):
                # The core passes the segment plant; use its measured start
                # supply rather than the identification-episode constant.
                kwargs["sup_limits"] = deployment_limits({"plant": plant_arg})
                return mc.optimise(sys, p, plant_arg, x0, d0, inp, sp_base, sup_base, ctx, **kwargs)

        # The endogenous pump PI owns the circulation flow: the action
        # extractor must not emit a supply-derived binary actuator that would
        # override it and disable the endogenous model in the block simulate().
        pump_endogenous = bool(
            (plant or {}).get("pump_pi") is not None
            or (plant_ctx or {}).get("pump_pi") is not None)
        action_fn = make_first_mpc_action(
            supply_limits=(deployment_limits if no_supply else supply_limits),
            actuator_spec=actuator_spec,
            explicit_actuator=explicit_actuator, apply_all=apply_all,
            off_supply=off_supply, schedule=schedule,
            control_substeps=control_substeps, sp_model=sp_model,
            index_offset=val_start, valve_mode=valve_mode,
            pump_endogenous=pump_endogenous)
        forecast_fn = forecast_fn_factory(val_start)
        try:
            result = mc.candidate_policy_rollout(
                p, plant, val, starts, forecast_fn, action_fn,
                block_h=block_h, action_steps=control_substeps,
                horizon_steps=n_h, tail_steps=tail_n,
                segment_len=bundle.get("segment_len"),
                optimise_options=optimise_options,
                optimise_fn=rollout_optimise,
                measured_band=True,
                band_fn=lambda ctx, errors: _apply_measured_safe_band(
                    ctx, errors, control_pref=ctx["pref"]),
                apply_all=apply_all)
            # Keep the two questions separate.  ``errors`` remains the free-run
            # deployment trajectory; ``model_errors`` is the action-matched
            # teacher-forced model error used by the regression guard.  A
            # metric failure must not erase an otherwise valid free-run result.
            if result.get("valid", False) and isinstance(val, dict) and val:
                try:
                    result["model_errors"] = mc.measured_action_score(
                        p, plant, val, bundle.get("model_starts", starts),
                        L=bundle.get("model_segment_len", bundle.get("segment_len")))
                    result["model_valid"] = True
                    result["model_validation"] = "teacher_forced_measured_actions"
                except Exception as exc:  # noqa: BLE001
                    result["model_valid"] = False
                    result["model_errors"] = {
                        "rmse_Tz": float("nan"), "rmse_Q": float("nan"), "rmse_P": float("nan")}
                    result["model_validation_error"] = str(exc)
            return result
        except Exception as exc:  # noqa: BLE001
            # Fail closed: a boundary/forecast error marks the rollout invalid
            # rather than raising through the gate.
            return {"valid": False, "model_valid": False,
                    "errors": {"rmse_Tz": float("nan"), "rmse_Q": float("nan"), "rmse_P": float("nan")},
                    "records": [],
                    "validity_reasons": [f"rollout failed: {exc}"]}
    return policy_validation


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


def _physical_flow(data):
    """Return measured physical flow, never a compressor/fan command substitute."""
    role = data.get("actuator_role")
    if role == "fan_command":
        return data.get("fan_flow")
    if role == "source_command":
        return data.get("pump_flow")
    return data.get("actuator_meas", data.get("actuator"))


def _single_water_temp(data):
    """Return one usable water-temperature series (n,) for circuit regressions.

    Mixed/multi-tank topologies must never be averaged into a single
    temperature: independent tank temperatures are only usable per zone (the
    emitter fit handles that itself), never as one lumped series.  A single
    common supply channel (``t_sup``) is always acceptable.  Returns None when
    no usable channel exists.
    """
    topology = data.get("water_topology") or {}
    mixed = bool(topology) and not topology.get("supported_single_tank", True)
    tw = data.get("Tw")
    if tw is not None:
        arr = np.asarray(tw, float)
        if arr.size and np.isfinite(arr).any():
            if mixed and arr.ndim > 1 and arr.shape[1] > 1:
                tw = None           # independent tanks: never average them
            else:
                return (np.nanmean(arr, axis=1) if arr.ndim > 1
                        else arr.reshape(-1))
    ts = data.get("t_sup")
    if ts is not None:
        arr = np.asarray(ts, float).reshape(-1)
        if np.isfinite(arr).any():
            return arr
    return None


def fit_water_emitter(data, plant):
    """Fit emitter UA from measured water temperature, room temperature and heat.

    This uses only the identification split.  It is a physical regression
    Q = UA * flow_fraction * (T_water - T_room), not a case-specific threshold
    or an evaluation fit.  Legacy data use the scalar flow fraction; new
    twozone data use each emitter branch's own measured flow.  If water states
    are unavailable or insufficient, the caller retains the established
    emitter calibration.
    """
    out = dict(plant)
    # Channel-based gate (issue #55 P2): a mixed/multi-tank topology disables
    # the single-tank STORAGE state (the caller applies _disable_water_storage
    # for storage only), but this regression only needs a water temperature
    # that is per zone or a known common supply.  Independent tank temperatures
    # are never averaged or mapped onto zones.
    if not all(k in data for k in ("Tz_interval", "Qrad")):
        return out, {"available": False}
    topology = data.get("water_topology") or {}
    mixed = bool(topology) and not topology.get("supported_single_tank", True)
    tw_raw = data.get("Tw_zone")
    if tw_raw is None or not np.isfinite(np.asarray(tw_raw, float)).any():
        tw_raw = data.get("Tw")
    if mixed and tw_raw is not None:
        arr = np.asarray(tw_raw, float)
        if arr.ndim > 1 and arr.shape[1] > 1:
            tw_raw = None       # independent tanks: never average/map them
    if tw_raw is None or not np.isfinite(np.asarray(tw_raw, float)).any():
        # Some FMUs expose supply temperature but no water-volume state.
        # Supply temperature is an approximation of the emitter driving
        # temperature, not a replacement for a measured water mass; use it
        # only for the emitter regression and retain the measurement provenance.
        tw_raw = data.get("t_sup")
    if tw_raw is None:
        return out, {"available": False}
    tw = np.asarray(tw_raw, float)
    tz = np.asarray(data["Tz_interval"], float)
    q = mc.pad_q(data["Qrad"])
    if tw.ndim == 1:
        tw = tw[:, None]
    if tz.ndim == 1:
        tz = tz[:, None]
    if q.ndim == 1:
        q = q[:, None]
    if not (len(tw) == len(tz) == len(q)) or tz.shape[1] != q.shape[1]:
        return out, {"available": False}
    if tw.shape[1] == tz.shape[1]:
        delta = tw - tz
    elif tw.shape[1] == 1 and tz.shape[1] == q.shape[1]:
        # Broadcast only a known common supply.  Independent tank temperatures
        # must never be copied onto several rooms.
        topology = data.get("water_topology") or {}
        if topology and not topology.get("common_supply", False):
            return out, {"available": False, "reason": "water temperature is not a known common supply"}
        delta = tw - tz
    elif tz.shape[1] == 1 and q.shape[1] == 1:
        # Several radiator volumes for one lumped zone: use their mean water
        # temperature, matching the lumped room-temperature convention.
        delta = np.mean(tw, axis=1, keepdims=True) - tz
    else:
        return out, {"available": False}
    flow = _physical_flow(data)
    per_zone_flow = False
    if data.get("valve_flow") is not None:
        # New twozone recorders provide the physical flow of each emitter
        # branch.  Normalize by that branch's FMU design flow, never by the
        # total circulation-pump flow shared by both zones.
        raw_flow = np.asarray(data["valve_flow"], float)
        if raw_flow.ndim == 1:
            raw_flow = raw_flow[:, None]
        if raw_flow.shape[1] != q.shape[1]:
            return out, {"available": False,
                         "reason": "per-zone flow does not match the emitter channels"}
        metadata = data.get("valve_metadata") or {}
        nominal = metadata.get("nominal_zone_flow")
        cfg = mc._valve_dynamics(out)
        if nominal is None and cfg is not None:
            nominal = cfg.get("nominal_zone_flow")
        if nominal is None:
            return out, {"available": False, "reason": "per-zone flow requires FMU nominal_zone_flow"}
        nominal = np.asarray(nominal, float).reshape(-1)
        if nominal.size == 1:
            nominal = np.full(raw_flow.shape[1], float(nominal[0]))
        if nominal.size != raw_flow.shape[1] or np.any(nominal <= 0.0):
            return out, {"available": False, "reason": "invalid per-zone nominal flow"}
        flow = raw_flow / nominal
        per_zone_flow = True
    elif flow is not None:
        flow = np.asarray(flow, float)
        if flow.ndim > 1:
            flow = np.nanmean(flow, axis=1)
    ua, counts, ratios, r2_values, rejected = [], [], [], [], []
    prior_ua = list(out.get("UA", [])) + list(out.get("UA_p", []))
    if len(prior_ua) < q.shape[1]:
        prior_ua += [50.0] * (q.shape[1] - len(prior_ua))
    for z in range(q.shape[1]):
        d_z, q_z = delta[:, z], q[:, z]
        flow_z = flow[:, z] if per_zone_flow else flow
        mask = np.isfinite(d_z) & np.isfinite(q_z) & (d_z > 3.0) & (q_z > 50.0)
        if flow_z is not None:
            mask &= np.isfinite(flow_z) & (flow_z > 0.1)
            if data.get("w") is not None:
                mask &= np.asarray(data["w"], float) >= 0.9
        counts.append(int(mask.sum()))
        if mask.sum() < 20:
            ua.append(float(prior_ua[z]))
            continue
        x = d_z[mask]
        y = q_z[mask] / flow_z[mask] if flow_z is not None else q_z[mask]
        estimate = float(np.dot(x, y) / max(np.dot(x, x), 1e-9))
        residual = y - estimate * x
        sst = float(np.dot(y - np.mean(y), y - np.mean(y)))
        sse = float(np.dot(residual, residual))
        r2 = (1.0 - sse / sst if sst > 1e-9
              else (1.0 if sse <= 1e-9 else float("-inf")))
        # Do not turn an out-of-bounds or almost unexplained regression into
        # a physical parameter by clipping it.  The 0.3 R² rule is the same
        # usefulness criterion already used by fit_plant's emitter calibration.
        if (not np.isfinite(estimate) or estimate < 10.0 or estimate > 600.0
                or not np.isfinite(r2) or r2 <= 0.3):
            ua.append(float(prior_ua[z]))
            rejected.append({"zone": z, "ua_raw": estimate, "r2": r2})
            continue
        ua.append(estimate)
        ratios.append(float(np.median(y / x)))
        r2_values.append(float(r2))
    info = {"available": True, "n": counts, "ua": ua,
            "ratio_median": ratios, "r2": r2_values, "rejected": rejected}
    if per_zone_flow:
        info["per_zone_flow"] = True
    if ratios:
        out["UA"] = ua[:mc.NC]
        if len(ua) > mc.NC:
            out["UA_p"] = ua[mc.NC:]
        out["_water_emitter_fit"] = True
        info["partial"] = len(ratios) < q.shape[1]
    else:
        info["available"] = False
    return out, info


def fit_water_stooklijn(data, plant):
    """Fit the supply-water curve from identification water temperatures.

    The storage model needs a target water temperature, not automatically the
    actuator setpoint.  A positive outdoor coefficient is rejected like in the
    production plant fit (weather compensation must not heat when it gets warmer).
    """
    out = dict(plant)
    # Channel-based gate (issue #55 P2): a mixed/multi-tank topology disables
    # the single-tank STORAGE state (storage only, via _disable_water_storage
    # in the caller), but the supply-curve regression only needs sup_sp, T_o
    # and one usable water-temperature series (a single common supply or an
    # averaged single-circuit state - never independent tanks).
    if "sup_sp" not in data or "T_o" not in data:
        return out, {"available": False}
    tw = _single_water_temp(data)
    if tw is None:
        return out, {"available": False}
    sup = np.asarray(data["sup_sp"], float)
    t_out = np.asarray(data["T_o"], float)
    if not (len(tw) == len(sup) == len(t_out)):
        return out, {"available": False}
    mask = np.isfinite(tw) & np.isfinite(sup) & np.isfinite(t_out) & (tw > -50.0) & (tw < 150.0)
    flow = _physical_flow(data)
    if flow is not None:
        flow = np.asarray(flow, float)
        if flow.ndim > 1:
            flow = np.nanmean(flow, axis=1)
        mask &= np.isfinite(flow) & (flow > 0.1)
        if data.get("w") is not None:
            mask &= np.asarray(data["w"], float) >= 0.9
    if int(mask.sum()) < 20:
        return out, {"available": False}
    y = tw[mask]
    n_fit = int(mask.sum())
    X = np.column_stack([np.ones(n_fit), sup[mask], t_out[mask]])
    constant_supply = float(np.ptp(sup[mask])) < 1.0
    if constant_supply:
        # The supply slope is not identifiable from a constant input.  Keep
        # the physical unit slope, as in production fit_plant, rather than
        # accepting a spurious zero slope from a collinear regression.
        X_base = np.column_stack([np.ones(n_fit), t_out[mask]])
        c_base = np.linalg.lstsq(X_base, y - sup[mask], rcond=None)[0]
        coef = np.array([c_base[0], 1.0, c_base[1]])
    else:
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
    note = None
    if not np.all(np.isfinite(coef)) or coef[1] < 0.0 or coef[1] > 1.5:
        return out, {"available": False}
    if coef[2] > 0.0:
        # Same constraint as fit_plant: a positive outdoor coefficient is a
        # correlation in the identification window, not weather compensation.
        if constant_supply:
            c_base = np.linalg.lstsq(X_base, y - sup[mask], rcond=None)[0]
            coef = np.array([c_base[0], 1.0, 0.0])
        else:
            c0 = np.linalg.lstsq(X[:, :2], y, rcond=None)[0]
            coef = np.array([c0[0], c0[1], 0.0])
        note = "positive outdoor coefficient set to zero"
    pred = coef[0] + coef[1] * sup[mask] + coef[2] * t_out[mask]
    residual = pred - y
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    sst = float(np.dot(y - np.mean(y), y - np.mean(y)))
    sse = float(np.dot(residual, residual))
    r2 = (1.0 - sse / sst if sst > 1e-9
          else (1.0 if sse <= 1e-9 else float("-inf")))
    if not np.isfinite(r2) or r2 <= 0.3:
        return out, {"available": False, "rmse": rmse, "r2": r2,
                     "n": int(mask.sum()), "note": note,
                     "reason": "supply curve does not explain enough measured variation"}
    out["stooklijn"] = [float(v) for v in coef]
    out["_water_stooklijn_fit"] = True
    return out, {"available": True, "coefficients": [float(v) for v in coef],
                 "rmse": rmse, "r2": r2, "n": int(mask.sum()), "note": note}


def fit_heat_carrier(data, plant):
    """Identify fuel-input efficiency from measured source heat and fuel energy.

    ``Qsrc`` is heat entering the water/source circuit, while ``Qenergy`` is
    the KPI fuel/input channel.  A through-origin regression preserves the
    physical zero-fuel/zero-heat point.  Poorly explained or implausible fits
    are rejected rather than clipped into a apparently precise parameter.
    """
    out = dict(plant)
    info = {"available": False}
    if "Qenergy" not in data or "Qsrc" not in data:
        return out, info
    q_in = np.asarray(data["Qenergy"], float).ravel()
    q_out = np.asarray(data["Qsrc"], float).ravel()
    if q_in.size != q_out.size:
        return out, info
    mask = (np.isfinite(q_in) & np.isfinite(q_out)
            & (q_in > 100.0) & (q_out >= 0.0))
    if int(mask.sum()) < 10:
        return out, info
    x, y = q_in[mask], q_out[mask]
    denominator = float(np.dot(x, x))
    if denominator <= 0.0:
        return out, info
    eta_raw = float(np.dot(x, y) / denominator)
    if not np.isfinite(eta_raw) or not 0.2 <= eta_raw <= 1.05:
        return out, info
    eta = float(np.clip(eta_raw, 0.2, 1.0))
    residual = y - eta * x
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    sst = float(np.dot(y - np.mean(y), y - np.mean(y)))
    sse = float(np.dot(residual, residual))
    r2 = 1.0 - sse / sst if sst > 1.0e-9 else (1.0 if sse <= 1.0e-9 else float("-inf"))
    info.update(n=int(mask.sum()), eta=eta, eta_raw=eta_raw, rmse=rmse, r2=r2)
    if not np.isfinite(r2) or r2 <= 0.3:
        return out, info
    out["heat_eta"] = eta
    info["available"] = True
    return out, info


def fit_circuit_loss(data, plant):
    """Identify boiler-circuit losses for generic supply-actuator plants.

    For plants without water storage or a direct source model, ``simulate()``
    has no source energy balance at all: the objective gas axis then diverges
    from the KPI boiler input whenever supply and pump flow differ (issue
    #55).  The identified circuit loss

        L = Qsrc - sum(Qrad) = a + b * max(T_w - T_amb, 0) + c * flow_fraction

    closes that balance: ``simulate()`` emits Qsrc = emitted heat + L for this
    plant class, and the constant ``q_loss`` is not added again.  ``T_amb`` is
    the mean zone temperature (the same ambient convention as the storage
    loss), evaluated per identification row.

    ``Qsrc`` and ``Qrad`` are both measured in the identification dataset; the
    emitter-heat channel must cover every zone (including passive rooms), or
    the loss would silently absorb unmeasured passive emission.  All
    coefficients come from the training split only, with the same r2/bounds
    discipline as :func:`fit_water_emitter`: bad fits are rejected, never
    clipped into place.  Limitation: the algebraic Tw ignores transient
    charging energy, so L also absorbs part of the water-state transient.
    """
    # Unavailable fits return the ORIGINAL plant object (no copy), so callers
    # that keep plant identity when no fit changed anything are unaffected.
    info = {"available": False}
    if not mc.circuit_loss_eligible(plant):
        return plant, {"available": False,
                       "skipped": "plant class emits its own Qsrc (storage/source/coil/valve mode)"}
    if not all(k in data for k in ("Qsrc", "Qrad", "Tz_interval")):
        return plant, info
    q_src = np.asarray(data["Qsrc"], float).ravel()
    q_rad = np.asarray(data["Qrad"], float)
    if q_rad.ndim == 1:
        q_rad = q_rad[:, None]
    if q_rad.shape[1] != mc.NZ or q_rad.shape[0] != q_src.size:
        # The loss must be separated from the emitter heat of every zone; a
        # controlled-only channel would absorb unmeasured passive emission.
        return plant, {"available": False,
                       "reason": "emitter heat channel does not cover all zones"}
    q_emit = np.where(np.isfinite(q_rad).all(axis=1), q_rad.sum(axis=1), np.nan)
    loss = q_src - q_emit
    tw = _single_water_temp(data)
    if tw is None or tw.size != q_src.size:
        return plant, info
    tz = np.asarray(data["Tz_interval"], float)
    if tz.ndim == 1:
        tz = tz[:, None]
    if tz.shape[0] != q_src.size:
        return plant, info
    t_amb = np.nanmean(tz, axis=1)      # room-temperature ambient per row
    flow = _physical_flow(data)
    if flow is None:
        return plant, {"available": False, "reason": "no measured flow fraction channel"}
    flow = np.asarray(flow, float)
    if flow.ndim > 1:
        flow = np.nanmean(flow, axis=1)
    flow = flow.reshape(-1)
    if flow.size != q_src.size:
        return plant, info
    mask = (np.isfinite(loss) & np.isfinite(tw) & np.isfinite(t_amb)
            & np.isfinite(flow) & (q_emit >= 0.0))
    if data.get("w") is not None:
        w = np.asarray(data["w"], float).reshape(-1)
        if w.size == q_src.size:
            mask &= w >= 0.9            # same provenance mask as the water fits
    if int(mask.sum()) < 20:
        return plant, info
    if np.allclose(q_emit[mask], q_src[mask], rtol=1e-6, atol=1e-6):
        # A channel that duplicates the source heat carries no loss
        # information (L identically zero by construction), not a physical
        # zero-loss circuit: keep the established fallback branch.
        return plant, {"available": False,
                       "reason": "emitter heat channel duplicates the source heat"}
    d_t = np.maximum(tw[mask] - t_amb[mask], 0.0)
    X = np.column_stack([np.ones(int(mask.sum())), d_t, flow[mask]])
    y = loss[mask]
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    a, b, c = (float(v) for v in coef)
    pred = X @ coef
    residual = y - pred
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    sst = float(np.dot(y - np.mean(y), y - np.mean(y)))
    sse = float(np.dot(residual, residual))
    r2 = (1.0 - sse / sst if sst > 1e-9
          else (1.0 if sse <= 1e-9 else float("-inf")))
    # Bounds discipline like fit_water_emitter: reject instead of clipping.
    # Losses are non-negative, non-decreasing in the water-ambient difference,
    # and never negative inside the identification window.
    if (not np.all(np.isfinite(coef)) or a < 0.0 or b < 0.0
            or np.any(pred < -1e-9)
            or not np.isfinite(r2) or r2 <= 0.3):
        return plant, {"available": False, "rmse": rmse, "r2": r2,
                       "n": int(mask.sum()),
                       "reason": "circuit loss regression failed r2/bounds gates"}
    out = dict(plant)
    out["circuit_loss"] = [a, b, c]
    out["_circuit_loss_fit"] = True
    info.update(available=True, coefficients=[a, b, c], rmse=rmse, r2=r2,
                n=int(mask.sum()))
    return out, info


def fit_source_model(data, plant):
    """Fit a reduced-order heat-source model from source excitation.

    The model is used for single-zone cases with a direct heat-source actuator
    (for example the heat-pump compressor input) and a measured water state::

        q_rad  = c1*u + c2*u^2 + UA_emit * max(T_water - T_zone, 0) + q_off
        q_src  = d1*u + d2*u^2 + UA_src  * max(T_water - T_zone, 0)
        P_el   = p1*u + p2*u^2 + p_aux
        C*dT_water/dt = q_src - q_rad - losses

    ``u`` is the measured source command.  The water input ``q_src`` is
    reconstructed from the measured water balance, not assumed equal to the
    heat released to the room.  ``q_off`` is the off-state emitter baseline
    fitted from zero-command rows (warm pipes still emit at u=0); ``p_aux``
    is the auxiliary pump/fan electric constant that the KPI bills but the
    compressor-only Psrc channel does not capture.  All coefficients come
    from the identification split only; there are no evaluation-case
    thresholds.
    """
    out = dict(plant)
    info = {"available": False}
    if not _water_topology_supported(data):
        return _disable_water_storage(out), {"available": False, "skipped": "mixed/multi-tank water topology"}
    required = ("actuator", "Qrad", "Psrc", "Tw_start", "Tw_end", "water_mass",
                "Tz_interval")
    if not all(k in data for k in required):
        return out, info
    u = np.asarray(data.get("actuator_meas", data["actuator"]), float).ravel()
    q = mc.pad_q(data["Qrad"])
    tz = np.asarray(data["Tz_interval"], float)
    if tz.ndim == 1:
        tz = tz[:, None]
    tw0 = np.asarray(data["Tw_start"], float)
    tw1 = np.asarray(data["Tw_end"], float)
    mass = np.asarray(data["water_mass"], float)
    if tw0.ndim == 1:
        tw0 = tw0[:, None]
    if tw1.ndim == 1:
        tw1 = tw1[:, None]
    if mass.ndim == 1:
        mass = mass[:, None]
    if not (len(u) == len(q) == len(tz) == len(tw0) == len(tw1) == len(mass)):
        return out, info
    if q.shape[1] != 1 or tz.shape[1] != 1:
        return out, info
    tw0_m = np.nanmean(tw0, axis=1)
    tw1_m = np.nanmean(tw1, axis=1)
    tw_m = 0.5 * (tw0_m + tw1_m)
    tz_m = tz[:, 0]
    dt = np.asarray(data.get("dt_s", 900.0), float)
    if dt.ndim == 0:
        dt = np.full(len(u), float(dt))
    capacity = np.nansum(mass, axis=1) * 4186.0       # J/K, water cp
    q_src = q[:, 0] + capacity * (tw1_m - tw0_m) / np.maximum(dt, 1.0)
    p_el = np.asarray(data["Psrc"], float).ravel()
    delta = np.maximum(tw_m - tz_m, 0.0)
    w = np.asarray(data.get("w", np.ones(len(u))), float).ravel()
    mask = (np.isfinite(u) & np.isfinite(q[:, 0]) & np.isfinite(q_src)
            & np.isfinite(p_el) & np.isfinite(delta) & np.isfinite(capacity)
            & (capacity > 0.0) & (w > 0.0))
    if int(mask.sum()) < 20:
        return out, info
    u, qv, qs, pv, dv, wv = (u[mask], q[mask, 0], q_src[mask], p_el[mask],
                             delta[mask], w[mask])
    sw = np.sqrt(wv)
    # Some direct-source FMUs close the complete heat/water path at zero
    # compressor command.  Infer that event semantics only from unambiguous
    # identification rows; never impose it on a plant that still emits or
    # exchanges water heat at zero command.
    zero = np.abs(u) <= 1.0e-8
    water_change = (tw1_m - tw0_m)[mask]
    off_gate = bool(
        np.count_nonzero(zero) >= 2
        and np.all(np.abs(qv[zero]) <= 1.0e-6)
        and np.all(np.abs(pv[zero]) <= 1.0e-6)
        and np.all(np.abs(qs[zero]) <= 1.0e-6)
        and np.all(np.abs(water_change[zero]) <= 1.0e-6)
    )
    out["source_off_gate"] = off_gate

    def wls(X, y):
        return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]

    def monotone_wls(X, y):
        """Weighted nonnegative fit with a monotone quadratic on [0, 1].

        Write the polynomial as ``a*(u-u²/2) + b*(u²/2)``.  Nonnegative
        ``a`` and ``b`` are exactly its derivatives at zero and one, so the
        result is nonnegative and monotone over the whole deployable input
        range.  Unlike rejecting a concave fit and falling back to a line,
        this retains the measured curvature without sacrificing physics.
        Any additional columns (for example the emitter delta term) are also
        constrained nonnegative.
        """
        from scipy.optimize import nnls
        u = X[:, 0]
        u2 = X[:, 1]
        Z = np.column_stack([u - 0.5 * u2, 0.5 * u2, X[:, 2:]])
        coef, _ = nnls(Z * sw[:, None], y * sw)
        out = np.empty(X.shape[1], float)
        out[0] = coef[0]
        out[1] = 0.5 * (coef[1] - coef[0])
        out[2:] = coef[2:]
        return out

    # Heat released to the zone: monotone source polynomial plus a physical
    # emitter term.  The off-state gate is handled separately in simulate().
    Xq = np.column_stack([u, u * u, dv])
    cq = monotone_wls(Xq, qv)
    ua_emit = float(np.clip(cq[2], 0.0, 600.0))
    cq[2] = ua_emit
    # Heat input to the water from the same energy balance.  A small positive
    # water-temperature coefficient is allowed, but it must stay below the
    # emitter coefficient so the water/room equilibrium is stable.
    Xs = np.column_stack([u, u * u, dv])
    cs = monotone_wls(Xs, qs)
    ua_src = float(np.clip(cs[2], 0.0, 0.8 * ua_emit))
    cs[2] = ua_src
    # Electrical power: monotone quadratic through the origin, so compressor
    # off is exactly zero electrical power without discarding concavity.
    cp = monotone_wls(np.column_stack([u, u * u]), pv)
    # Off-state emitter heat: residual heat at zero compressor command that
    # the water/room delta term does not explain.  The FMU may still emit
    # heat from warm pipes/emitters at u=0 even when the water/room
    # difference is zero; fit this baseline from the zero-command
    # identification rows instead of forcing it to zero.
    if np.count_nonzero(zero) > 0:
        q_off = float(np.mean(qv[zero] - ua_emit * dv[zero]))
        q_off = max(q_off, 0.0)  # physically nonnegative
    else:
        q_off = 0.0
    # Aux-electric constant: auxiliary pump/fan electric power that the KPI
    # bills (p_hp + p_pump + p_ele) but the compressor-only Psrc channel does
    # not capture.  At u=0 the compressor is off but the circulation pump may
    # still run (aux_on).  Pelec - Psrc isolates the aux channels.
    p_aux = 0.0
    if "Pelec" in data:
        pelec_full = np.asarray(data["Pelec"], float).ravel()
        if len(pelec_full) == len(mask):
            p_aux_series = pelec_full[mask] - pv  # pv = Psrc[mask]
            if np.count_nonzero(zero) > 0 and np.all(np.isfinite(p_aux_series[zero])):
                p_aux = max(float(np.mean(p_aux_series[zero])), 0.0)
    out["source_q"] = [float(cq[0]), float(cq[1]), ua_emit]
    out["source_input_q"] = [float(cs[0]), float(cs[1]), ua_src]
    out["source_p"] = [float(cp[0]), float(cp[1])]
    out["source_q_off"] = q_off
    out["source_p_aux"] = p_aux
    out["storage_c"] = float(np.median(capacity[mask]))
    out["storage_T0"] = float(tw0_m[mask][0])
    out["storage_ua"] = float(out.get("storage_ua", 0.0) or 0.0)
    out["_source_fit"] = True
    pred_q = Xq @ cq
    pred_s = Xs @ cs
    pred_p = np.column_stack([u, u * u]) @ cp
    info = {"available": True, "n": int(mask.sum()),
            "source_q": out["source_q"], "source_input_q": out["source_input_q"],
            "source_p": out["source_p"], "storage_c": out["storage_c"],
            "source_q_off": q_off, "source_p_aux": p_aux,
            "source_off_gate": off_gate, "off_rows": int(np.count_nonzero(zero)),
            "rmse_q": float(np.sqrt(np.average((pred_q - qv) ** 2, weights=wv))),
            "rmse_qsrc": float(np.sqrt(np.average((pred_s - qs) ** 2, weights=wv))),
            "rmse_p": float(np.sqrt(np.average((pred_p - pv) ** 2, weights=wv)))}
    return out, info


def fit_coil_model(data, plant):
    """Fit the direct-air FCU coil signal from fan/setpoint excitation.

    ``fcu_oveTSup_y`` is a coil supply *setpoint signal*, not a physical water
    state: it can sit at its limits while the fan is off.  With the fan on the
    heat release is ``UA * max(T_coil_setpoint - T_zone, 0)``.  The setpoint is
    an algebraic function of zone setpoint and outdoor temperature, clipped to
    the observed physical range.  All parameters come from the identification
    split only.
    """
    out = dict(plant)
    info = {"available": False}
    if not _water_topology_supported(data):
        return _disable_water_storage(out), {"available": False, "skipped": "mixed/multi-tank water topology"}
    required = ("actuator", "Qrad", "Tw_end", "Tz_interval", "sp", "T_o")
    if not all(k in data for k in required):
        return out, info
    physical_flow = _physical_flow(data)
    if physical_flow is None:
        return out, info
    u = np.asarray(physical_flow, float).ravel()
    q = mc.pad_q(data["Qrad"])
    tz = np.asarray(data["Tz_interval"], float)
    tw1 = np.asarray(data["Tw_end"], float)
    sp = np.asarray(data["sp"], float)
    t_out = np.asarray(data["T_o"], float)
    if tz.ndim == 1:
        tz = tz[:, None]
    if tw1.ndim == 1:
        tw1 = tw1[:, None]
    if sp.ndim == 1:
        sp = sp[:, None]
    if not (len(u) == len(q) == len(tz) == len(tw1) == len(sp) == len(t_out)):
        return out, info
    if q.shape[1] != 1 or tz.shape[1] != 1 or sp.shape[1] != 1:
        return out, info
    tw1_m = np.nanmean(tw1, axis=1)
    tz_m = tz[:, 0]
    sp_m = sp[:, 0]
    delta = tw1_m - tz_m
    w = np.asarray(data.get("w", np.ones(len(u))), float).ravel()
    on = u > 0.1
    settled = w >= 0.9
    mask_ua = on & settled & np.isfinite(delta) & np.isfinite(q[:, 0]) & (delta > 1.0) & (q[:, 0] > 50.0)
    if int(mask_ua.sum()) < 20:
        return out, info
    ua = float(np.clip(np.median(q[mask_ua, 0] / delta[mask_ua]), 10.0, 2000.0))
    off_settled = (~on) & settled & np.isfinite(tw1_m)
    t_min = float(np.median(tw1_m[off_settled])) if int(off_settled.sum()) else float(np.min(tw1_m))
    t_max = float(np.max(tw1_m[on & np.isfinite(tw1_m)])) if int((on & np.isfinite(tw1_m)).sum()) else t_min + 20.0
    mask_target = on & settled & np.isfinite(tw1_m) & np.isfinite(sp_m) & np.isfinite(t_out)
    if int(mask_target.sum()) < 20:
        return out, info
    X = np.column_stack([np.ones(int(mask_target.sum())), sp_m[mask_target], t_out[mask_target]])
    y = tw1_m[mask_target]
    sw = np.sqrt(w[mask_target])
    coef = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    if not np.all(np.isfinite(coef)) or coef[1] < 0.0:
        return out, info
    if coef[2] > 0.0:
        # Weather compensation must not heat when it gets warmer outside.
        coef2 = np.linalg.lstsq(X[:, :2] * sw[:, None], y * sw, rcond=None)[0]
        coef = np.array([coef2[0], coef2[1], 0.0])
    target = np.clip(coef[0] + coef[1] * sp_m + coef[2] * t_out, t_min, t_max)
    pred_q = ua * np.maximum(target - tz_m, 0.0) * on
    out["coil_ua"] = ua
    out["coil_target"] = [float(coef[0]), float(coef[1]), float(coef[2])]
    out["coil_min"] = t_min
    out["coil_max"] = t_max
    out["_coil_fit"] = True
    info = {"available": True, "n_ua": int(mask_ua.sum()), "n_target": int(mask_target.sum()),
            "coil_ua": ua, "coil_target": out["coil_target"], "coil_min": t_min, "coil_max": t_max,
            "rmse_q": float(np.sqrt(np.average((pred_q[mask_ua] - q[mask_ua, 0]) ** 2,
                                               weights=w[mask_ua]))),
            "rmse_target_on": float(np.sqrt(np.average((target[mask_target] - y) ** 2,
                                                       weights=w[mask_target])))}
    return out, info


def fit_cooling_pi_model(data, plant):
    """Validate and attach the non-reverse-acting cooling PI and supply map.

    The FMU's cooling error is measurement minus setpoint (unlike the heating
    error), and its supply map has a negative gain.  The fan command is the
    limited sum of the heating and cooling PI outputs.
    """
    out = dict(plant)
    info = {"available": False}
    required = ("coo_integral_start", "coo_integral_end", "coo_output_start", "coo_output_end",
                "coo_k", "coo_ti", "coo_ymin", "coo_ymax", "coo_offset", "coo_gain",
                "coo_t_min", "coo_t_max", "t_set_cool", "Qrad", "Tz_interval", "sp",
                "Tw_end", "dt_s")
    if not all(k in data for k in required) or "fcu_pi" not in plant:
        return out, info

    def arr(name):
        return np.asarray(data[name], float).ravel()

    def param(name, default=np.nan):
        if name not in data:
            return default
        values = arr(name)
        return float(np.nanmedian(values)) if np.isfinite(values).any() else default

    ci0, ci1 = arr("coo_integral_start"), arr("coo_integral_end")
    cy0, cy1 = arr("coo_output_start"), arr("coo_output_end")
    n = len(ci0)
    if not all(len(arr(k)) == n for k in ("coo_integral_end", "coo_output_start", "coo_output_end")):
        return out, info
    ck, cti = param("coo_k"), param("coo_ti")
    cni = param("coo_ni", 0.9)
    cymin, cymax = param("coo_ymin"), param("coo_ymax")
    if (not all(np.isfinite(v) for v in (ck, cti, cni, cymin, cymax))
            or ck <= 0.0 or cti <= 0.0 or cni <= 0.0):
        return out, info
    dt = np.asarray(data["dt_s"], float).ravel()
    if len(dt) != n:
        return out, info
    tz = np.asarray(data["Tz_interval"], float)
    tz0 = np.asarray(data.get("Tz", data["Tz_interval"]), float)
    tz1 = np.asarray(data.get("Tz_end", data["Tz_interval"]), float)
    if tz0.ndim == 1:
        tz0 = tz0[:, None]
    if tz1.ndim == 1:
        tz1 = tz1[:, None]
    tz0_m, tz1_m = np.nanmean(tz0, axis=1), np.nanmean(tz1, axis=1)
    tset = arr("t_set_cool")
    if len(tset) != n:
        return out, info
    # Recorded cooling PI setpoint/measurement are in degC.  Fall back to the
    # zone and schedule channels for older captures.
    cs0 = arr("coo_setpoint_start") if "coo_setpoint_start" in data else np.full(n, np.nan)
    cs1 = arr("coo_setpoint_end") if "coo_setpoint_end" in data else np.full(n, np.nan)
    cm0 = arr("coo_measurement_start") if "coo_measurement_start" in data else np.full(n, np.nan)
    cm1 = arr("coo_measurement_end") if "coo_measurement_end" in data else np.full(n, np.nan)
    ce0 = np.where(np.isfinite(cs0) & np.isfinite(cm0), cm0 - cs0, tz0_m - tset)
    ce1 = np.where(np.isfinite(cs1) & np.isfinite(cm1), cm1 - cs1, tz1_m - tset)
    cemean = 0.5 * (ce0 + ce1)
    ci_pred1 = np.array([
        mc.pi_step(cemean[j], ci0[j], dt[j], ck, cti, cymin, cymax, cni)[0]
        for j in range(n)
    ])
    cy_pred0 = np.clip(ck * (ce0 + ci0), cymin, cymax)
    cy_pred1 = np.clip(ck * (ce1 + ci_pred1), cymin, cymax)

    offset, raw_gain = param("coo_offset"), param("coo_gain")
    reverse = bool(param("coo_reverse", 1.0)) if "coo_reverse" in data else True
    # ControlToTemperature stores a positive THig-TLow gain and applies the
    # reverse action in its output adder.  The simulation uses one signed map.
    gain = -abs(raw_gain) if reverse else abs(raw_gain)
    t_min, t_max = param("coo_t_min"), param("coo_t_max")
    if not all(np.isfinite(v) for v in (offset, gain, t_min, t_max)) or t_min > t_max:
        return out, info
    supply_pred = np.clip(offset + gain * cy1, t_min, t_max)
    actual_supply = (arr("supply_control_end") if "supply_control_end" in data
                     else np.full(n, np.nan))
    mode_end = arr("cooling_mode_end") if "cooling_mode_end" in data else np.zeros(n)
    mask_supply = (mode_end > 0.5) & np.isfinite(actual_supply) & np.isfinite(supply_pred)
    supply_rmse = (float(np.sqrt(np.mean((supply_pred[mask_supply] - actual_supply[mask_supply]) ** 2)))
                   if mask_supply.any() else np.nan)

    # Validate the limited sum of both PI outputs against the FMU fan command.
    hi0, hi1 = arr("pi_integral_start"), arr("pi_integral_end")
    hk, hti = param("pi_k"), param("pi_ti")
    hni = param("pi_ni", 0.9)
    hymin, hymax = param("pi_ymin"), param("pi_ymax")
    sp = np.asarray(data["sp"], float)
    if sp.ndim == 1:
        sp = sp[:, None]
    sp_m = np.nanmean(sp, axis=1)
    he0, he1 = sp_m - tz0_m, sp_m - tz1_m
    hi_pred1 = np.array([
        mc.pi_step(0.5 * (he0[j] + he1[j]), hi0[j], dt[j], hk, hti, hymin, hymax, hni)[0]
        for j in range(n)
    ])
    hy_pred0 = np.clip(hk * (he0 + hi0), hymin, hymax)
    hy_pred1 = np.clip(hk * (he1 + hi_pred1), hymin, hymax)
    fan_pred0 = np.clip(hy_pred0 + cy_pred0, 0.0, 1.0)
    fan_pred1 = np.clip(hy_pred1 + cy_pred1, 0.0, 1.0)
    fan_rmse = np.nan
    if "fan_control_start" in data and "fan_control_end" in data:
        fan0, fan1 = arr("fan_control_start"), arr("fan_control_end")
        fan_rmse = float(np.sqrt(np.nanmean(np.concatenate([fan_pred0 - fan0, fan_pred1 - fan1]) ** 2)))

    cool = {"k": ck, "ti": cti, "ni": cni, "ymin": cymin, "ymax": cymax,
            "offset": offset, "gain": gain, "t_min": t_min, "t_max": t_max}
    out["fcu_pi"] = dict(plant["fcu_pi"])
    out["fcu_pi"]["cool"] = cool
    output_error = np.concatenate([cy_pred0 - cy0, cy_pred1 - cy1])
    info = {"available": True, "n": int(n), "k": ck, "ti": cti, "ni": cni,
            "ymin": cymin, "ymax": cymax, "offset": offset, "gain": gain,
            "t_min": t_min, "t_max": t_max,
            "rmse_pi_output": float(np.sqrt(np.nanmean(output_error ** 2))),
            "rmse_pi_integral": float(np.sqrt(np.nanmean((ci_pred1 - ci1) ** 2))),
            "rmse_supply": supply_rmse, "rmse_fan": fan_rmse}
    return out, info


def _cooling_cop_ratios(data):
    """Return eligible raw ``Qcool / Pcool`` ratios, or ``None`` if unusable.

    The eligibility rule is shared by training and holdout: finite thermal and
    electric channels, ``Qcool > 50 W``, ``Pcool > 0.1 W`` and positive trust
    weight.  No clipping or median filtering happens here, so the separate
    probe validation can reject raw outliers instead of hiding them.
    """
    if data is None or "Qcool" not in data or "Pcool" not in data:
        return None
    try:
        qc = np.asarray(data["Qcool"], float).ravel()
        pc = np.asarray(data["Pcool"], float).ravel()
        w = np.asarray(data.get("w", np.ones(qc.size)), float).ravel()
    except (TypeError, ValueError):
        return None
    n = qc.size
    if n == 0 or pc.size != n or w.size != n:
        return None
    mask = np.isfinite(qc) & np.isfinite(pc) & (qc > 50.0) & (pc > 0.1) & (w > 0.0)
    if not mask.any():
        return None
    ratios = qc[mask] / pc[mask]
    if not np.all(np.isfinite(ratios)) or np.any(ratios <= 0.0):
        return None
    return ratios


def _cooling_cop_estimate(data):
    """Return the raw median COP and eligible row count for main-data fitting."""
    ratios = _cooling_cop_ratios(data)
    if ratios is None:
        return float("nan"), 0
    return float(np.median(ratios)), int(ratios.size)


def _set_cooling_cop(out, info, cop, count, source=None):
    """Attach a valid scalar COP without disturbing the prior on bad data."""
    if not count or not math.isfinite(float(cop)):
        return
    out["cool_cop"] = float(cop)
    if isinstance(out.get("fcu_pi"), dict):
        # ``out`` may be a shallow copy of the prior plant.  Do not mutate its
        # nested controller dictionary through aliasing.
        out["fcu_pi"] = dict(out["fcu_pi"])
        out["fcu_pi"]["cool_cop"] = float(cop)
    info["n_cool"] = int(count)
    if source is not None:
        info["cooling_cop_source"] = source


def _apply_validated_cooling_cop(plant, info, cop, count):
    """Return ``(candidate, info, pre_fallback_reference)`` for a validated COP.

    The caller must already have passed ``_validate_cooling_cop``.  Keeping the
    reference copy here makes the matched policy A/B explicit and prevents a
    shallow nested ``fcu_pi`` dictionary from being mutated in the input plant.
    """
    if cop is None or not count or not math.isfinite(float(cop)):
        return plant, info, None
    reference = dict(plant)
    if isinstance(plant.get("fcu_pi"), dict):
        reference["fcu_pi"] = dict(plant["fcu_pi"])
    candidate = dict(plant)
    _set_cooling_cop(candidate, info, cop, count, source="validated_algebraic_cop_probe")
    return candidate, info, reference


def _validate_cooling_cop(train, val):
    """Validate a separate algebraic COP probe on its chronological holdout.

    This is parameter recovery from the FMU's algebraic thermal/electric
    relation, not independent steady-state or deployment validation.  Require
    at least five eligible raw ratios in each split (the same global minimum
    scale used by the existing heat-efficiency fit), finite positive ratios in
    the physical COP range, and raw train/holdout median agreement within a
    global 10% consistency bound.  Transition rows may inform this algebraic
    calibration, but are never deployment evidence.
    """
    train_ratios = _cooling_cop_ratios(train)
    val_ratios = _cooling_cop_ratios(val)
    train_n = 0 if train_ratios is None else int(train_ratios.size)
    val_n = 0 if val_ratios is None else int(val_ratios.size)
    train_cop = float("nan") if train_ratios is None else float(np.median(train_ratios))
    val_cop = float("nan") if val_ratios is None else float(np.median(val_ratios))
    info = {
        "available": False,
        "method": "algebraic_interval_ratio_identification_only",
        "train_cop": train_cop,
        "train_rows": train_n,
        "validation_cop": val_cop,
        "validation_rows": val_n,
    }
    if train_ratios is None or val_ratios is None or not train_n or not val_n:
        info["error"] = "cooling_cop_holdout_unavailable"
        return None, info
    if train_n < 5 or val_n < 5:
        info["error"] = "cooling_cop_insufficient_rows"
        return None, info
    if any(np.any((ratios < 1.0) | (ratios > 10.0))
           for ratios in (train_ratios, val_ratios)):
        info["error"] = "cooling_cop_out_of_range"
        return None, info
    if not np.isclose(train_cop, val_cop, rtol=0.10, atol=0.0):
        info["error"] = "cooling_cop_holdout_mismatch"
        return None, info
    info["available"] = True
    return train_cop, info


def fit_fcu_pi_model(data, plant, cooling_data=None):
    """Identify the FCU's LimPID controller and its coil supply/heat maps.

    The controller equations are read from the FMU, not approximated by a
    case-specific thermostat curve.  In particular, anti-windup is
    ``dI/dt = (error + (y-u)/(k*Ni))/Ti`` and the coil supply is
    ``clip(offset + gain*y, t_min, t_max)``.  Endpoint temperatures are used
    for the controller; interval-average temperatures are used for heat.
    """
    out = dict(plant)
    info = {"available": False, "n_cool": 0}
    # Main-data COP remains an algebraic calibration and is available even
    # when the heating trajectory fit cannot be produced.  A separate probe is
    # deliberately not accepted here: fit_with_gate must validate its
    # chronological holdout before applying that fallback.
    main_cop, main_n = _cooling_cop_estimate(data)
    if main_n:
        _set_cooling_cop(out, info, float(np.clip(main_cop, 1.0, 10.0)), main_n)
    if not _water_topology_supported(data):
        info["skipped"] = "mixed/multi-tank water topology"
        return _disable_water_storage(out), info
    required = ("pi_integral_start", "pi_integral_end", "pi_output_start", "pi_output_end",
                "pi_k", "pi_ti", "pi_ymin", "pi_ymax", "Qrad", "Tz_interval", "sp",
                "Tw_end", "dt_s", "actuator")
    if not all(k in data for k in required):
        return out, info

    def arr(name):
        return np.asarray(data[name], float).ravel()

    def param(name):
        if name not in data:
            return np.nan
        values = arr(name)
        return float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan

    i0, i1 = arr("pi_integral_start"), arr("pi_integral_end")
    y0, y1 = arr("pi_output_start"), arr("pi_output_end")
    k, ti = param("pi_k"), param("pi_ti")
    ni = param("pi_ni")
    if not np.isfinite(ni):
        ni = 0.9  # Buildings LimPID default; the air FMU records its actual value.
    ymin, ymax = param("pi_ymin"), param("pi_ymax")
    if (not all(np.isfinite(v) for v in (k, ti, ni, ymin, ymax))
            or k <= 0.0 or ti <= 0.0 or ni <= 0.0):
        return out, info
    # This model is explicitly single-zone.  Do not pad with the module-global
    # NZ: fitting helpers are also used by tests and by other house configs.
    q = np.asarray(data["Qrad"], float)
    if q.ndim == 1:
        q = q[:, None]
    tz = np.asarray(data["Tz_interval"], float)
    tw = np.asarray(data["Tw_end"], float)
    tw_heat = np.asarray(data.get("Tw", data["Tw_end"]), float)
    sp = np.asarray(data["sp"], float)
    if tz.ndim == 1:
        tz = tz[:, None]
    if tw.ndim == 1:
        tw = tw[:, None]
    if tw_heat.ndim == 1:
        tw_heat = tw_heat[:, None]
    if sp.ndim == 1:
        sp = sp[:, None]
    tz_start = np.asarray(data.get("Tz", data["Tz_interval"]), float)
    if tz_start.ndim == 1:
        tz_start = tz_start[:, None]
    if "Tz_end" in data:
        tz_end = np.asarray(data["Tz_end"], float)
        if tz_end.ndim == 1:
            tz_end = tz_end[:, None]
    else:
        # Backwards-compatible datasets: the next start row is the endpoint;
        # the final row has no successor and uses its start value.
        tz_end = np.vstack([tz_start[1:], tz_start[-1:]])
    n = len(i0)
    if not (len(q) == len(tz) == len(tw) == len(tw_heat) == len(sp) == len(tz_start) == len(tz_end) == n):
        return out, info
    if q.shape[1] != 1 or tz.shape[1] != 1 or sp.shape[1] != 1:
        return out, info
    tz_m = tz[:, 0]
    tz0_m = np.nanmean(tz_start, axis=1)
    tz1_m = np.nanmean(tz_end, axis=1)
    tw_m = np.nanmean(tw, axis=1)
    tw_heat_m = np.nanmean(tw_heat, axis=1)
    sp_m = sp[:, 0]
    dt_raw = np.asarray(data["dt_s"], float)
    dt = np.full(n, float(dt_raw)) if dt_raw.ndim == 0 else dt_raw.ravel()
    if len(dt) != n:
        return out, info
    w = np.asarray(data.get("w", np.ones(n)), float).ravel()
    command_meas = np.asarray(data.get("actuator_meas", data["actuator"]), float).ravel()
    if data.get("actuator_role") == "fan_command" and "fan_flow" not in data:
        # A fan command is not a measured flow; do not turn it into one.
        heat_flow_meas = np.full(n, np.nan)
    else:
        heat_flow_meas = np.asarray(data.get("fan_flow", command_meas), float).ravel()
    on = heat_flow_meas > 0.01
    if len(w) != n or len(command_meas) != n or len(heat_flow_meas) != n:
        return out, info
    error0 = sp_m - tz0_m
    error1 = sp_m - tz1_m
    error_mean = 0.5 * (error0 + error1)
    y_pred0 = np.clip(k * (error0 + i0), ymin, ymax)
    # A mean endpoint error is a zero-order-hold approximation of the continuous
    # FMU trajectory; pi_step integrates the saturated dynamics exactly over dt.
    i_pred1 = np.array([
        mc.pi_step(error_mean[j], i0[j], dt[j], k, ti, ymin, ymax, ni)[0]
        for j in range(n)
    ])
    y_pred1 = np.clip(k * (error1 + i_pred1), ymin, ymax)

    # The FMU's heaTem block supplies these values directly.  The regression
    # fallback keeps older identification datasets usable without inventing a
    # setpoint-dependent supply law.
    offset = param("pi_offset")
    gain = param("pi_gain")
    t_min = param("pi_t_min")
    t_max = param("pi_t_max")
    mask_supply = (np.isfinite(tw_m) & np.isfinite(y1) & (y1 > 0.02) & (y1 < 0.98))
    if ((not np.isfinite(offset) or not np.isfinite(gain)) and int(mask_supply.sum()) >= 3
            and float(np.ptp(y1[mask_supply])) > 1e-6):
        coef = np.linalg.lstsq(np.column_stack([np.ones(int(mask_supply.sum())), y1[mask_supply]]),
                               tw_m[mask_supply], rcond=None)[0]
        if not np.isfinite(offset):
            offset = float(coef[0])
        if not np.isfinite(gain):
            gain = float(coef[1])
    finite_tw = tw_m[np.isfinite(tw_m)]
    if not np.isfinite(offset) or not np.isfinite(gain) or gain < 0.0:
        return out, info
    if not np.isfinite(t_min):
        t_min = min(float(offset), float(np.min(finite_tw)) if len(finite_tw) else float(offset))
    if not np.isfinite(t_max):
        t_max = max(float(offset) + gain * ymax,
                    float(np.max(finite_tw)) if len(finite_tw) else float(offset) + gain * ymax)
    if t_min > t_max:
        return out, info

    t_sup_meas = np.clip(offset + gain * y1, t_min, t_max)
    # The FCU is an air heater/cooler, not a one-way radiator.  When supply
    # air is colder than the room, the same flow extracts heat.  Fit the signed
    # thermal relation on both heating and cooling intervals.
    delta = tw_heat_m - tz_m
    mask_ua = (on & (heat_flow_meas > 0.05) & (w >= 0.9) & np.isfinite(delta)
               & np.isfinite(q[:, 0]) & (np.abs(delta) > 1.0) & (np.abs(q[:, 0]) > 50.0)
               & (q[:, 0] * delta > 0.0))
    if int(mask_ua.sum()) < 20:
        return out, info
    # Fan speed scales the coil's heat-transfer coefficient; it is not a
    # binary on/off switch.  At design flow this reduces to the usual UA fit.
    # A through-origin regression uses both signs without allowing cooling
    # intervals to cancel heating intervals.
    x_ua = heat_flow_meas[mask_ua] * delta[mask_ua]
    y_ua = q[mask_ua, 0]
    ua = float(np.clip(np.dot(x_ua, y_ua) / max(np.dot(x_ua, x_ua), 1e-9), 10.0, 2000.0))
    # Validate the heat map against the measured supply used to generate the
    # heat measurement.  The predicted PI/supply trajectory is checked by the
    # separate controller errors above; mixing the two would create a false
    # heat residual at saturation transitions.
    q_pred = heat_flow_meas * ua * (tw_heat_m - tz_m)

    # Input power and thermal heat have different units.  Estimate the two
    # conversion factors from the identification data when the FMU exposes
    # them; no evaluation-case calibration is involved.
    heat_eta = float(out.get("heat_eta", 1.0))
    cool_cop = float(out.get("cool_cop", 1.0))
    n_cool = int(info.get("n_cool", 0))
    if "Qheat" in data and "Pheat" in data:
        qh = np.asarray(data["Qheat"], float).ravel()
        ph = np.asarray(data["Pheat"], float).ravel()
        mh = np.isfinite(qh) & np.isfinite(ph) & (qh > 50.0) & (ph > 1.0) & (w >= 0.9)
        if int(mh.sum()) >= 5:
            heat_eta = float(np.clip(np.median(qh[mh] / ph[mh]), 0.2, 1.0))
    # Main and separate-probe COP calibration was completed before the
    # trajectory-fit early returns above.  Do not overwrite a valid fallback
    # merely because this dataset has no additional cooling rows.
    out["heat_eta"] = heat_eta
    out["cool_cop"] = cool_cop
    out["fcu_pi"] = {"k": k, "ti": ti, "ni": ni, "ymin": ymin, "ymax": ymax,
                     "gain": gain, "ua": ua, "offset": offset, "t_min": t_min, "t_max": t_max,
                     "heat_eta": heat_eta, "cool_cop": cool_cop}
    out["coil_ua"] = ua
    out["coil_gain"] = gain
    out["pi_k"] = k
    out["pi_ti"] = ti
    out["pi_ni"] = ni
    out["pi_ymin"] = ymin
    out["pi_ymax"] = ymax
    out["_fcu_pi_fit"] = True
    output_error = np.concatenate([y_pred0 - y0, y_pred1 - y1])
    info.update({"available": True, "n": int(mask_ua.sum()), "n_gain": int(mask_supply.sum()),
                 "k": k, "ti": ti, "ni": ni, "ymin": ymin, "ymax": ymax,
                 "gain": gain, "ua": ua, "offset": offset, "t_min": t_min, "t_max": t_max,
                 "rmse_pi_output": float(np.sqrt(np.nanmean(output_error ** 2))),
                 "rmse_pi_integral": float(np.sqrt(np.nanmean((i_pred1 - i1) ** 2))),
                 "rmse_supply": float(np.sqrt(np.nanmean((t_sup_meas - tw_m) ** 2))),
                 "rmse_q": float(np.sqrt(np.average((q_pred[mask_ua] - q[mask_ua, 0]) ** 2,
                                                    weights=w[mask_ua]))),
                 "n_cool": n_cool})
    controller_data = cooling_data if cooling_data is not None else data
    if "coo_integral_start" in controller_data:
        out, cool_info = fit_cooling_pi_model(controller_data, out)
        info["cooling"] = cool_info
        if cooling_data is not None:
            info["cooling_source"] = "separate_active_identification_probe"
    return out, info


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _fit_acceptance(prior_rmse, prior_cl, new_rmse, new_cl,
                    prior_plant_cl=float("nan"), new_plant_cl=float("nan"),
                    prior_heat_cl=float("nan"), new_heat_cl=float("nan"),
                    prior_rmse_P=float("nan"), new_rmse_P=float("nan")):
    """Return ``(accepted, reason)`` for a held-out fit candidate.

    A closed-loop improvement is mandatory: open-loop RMSE alone must never
    promote a model.  If the prior Kalman score is unavailable, only an
    independent, finite plant/heat closed-loop comparison can promote a fit.
    The open-loop error remains a sanity check, never a substitute for that
    reference.  When electric-power rollout errors are available, the candidate
    may not regress them by more than ten percent; a missing power axis is
    skipped, never failed.
    """
    finite = _finite
    if not finite(prior_rmse) or not finite(new_rmse):
        return False, "validation_unavailable"
    # Electric power axis: same relative rule as the policy rollout guard.
    # Missing power evidence on either side skips this axis.
    if finite(prior_rmse_P) and finite(new_rmse_P) and new_rmse_P > 1.10 * prior_rmse_P + 1.0e-9:
        return False, "power_regression"
    prior_cl_finite = finite(prior_cl)
    new_cl_finite = finite(new_cl)
    plant_improvement = (finite(prior_plant_cl) and finite(new_plant_cl)
                         and new_plant_cl < 0.90 * prior_plant_cl)
    heat_improvement = (finite(prior_heat_cl) and finite(new_heat_cl)
                        and new_heat_cl < 0.90 * prior_heat_cl)
    if not prior_cl_finite and not plant_improvement and not heat_improvement:
        # Do not turn an unavailable prior score into +inf and then accept an
        # open-loop-only fit: there is no closed-loop baseline to beat.
        return False, "closed_loop_prior_unavailable"
    if prior_cl_finite and (not new_cl_finite or not new_cl < prior_cl):
        # A prior-building candidate has the same Kalman score as the prior.
        # Allow that equality only when the independent measured-state heat
        # validation is also clearly better; never waive a building regression.
        heat_can_explain_equality = (heat_improvement and new_cl_finite
                                     and new_cl <= 1.10 * prior_cl
                                     and new_rmse < 1.50 * prior_rmse)
        if not heat_can_explain_equality:
            return False, "closed_loop_not_better"
    if prior_cl_finite and new_rmse < 0.95 * prior_rmse:
        return True, "open_loop_and_closed_loop"
    if prior_cl_finite and new_cl_finite and new_cl < 0.90 * prior_cl and new_rmse < 1.20 * prior_rmse:
        return True, "closed_loop"
    if (plant_improvement and new_rmse < 1.50 * prior_rmse
            and (not prior_cl_finite or (new_cl_finite and new_cl < 1.10 * prior_cl))):
        return True, "plant_closed_loop"
    # A measured-state, one-step heat validation isolates emitter identification
    # from a possibly worse building fit.  It is still closed loop against the
    # prior, but does not let an unrelated building RMSE hide a better heat model.
    if (heat_improvement and new_rmse < 1.50 * prior_rmse
            and (not prior_cl_finite or (new_cl_finite and new_cl < 1.10 * prior_cl))):
        return True, "plant_heat_closed_loop"
    return False, "insufficient_improvement"


def _policy_model_errors(result):
    """Return action-matched model errors, with legacy callback fallback."""
    result = result or {}
    return result.get("model_errors", result.get("errors", {}))


def _policy_comparison_errors(result):
    """Combine free-run temperature with action-matched heat/power errors.

    Free-run Tz is the policy-trajectory selection axis.  Heat and power must
    come from the action-matched model score whenever that score is present;
    never substitute the confounded free-run Q/P values as a fallback.
    """
    result = result or {}
    free = result.get("errors", {})
    if "model_errors" not in result:
        return free
    model = result.get("model_errors") or {}
    return {**free,
            "rmse_Q": model.get("rmse_Q", float("nan")),
            "rmse_P": model.get("rmse_P", float("nan"))}


def _policy_guard_view(result):
    """Return the deployment guard view and whether it has strict provenance.

    Production callbacks provide ``model_errors``.  Older injected callbacks
    only provide free-run errors; their historical fallback is retained for
    compatibility, but it is not action-matched evidence.  Strict deployment
    therefore requires finite free-run Tz explicitly instead of letting a
    missing metric disappear through the finite-only regression check.
    """
    result = result or {}
    return _policy_comparison_errors(result), "model_errors" in result


def _policy_result_view(result):
    """Serialize both validation views without discarding either one."""
    result = result or {}
    view = {"valid": result.get("valid"), "errors": result.get("errors", {})}
    for key in ("model_errors", "model_valid", "model_validation",
                "model_validation_error"):
        if key in result:
            view[key] = result[key]
    return view


def _strict_policy_regression(candidate, reference):
    """Return the first policy/model axis that regresses beyond tolerance.

    Callers provide free-run temperature together with action-matched heat and
    power through :func:`_policy_comparison_errors`.  Free-run heat/power are
    deliberately not used: different candidate actions confound them with model
    error.  The same comparison is used for alternatives and for an already
    selected deployment candidate.  Missing axes remain diagnostics, as in
    :func:`_strict_policy_improvement`.
    """
    candidate = candidate or {}
    reference = reference or {}
    for axis in ("rmse_Tz", "rmse_Q", "rmse_P"):
        value = candidate.get(axis, float("nan"))
        base = reference.get(axis, float("nan"))
        if _finite(value) and _finite(base) and value > 1.10 * base + 1.0e-9:
            return axis
    return None


def _strict_policy_improvement(candidate, reference):
    """Return whether a causal policy rollout is independently better.

    Temperature is the primary free-run policy-trajectory axis.  The caller
    supplies action-matched model heat/power errors for the non-regression
    checks: heat delivery may not regress by more than ten percent, and missing
    candidate heat evidence is not accepted.  Electric power may not regress by
    more than ten percent when both sides have power evidence; a missing power
    axis is skipped, never failed.  These are general validation tolerances,
    not per-case tuning thresholds.
    """
    candidate = candidate or {}
    reference = reference or {}
    tc = candidate.get("rmse_Tz", float("nan"))
    tr = reference.get("rmse_Tz", float("nan"))
    qc = candidate.get("rmse_Q", float("nan"))
    if not (_finite(tc) and _finite(tr)) or not tc < 0.90 * tr:
        return False
    if not _finite(qc):
        return False
    # Use the same heat/power non-regression rule for alternatives and for
    # the already selected deployment candidate.  A missing power axis on
    # either side remains skipped, never failed.
    return _strict_policy_regression(candidate, reference) is None


def _identification_rows(d, indices):
    """Slice numeric time series explicitly; metadata stays metadata."""
    n = len(d["T_o"])
    indices = np.asarray(indices, int)
    out = {}
    for key, value in d.items():
        if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == n:
            out[key] = value[indices]
        elif isinstance(value, (list, tuple)) and len(value) == n:
            # Accommodate list-based recorders without silently sharing the
            # complete series between train and validation.
            out[key] = np.asarray(value)[indices]
        else:
            out[key] = value
    return out


def _append_identification_state(part, final_tz):
    """Append a state-only row for the final measured transition target.

    Interval actions, heat and actuator channels on this row stay NaN.  Scoring
    can therefore use the final temperature without accidentally fitting or
    replaying a nonexistent following transition.
    """
    if not len(part.get("T_o", [])):
        return part
    n = len(part["T_o"])
    for key, value in list(part.items()):
        if not isinstance(value, np.ndarray) or value.ndim == 0 or value.shape[0] != n:
            continue
        if key in ("actuator_excited", "overwrite_excited", "cooldown", "cooldown_valid") \
                and np.issubdtype(value.dtype, np.bool_):
            # A state-only row has no following transition.  False is the
            # truthful mask value; NaN would be cast to True by bool(mask).
            row = np.zeros((1,) + value.shape[1:], dtype=bool)
        elif np.issubdtype(value.dtype, np.number) or np.issubdtype(value.dtype, np.bool_):
            row = np.full((1,) + value.shape[1:], np.nan,
                          dtype=np.result_type(value.dtype, float))
        else:
            row = np.array([None], dtype=object).reshape((1,) + value.shape[1:])
        part[key] = np.concatenate([value, row], axis=0)
    if "Tz" in part:
        part["Tz"][-1] = final_tz
    if "Tz_end" in part:
        part["Tz_end"][-1] = final_tz
    for key in ("cooldown", "cooldown_valid"):
        if key in part:
            part[key][-1] = False
    if "w" in part:
        part["w"][-1] = 0.0
    return part


def _identification_segments(d, val_days=0.75):
    """Return disjoint train/validation/cooldown transition datasets.

    Every source row describes one interval transition.  Train ends immediately
    before the first validation transition; validation ends immediately before
    a dedicated tail cooldown.  Each part gets only a state-only final row for
    its last measured target, so no interval action/heat row is shared.
    """
    n = len(d["T_o"])
    n_val = int(float(val_days) * 96)
    cooldown_mask = np.asarray(d.get("cooldown", np.zeros(n, dtype=bool)), dtype=bool)
    if cooldown_mask.shape != (n,):
        raise ValueError("cooldown mask must have one entry per identification transition")
    cooldown_indices = np.flatnonzero(cooldown_mask)
    dedicated_cooldown = bool(cooldown_indices.size) and np.array_equal(
        cooldown_indices, np.arange(cooldown_indices[0], n))
    cooldown_start = int(cooldown_indices[0]) if dedicated_cooldown else None
    val_end = cooldown_start if dedicated_cooldown else n
    val_start = max(0, val_end - n_val)
    train_end = val_start

    train = _identification_rows(d, range(0, train_end))
    # Do not append an interval-valued training row at the boundary.  The last
    # training transition ends at the validation initial state, which is enough
    # state information; validation gets its own explicit state-only tail row.

    val = _identification_rows(d, range(val_start, val_end))
    if val_end > val_start:
        _append_identification_state(val, np.asarray(d["Tz_end"][val_end - 1])
                                     if "Tz_end" in d else np.asarray(d["Tz"][val_end - 1]))

    if dedicated_cooldown:
        cooldown = _identification_rows(d, range(cooldown_start, n))
        _append_identification_state(cooldown, np.asarray(d["Tz_end"][-1])
                                     if "Tz_end" in d else np.asarray(d["Tz"][-1]))
    else:
        cooldown = _identification_rows(d, range(0, 0))
    return train, val, cooldown


def _identification_split(d, val_days=0.75):
    """Backward-compatible train/validation view with disjoint transitions."""
    train, val, _ = _identification_segments(d, val_days)
    return train, val


def _identification_val_start(d, val_days=0.75):
    """Absolute row offset of the validation slice within the identification data.

    Mirrors _identification_segments: validation ends at the dedicated cooldown
    start (or at the end of the data) and spans ``val_days`` days.  The returned
    offset maps ``val[i]`` to ``d[val_start + i]`` (and therefore to the same
    absolute weather/schedule row, since identification and weather share the
    900 s grid from ``start_ident``).
    """
    n = len(d["T_o"])
    n_val = int(float(val_days) * 96)
    cooldown_mask = np.asarray(d.get("cooldown", np.zeros(n, dtype=bool)), dtype=bool)
    if cooldown_mask.shape != (n,):
        raise ValueError("cooldown mask must have one entry per identification transition")
    cooldown_indices = np.flatnonzero(cooldown_mask)
    dedicated_cooldown = bool(cooldown_indices.size) and np.array_equal(
        cooldown_indices, np.arange(cooldown_indices[0], n))
    val_end = int(cooldown_indices[0]) if dedicated_cooldown else n
    return max(0, val_end - n_val)


def _closed_loop_excited_rows(data):
    """Return rows with an external actuator or other identification overwrite.

    New recorders store both masks explicitly.  For older internal-FCU captures
    we infer actuator excitation from the difference between the overwrite
    command and the real internal fan command.  A malformed mask fails closed;
    it must never turn an oracle replay into a deployment validation.
    """
    n = len(data["T_o"])
    excited = np.zeros(n, dtype=bool)
    for key in ("actuator_excited", "overwrite_excited"):
        if key not in data:
            continue
        raw = np.asarray(data[key])
        if raw.shape != (n,):
            return np.ones(n, dtype=bool)
        if np.issubdtype(raw.dtype, np.bool_):
            mask = raw.astype(bool, copy=False)
        elif np.issubdtype(raw.dtype, np.number):
            values = raw.astype(float)
            if not np.all(np.isfinite(values)) or not np.all((values == 0.0) | (values == 1.0)):
                return np.ones(n, dtype=bool)
            mask = values.astype(bool)
        else:
            return np.ones(n, dtype=bool)
        excited |= mask
    if ("actuator_excited" not in data
            and data.get("actuator_policy") == "internal_pi"
            and data.get("actuator_role") == "fan_command"
            and not bool(data.get("actuator_deployable", True))
            and "fan_control_start" in data and "actuator" in data):
        internal = np.asarray(data["fan_control_start"], float).ravel()
        external = np.asarray(data["actuator"], float).ravel()
        if len(internal) == n and len(external) == n:
            excited |= (~np.isfinite(internal) | ~np.isfinite(external)
                        | (np.abs(internal - external) > 1e-6))
    return excited


def _closed_loop_valid_rows(data):
    valid = (~np.isnan(data["Tz"][:, :mc.NC]).any(axis=1)
             & ~np.isnan(data["sp"]).any(axis=1))
    return valid & ~_closed_loop_excited_rows(data)


def _closed_loop_segments(data, L, stride):
    """Held-out segments with no external actuator override inside the free-run."""
    valid = _closed_loop_valid_rows(data)
    starts = mc.make_segments(len(data["T_o"]) - 1, L, stride, valid)
    excited = _closed_loop_excited_rows(data)
    return np.asarray([s for s in starts if not excited[s:s + L + 1].any()], dtype=int)


def _regime_coverage_segments(data, starts, L, max_segments=9):
    """Deterministic regime-spanning subset of held-out closed-loop segments.

    A fixed-stride grid on the short validation slice can land every segment
    in a single operating regime (for example constant-supply night
    operation), so the held-out scores and the closed-loop calibration never
    see the eval-like supply/flow regimes.  Each candidate segment is
    characterised by its mean supply setpoint and, when a flow channel
    exists, its mean circulation flow; :func:`mc.regime_coverage_subset` then
    keeps one representative per occupied supply/flow tercile cell.  Only
    identification rows are read and the selection is score-independent: no
    evaluation data and no model performance enters the choice, so the
    held-out segments span eval-like supply/flow regimes without leaking
    evaluation data into fitting.
    """
    starts = np.asarray(starts, int)
    if not len(starts):
        return starts
    sup = np.asarray(data.get("sup_sp", []), float)
    if sup.size != len(data["T_o"]):
        return starts
    flow_key = next((k for k in ("pump_flow", "valve_flow", "actuator_meas", "actuator")
                     if k in data), None)
    flow = np.asarray(data[flow_key], float) if flow_key is not None else None
    return mc.regime_coverage_subset(starts, sup, flow, L=L, max_segments=max_segments)


def _closed_loop_transition_starts(data):
    """One-step transitions whose initial state and action are deployable."""
    valid = _closed_loop_valid_rows(data)
    excited = _closed_loop_excited_rows(data)
    return np.flatnonzero(valid[:-1] & valid[1:] & ~excited[:-1])


def _estimate_identification_tau(d, val_days=0.75):
    """Estimate tau only from disjoint, measured cooldown transitions."""
    train, _val, cooldown = _identification_segments(d, val_days)
    has_dedicated = bool(np.asarray(d.get("cooldown", []), dtype=bool).any())
    if not has_dedicated:
        # Legacy production datasets have heat-off blocks but no explicit
        # cooldown recorder; retain their established training-prefix estimate.
        return mc.estimate_tau(train["Tz"], train["T_o"], train.get("Qsrc"))
    valid = np.asarray(cooldown.get("cooldown_valid", np.zeros(len(cooldown["T_o"]))), dtype=bool)
    if valid.shape != (len(cooldown["T_o"]),) or not valid.any():
        return None
    # Do not join separate cooldown episodes across invalid transitions: their
    # slopes would not be causal cooldown slopes.  Score each contiguous run
    # independently and combine only the resulting tau estimates.
    estimates = []
    k = 0
    while k < len(valid):
        if not valid[k]:
            k += 1
            continue
        end = k
        while end + 1 < len(valid) and valid[end + 1]:
            end += 1
        # Include the state row after the last valid transition.  The final
        # appended row is state-only and is never used as an interval input.
        segment = _identification_rows(cooldown, range(k, min(end + 2, len(cooldown["T_o"]))))
        estimate = mc.estimate_tau(segment["Tz"], segment["T_o"], segment.get("Qsrc"))
        if estimate:
            estimates.append(estimate)
        k = end + 1
    if not estimates:
        return None
    tau_s = float(np.median([e["tau_s"] for e in estimates]))
    return {"tau_s": tau_s, "tau_h": tau_s / 3600.0,
            "n": int(sum(e.get("n", 0) for e in estimates))}


def _training_fit_grid(data, L):
    """Return a causal training grid with at least three fit segments.

    The usual 48-row stride is retained whenever it is sufficient.  For a
    short identification prefix, overlapping segments are used instead of
    moving validation/cooldown rows into training or weakening the minimum
    segment count.  The overlap matches the held-out validation grid; it is
    chosen from the training length alone, never from validation scores.
    """
    n = len(data["T_o"])
    valid = ~np.isnan(data["Tz"][:, :mc.NC]).any(axis=1)
    default_stride = 48
    starts = mc.make_segments(n - 1, L, default_stride, valid)
    if len(starts) >= 3:
        return default_stride, starts
    overlap_stride = max(1, int(L) // 8)
    for stride in dict.fromkeys((overlap_stride, max(1, overlap_stride // 2), 1)):
        starts = mc.make_segments(n - 1, L, stride, valid)
        if len(starts) >= 3:
            return stride, starts
    # Let fit_building report the honest insufficient-data error if even the
    # densest causal grid cannot provide three valid segments.
    return default_stride, starts


class RefitRequired(RuntimeError):
    """No compatible, validated plant is available for deployment."""


def _plant_deployable(plant, require_source=False):
    """Check simulator/actuator compatibility without using evaluation data."""
    try:
        mc._require_fan_filter_compatible(plant)
        mc._require_valve_dynamics_compatible(plant)
    except (TypeError, ValueError):
        return False
    if require_source:
        if float(plant.get("storage_c", 0.0) or 0.0) <= 0.0:
            return False
        # Source maps use [c1, c2, ua] for heat and [p1, p2] for the
        # quadratic-through-origin electrical-power map.  Do not pad source_p
        # to three values: simulate() unpacks exactly two coefficients.
        for key, n_coeff in (("source_q", 3), ("source_input_q", 3), ("source_p", 2)):
            values = plant.get(key)
            if values is None or len(values) != n_coeff or not np.all(np.isfinite(values)):
                return False
    return True


def _policy_segment_subset(starts, max_segments=None):
    """Deterministic, score-independent coverage cap for policy rollouts.

    The first/last (and, for three, middle) validation segments are retained.
    This limits optimizer cost without selecting segments by model performance.
    """
    values = np.asarray(starts, int)
    if max_segments is None or len(values) <= int(max_segments):
        return values
    max_segments = int(max_segments)
    if max_segments < 1:
        raise ValueError("max_policy_segments must be positive")
    indices = np.rint(np.linspace(0, len(values) - 1, max_segments)).astype(int)
    return values[indices]


def fit_with_gate(d, p0, plant, tau_s=None, val_days=0.75, iters=20, force=None,
                  cooling_data=None, allow_source=True, allow_coil=True, require_source=False,
                  require_deployment=False, require_actuator_provenance=False,
                  causal_validation_data=None, policy_validation=None,
                  forecast_context=None, identify_heat_carrier=False, cooling_cop_data=None):
    """Production-style fit acceptance (fitpipe.run): fit on all but the last val_days, then compare
    each candidate with the prior model on the held-out stretch — open-loop RMSE AND closed-loop RMSE
    (overlapping 12 h segments on the short validation stretch) — and keep a fit only when clearly better.
    Returns (p, info). force: None/"auto" keeps the gate selection (default, unchanged behaviour);
    a candidate name ("no_anchor"/"cm_target") or "prior" overrides which model is returned, while
    the gate still scores every candidate (info stays complete).

    ``require_deployment`` is the fail-closed boundary used by the benchmark.  Without it the
    function is a diagnostic/ablation API: it returns the selected (possibly forced) model and sets
    ``info['deployment_valid']`` honestly instead of making unit and what-if experiments unusable.
    The benchmark always enables the guard, so an invalid pair can never silently reach MPC.

    ``causal_validation_data`` is an optional baseline-recorded trajectory with
    the same start/weather grid.  Training still uses ``d``; only the held-out
    validation rows come from the causal reference.  This is used when the
    excitation recorder left no non-excited validation transitions.

    ``policy_validation`` is an optional callable ``(p, plant, bundle) -> dict``
    that runs :func:`mc.candidate_policy_rollout` for the exact ``(p, plant)`` pair.
    The ``bundle`` dict contains ``val`` (held-out target data), ``starts``
    (segment starts into ``val``), ``val_start`` (absolute offset of ``val`` in
    the identification/weather grid), and ``forecast`` (the full forecast
    context: weather/schedule/price data).  When ``require_deployment=True``,
    both the prior and the selected candidate must pass the strict free-run
    rollout on identical starts/forecasts/targets; otherwise ``deployment_valid``
    is False and ``RefitRequired`` is raised.  The callback also supplies
    action-matched ``model_errors`` for the heat/power regression guard.  Free-run
    residuals are not treated as pure model error, and replay scores remain
    diagnostics rather than a substitute for free-run deployment validity.

    ``forecast_context`` is a dict with the full forecast data needed by
    ``policy_validation``: ``weather``, ``schedule``, ``env`` (for price),
    ``start_ident``, ``n_h``, ``tail_n``, ``control_substeps``, ``supply_limits``,
    ``sp_model``, ``apply_all``, actuator/thermal/valve mode flags, etc.
    """
    train, val = _identification_split(d, val_days)
    val_start = _identification_val_start(d, val_days)
    validation_source = "causal_baseline" if d.get("causal_reference") else "identification"
    if causal_validation_data is not None:
        if len(causal_validation_data.get("T_o", [])) != len(d.get("T_o", [])):
            raise ValueError("causal validation reference must use the same identification grid")
        _causal_train, val = _identification_split(causal_validation_data, val_days)
        # The validation rows now come from the causal reference, so their
        # absolute weather/schedule offset must come from that same dataset.
        # Excited and causal recorders can have different cooldown layouts.
        val_start = _identification_val_start(causal_validation_data, val_days)
        if "time" in d and "time" in causal_validation_data:
            n_transition = max(0, len(val["T_o"]) - 1)  # final row is state-only
            original_time = np.asarray(d["time"], float)
            causal_time = np.asarray(causal_validation_data["time"], float)
            if not (np.allclose(original_time[val_start:val_start + n_transition],
                                causal_time[val_start:val_start + n_transition], rtol=0.0, atol=1e-6)
                    and np.allclose(np.asarray(val["time"], float)[:n_transition],
                                    causal_time[val_start:val_start + n_transition], rtol=0.0, atol=1e-6)):
                raise ValueError("causal validation rows are not aligned with the identification time grid")
        validation_source = "causal_baseline"
    water_topology_unavailable = (not _water_topology_supported(train)
                                  or not _water_topology_supported(val))
    if water_topology_unavailable:
        # Mixed/multi-tank channels are not a single storage state.  Keep the
        # building fit available, but disable every water-derived candidate.
        plant = _disable_water_storage(plant)
        allow_source = False
    else:
        # If the FMU exposes water mass/temperature, use the training episode
        # to activate the same storage model that run_mpc initializes at eval.
        # No validation-row capacity or state is used here.
        mass_train = np.asarray(train.get("water_mass", []), float)
        tw_train = np.asarray(train.get("Tw", []), float)
        if mass_train.size and tw_train.size and np.isfinite(mass_train).any() and np.isfinite(tw_train).any():
            plant = _storage_plant(plant, {
                "water_mass": np.nanmedian(mass_train, axis=0),
                "water": np.nanmedian(tw_train, axis=0),
                "temp": np.nanmedian(train["Tz"], axis=0),
                "water_topology": train.get("water_topology"),
            })
    # Use overlapping held-out segments, not just the first possible start.
    # A single 12 h window can contain an unrepresentative regime and makes
    # the acceptance decision depend on where the validation slice begins.
    # External actuator excitation is excluded from both Kalman and full-plant
    # validation: measured heat under an oracle override is not a deployable
    # closed-loop reference.  The candidate grid is denser than the old fixed
    # stride and a deterministic, score-independent subset then spans the
    # identification split's supply/flow terciles (issue #55 regime coverage):
    # only identification rows are read, never evaluation data.
    vstarts = _closed_loop_segments(val, 48, 2)
    vstarts = _regime_coverage_segments(val, vstarts, L=48)
    L_VAL = 48
    # Short windows use 12 h training segments when 24 h segments are insufficient.
    # If a dedicated cooldown leaves fewer than three segments, use causal
    # overlapping training segments rather than discarding the fit or borrowing
    # validation/cooldown rows.  The grid is independent of validation scores.
    n_train = len(train["T_o"])
    L_TRAIN = 96 if len(mc.make_segments(n_train - 1, 96, 48, ~np.isnan(train["Tz"][:, :mc.NC]).any(axis=1))) >= 3 else 48
    train_stride, train_starts = _training_fit_grid(train, L_TRAIN)
    # Keep the original plant for a full closed-loop plant validation.  A
    # water regression can be physically plausible yet still predict the
    # closed-loop room response worse than the prior.
    plant_prior = plant
    carrier_info = {"available": False}
    if identify_heat_carrier:
        # The raw prior remains the comparator; fitted candidates receive the
        # independently identified fuel-input efficiency.
        plant, carrier_info = fit_heat_carrier(train, plant)
        # The deployable prior must carry the same train-split-identified
        # heat_eta: when the gate keeps the prior, the benchmark would
        # otherwise deploy a plant whose ctx gas_eta defaults to 1.0 while the
        # KPI gas axis is Qsrc/0.9 (issue #55 P1).  The fit depends only on the
        # training data, so availability is identical for both plants; when no
        # fit is possible the prior keeps its original object.
        if carrier_info.get("available"):
            plant_prior, _prior_carrier = fit_heat_carrier(train, plant_prior)
    # Generic boiler-circuit loss model (train split only, issue #55 P3): for
    # supply-actuator plants without storage/source mode, simulate() emits
    # Qsrc from the identified circuit losses so the objective gas axis has an
    # energy balance.  Plants that already emit their own Qsrc (storage,
    # source, coil, valve modes) keep their established path.  The deployable
    # prior gets the same fit so a prior deployment keeps the gas balance.
    plant, circuit_info = fit_circuit_loss(train, plant)
    if circuit_info.get("available"):
        plant_prior, _prior_circuit = fit_circuit_loss(train, plant_prior)
    # A direct heat-source actuator needs its own identified source/water
    # model.  Keep the original plant as the prior for closed-loop validation.
    if allow_source:
        plant, source_info = fit_source_model(train, plant)
    else:
        source_info = {"available": False}
    pi_info = {"available": False}
    coil_info = {"available": False}
    cooling_train = cooling_data
    cooling_val = None
    cooling_split_error = None
    if cooling_data is not None:
        n_cooling = len(cooling_data["T_o"])
        if n_cooling < 16:
            cooling_train = None
            cooling_split_error = "cooling probe too short for a causal train/validation split"
        else:
            # A separate probe is still identification data: hold out its last
            # quarter, never fit on the complete probe and then validate on it.
            n_cooling_val = max(1, int(round(0.25 * n_cooling)))
            cooling_train, cooling_val = _identification_split(
                cooling_data, n_cooling_val / 96.0)
    validated_cop = None
    validated_cop_count = 0
    cooling_cop_info = {"available": False}
    policy_reference_plant = None
    if cooling_cop_data is not None:
        n_cop = len(cooling_cop_data["T_o"])
        if n_cop < 16:
            cooling_cop_info["error"] = "cooling COP probe too short for a causal train/validation split"
        else:
            n_cop_val = max(1, int(round(0.25 * n_cop)))
            cop_train, cop_val = _identification_split(cooling_cop_data, n_cop_val / 96.0)
            validated_cop, cooling_cop_info = _validate_cooling_cop(cop_train, cop_val)
            if validated_cop is not None:
                validated_cop_count = int(cooling_cop_info["train_rows"])
    if source_info.get("available"):
        # The source model already contains the emitter and water dynamics;
        # the generic supply-curve regressions would use a fictitious supply
        # setpoint in cases without a supply actuator.
        water_info = {"available": False}
        stook_info = {"available": False}
    else:
        plant, pi_info = fit_fcu_pi_model(train, plant, cooling_data=cooling_train)
        if validated_cop is not None and pi_info.get("n_cool", 0) == 0:
            plant, pi_info, policy_reference_plant = _apply_validated_cooling_cop(
                plant, pi_info, validated_cop, validated_cop_count)
        if pi_info.get("available"):
            water_info = {"available": False}
            stook_info = {"available": False}
        else:
            if allow_coil:
                plant, coil_info = fit_coil_model(train, plant)
            if coil_info.get("available"):
                water_info = {"available": False}
                stook_info = {"available": False}
            else:
                # Channel-based gating (issue #55 P2): the fits decide from the
                # identification channels whether a usable water temperature
                # exists.  A mixed/multi-tank topology only disables the
                # single-tank storage state (handled above via
                # _disable_water_storage); the emitter/stooklijn regressions
                # run whenever per-zone or common-supply water channels exist.
                # Both fits are train-split only, never validation data.
                plant, water_info = fit_water_emitter(train, plant)
                plant, stook_info = fit_water_stooklijn(train, plant)
    if cooling_cop_data is not None:
        pi_info["cooling_cop_validation"] = cooling_cop_info
    # Generic valve source-power/emitter calibration (issue #55): valve-driven
    # plants without a direct source mode derive their electric power from the
    # emitted heat through the COP map and get no source power map from the
    # fits above.  Fit the bounded emitter/power scales on the train-split
    # closed-loop measured heat/power.  The deployable prior gets the same
    # train-split fit (same pattern as the heat-carrier and circuit-loss
    # mirrors above) so a prior acceptance does not keep a biased power map.
    # Train split only; validation/evaluation rows never enter the fit.
    valve_source_prior_info = {"available": False}
    if mc._valve_dynamics(plant_prior) is not None and plant_prior.get("source_q") is None:
        try:
            plant_prior, valve_source_prior_info = mc.calibrate_valve_source(p0, plant_prior, train)
        except Exception as err:  # noqa: BLE001
            # A calibration failure must not abort the gate: keep the raw
            # prior plant and record the reason.
            valve_source_prior_info = {"available": False, "error": str(err)}
    # two-stage mass anchor like production fitpipe (h_target from the *fitted* model, not the
    # prior): fit once unanchored, then tau*H uses the learned heat-loss coefficient
    p_stage1, _sc1 = None, None
    candidates = [("no_anchor", None, None, False)]
    if tau_s:
        candidates.append(("cm_target", "tau", tau_s, False))
    if water_info.get("available"):
        # Keep the prior building parameters as a separate candidate.  Building
        # and emitter identification have different observables; a poor building
        # fit must not invalidate a physically measured emitter fit.
        candidates.append(("waterfit", None, None, True))
    heat_storage_c = None
    if water_info.get("available"):
        mass_train = np.asarray(train.get("water_mass", []), float)
        if mass_train.ndim > 1:
            capacities = np.nansum(mass_train, axis=1) * 4186.0
            finite = capacities[np.isfinite(capacities) & (capacities > 0.0)]
            if finite.size:
                heat_storage_c = float(np.median(finite))
    prior = {"rmse_all": float("inf"), "cl": float("inf"), "plant_cl": float("nan"),
             "heat_cl": float("nan")}
    prior_error = None
    if len(vstarts):
        prior["rmse_all"] = mc.score(p0, val, vstarts, L=L_VAL)["rmse_all"]
        prior["cl"] = mc.closed_loop_score(p0, plant_prior, val, vstarts, L=L_VAL)
        try:
            prior["plant_cl"] = mc.closed_loop_score_sim(
                p0, plant_prior, val, vstarts, L=L_VAL,
                require_measured_start=require_deployment)
        except Exception as err:  # noqa: BLE001
            # A missing prior water/state channel must not abort every fit
            # candidate.  The Kalman closed-loop comparison remains available.
            prior_error = str(err)
    prior_deployable = _plant_deployable(plant_prior, require_source=require_source)
    if not prior_deployable and pi_info.get("available"):
        # The raw plant cannot propagate the internal fan state.  Offer the
        # prior building with the training-fitted two-PI plant as a separate
        # compatibility candidate; it still needs held-out one-step validation
        # below and is never treated as an independent prior improvement.
        candidates.append(("controller", None, None, True))
    best, best_plant = (p0, plant_prior) if prior_deployable else (None, None)
    info = {"accepted": "prior" if prior_deployable else "refit_required", "prior": prior,
            "validation": "kalman_closed_loop+plant_sim" if len(vstarts) else "unavailable",
            "validation_source": validation_source,
            "water_topology": train.get("water_topology"), "prior_deployable": prior_deployable,
            "heat_carrier": carrier_info, "circuit_loss": circuit_info,
            "valve_source_prior": valve_source_prior_info}
    if cooling_cop_data is not None:
        info["cooling_cop"] = cooling_cop_info
    if water_topology_unavailable:
        info["water_warning"] = ("mixed/multi-tank topology: single-tank water storage disabled; "
                                 "emitter/stooklijn fits use channel-based gating")
    # Rank accepted candidates only by the same closed-loop quantity.  An
    # open-loop RMSE fallback would mix K and a different validation horizon.
    best_val = None
    if prior_error is not None:
        info["prior_warning"] = f"prior plant closed-loop unavailable: {prior_error}"
    if len(vstarts) and water_info.get("available"):
        try:
            prior["heat_cl"] = mc.closed_loop_heat_score(
                p0, plant_prior, val, vstarts, L=L_VAL, storage_c=heat_storage_c,
                require_measured_start=require_deployment)
        except Exception as err:  # noqa: BLE001
            info["prior_heat_warning"] = f"prior heat closed-loop unavailable: {err}"
    if source_info.get("available"):
        info["source"] = source_info
    if pi_info.get("available"):
        info["fcu_pi"] = pi_info
    if coil_info.get("available"):
        info["coil"] = coil_info
    if water_info.get("available"):
        info["water_emitter"] = water_info
    if stook_info.get("available"):
        info["water_stooklijn"] = stook_info
    prior_cl = prior["cl"] if math.isfinite(prior["cl"]) else float("inf")
    prior_rmse = prior["rmse_all"] if math.isfinite(prior["rmse_all"]) else float("inf")
    if len(vstarts) and not math.isfinite(prior["cl"]):
        info["prior_warning"] = ("prior closed-loop score is non-finite; "
                                 "requiring an independent closed-loop route")

    transition_starts = _closed_loop_transition_starts(val)

    def _safe_plant_score(p, plant, data, starts, L):
        if not len(starts):
            return float("nan")
        try:
            return float(mc.closed_loop_score_sim(
                p, plant, data, starts, L=L,
                require_measured_start=require_deployment))
        except Exception:
            return float("nan")

    # The building comparison uses the complete prior when it is deployable.
    # Otherwise a training-fitted FCU plant is only an explicitly labelled
    # ablation reference for isolating the building fit, not a new prior.
    reference_plant_cl = prior.get("plant_cl", float("nan"))
    reference_plant_cl_1step = _safe_plant_score(
        p0, plant_prior, val, transition_starts, 1)
    building_reference_cl = reference_plant_cl
    building_reference_1step = reference_plant_cl_1step
    ablation = None
    if not prior_deployable and pi_info.get("available"):
        ablation = {
            "p": p0,
            "plant": plant,
            "plant_cl": _safe_plant_score(p0, plant, val, vstarts, L_VAL),
            "plant_cl_1step": _safe_plant_score(p0, plant, val, transition_starts, 1),
        }
        building_reference_cl = ablation["plant_cl"]
        building_reference_1step = ablation["plant_cl_1step"]
        info["ablation_reference"] = {
            "kind": "training_fcu_controller_same_plant_for_building_ablation",
            "plant_cl": ablation["plant_cl"], "plant_cl_1step": ablation["plant_cl_1step"],
        }

    # A raw prior that cannot propagate the internal fan is not deployable.
    # The separate controller candidate is accepted only when its measured
    # one-step response generalizes from train to held-out data.  The active
    # cooling probe is identification-only: its overwrites may excite the fit,
    # but cooling deployment validation uses clean held-out rows from the main
    # identification instead of replaying those overwrites.
    controller_validation = {"available": False, "generalizes": False}
    if ablation is not None and cooling_train is not None:
        train_one = _closed_loop_transition_starts(train)
        train_score = _safe_plant_score(p0, plant, train, train_one, 1)
        val_score = ablation["plant_cl_1step"]
        # Fit-quality diagnostic on the identification-only probe.  Its
        # overwrites are deliberately not deployment validation rows.
        probe_valid = (~np.isnan(cooling_train["Tz"][:, :mc.NC]).any(axis=1)
                       & ~np.isnan(cooling_train["sp"]).any(axis=1))
        probe_one = np.flatnonzero(probe_valid[:-1] & probe_valid[1:])
        cool_fit_score = _safe_plant_score(p0, plant, cooling_train, probe_one, 1)
        clean_cooling_one = _closed_loop_transition_starts(val)
        mode_start = np.asarray(val.get("cooling_mode_start", np.zeros(len(val["T_o"]))), float)
        mode_end = np.asarray(val.get("cooling_mode_end", np.zeros(len(val["T_o"]))), float)
        clean_cooling_one = np.asarray([
            s for s in clean_cooling_one if mode_start[s] > 0.5 or mode_end[s] > 0.5], dtype=int)
        cool_val_score = _safe_plant_score(p0, plant, val, clean_cooling_one, 1)

        def _generalizes(train_score, val_score):
            # A generic numerical/generalization sanity bound, not a
            # case-specific threshold or a parameter fitted on validation.
            return (math.isfinite(train_score) and math.isfinite(val_score)
                    and val_score <= 1.5 * train_score + 0.10)

        controller_validation = {
            "available": bool(len(clean_cooling_one) and all(
                math.isfinite(v) for v in (train_score, val_score, cool_fit_score, cool_val_score))),
            "generalizes": False,
            "train_one_step": train_score, "val_one_step": val_score,
            "cooling_fit_one_step": cool_fit_score,
            "cooling_val_one_step": cool_val_score,
            "cooling_validation_rows": int(len(clean_cooling_one)),
            "main_generalizes": _generalizes(train_score, val_score),
            "cooling_generalizes": _generalizes(cool_fit_score, cool_val_score),
        }
        controller_validation["generalizes"] = bool(
            controller_validation["available"]
            and controller_validation["main_generalizes"]
            and controller_validation["cooling_generalizes"])
    elif cooling_split_error:
        controller_validation["error"] = cooling_split_error
    info["controller_validation"] = controller_validation

    # Deployment is fail-closed when provenance or the causal prior reference
    # is missing.  Legacy synthetic/unit datasets without actuator metadata
    # remain usable for diagnostics, but real bench records must carry the
    # explicit excitation mask rather than silently replaying measured flow.
    has_policy_metadata = (val.get("actuator_role") is not None
                           or val.get("actuator_policy") not in (None, "legacy_always_on"))
    if require_actuator_provenance:
        # Real bench recorders write both masks.  A missing or malformed mask
        # must never make an oracle/excited transition look deployable.
        actuator_provenance = True
        for key in ("actuator_excited", "overwrite_excited"):
            if key not in val:
                actuator_provenance = False
                break
            mask = np.asarray(val[key])
            if mask.shape != (len(val["T_o"]),):
                actuator_provenance = False
                break
            if np.issubdtype(mask.dtype, np.bool_):
                continue
            if not np.issubdtype(mask.dtype, np.number):
                actuator_provenance = False
                break
            values = mask.astype(float)
            if not np.all(np.isfinite(values)) or not np.all((values == 0.0) | (values == 1.0)):
                actuator_provenance = False
                break
    else:
        # Legacy synthetic/unit datasets remain useful for diagnostics.  Real
        # bench callers opt into the strict check above.
        actuator_provenance = ("actuator_excited" in val) or not has_policy_metadata
    prior_validated = bool(
        prior_deployable and actuator_provenance and len(vstarts)
        and (_finite(prior.get("plant_cl", float("nan")))
             or (_finite(prior.get("cl", float("nan")))
                 and _finite(reference_plant_cl_1step))))
    if prior_validated:
        best, best_plant = p0, plant_prior
        info["accepted"] = "prior"
    else:
        best, best_plant = None, None
        info["accepted"] = "refit_required"
    best_validated = prior_validated
    info["prior_validated"] = prior_validated
    info["actuator_provenance"] = actuator_provenance

    made = {}                                   # name -> (p, plant) of every candidate that fitted
    info["train_grid"] = {"L": int(L_TRAIN), "stride": int(train_stride),
                          "segments": int(len(train_starts))}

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

    for name, ct, tau, prior_building in candidates:
        try:
            if prior_building:
                p_c = p0
                sc = mc.score(p0, train, train_starts, L=L_TRAIN)
                sc.setdefault("rmse_all", float("nan"))
                sc.setdefault("unc", {})
                plant_c = plant
                cinfo = {"UA": [float(v) for v in plant_c["UA"]]}
            elif ct == "tau":
                if p_stage1 is None:
                    p_stage1, _sc1 = mc.fit_building(train, p_init=p0, iters=iters,
                                                     cm_target=None, L=L_TRAIN, stride=train_stride)
                ct = tau * mc.model_h(p_stage1)
                info["cm_target_used"] = float(ct)      # the anchor target the fit actually uses
                p_c, sc = mc.fit_building(train, p_init=p_stage1, iters=iters, cm_target=ct,
                                          L=L_TRAIN, stride=train_stride)
            else:
                p_c, sc = mc.fit_building(train, p_init=p0, iters=iters,
                                          cm_target=None, L=L_TRAIN, stride=train_stride)
                if p_stage1 is None:
                    p_stage1, _sc1 = p_c, sc
            # emitter calibration like production fitpipe: with which UA do the emulated thermostats
            # reproduce the measured temperatures? then refit once on the calibrated plant
            if (source_info.get("available") or pi_info.get("available")
                    or coil_info.get("available") or plant.get("_water_emitter_fit")):
                plant_c = plant
                cinfo = {"UA": [float(v) for v in plant_c["UA"]]}
            else:
                plant_c, cinfo = mc.calibrate_emitters(p_c, plant, train)
            if "UA" in cinfo:
                if not prior_building:
                    p_c, sc = mc.fit_building(train, p_init=p_c, iters=10, cm_target=ct,
                                              L=L_TRAIN, stride=train_stride)
                info.setdefault(name, {})["ua"] = [round(float(v), 1) for v in plant_c["UA"]]
            else:
                plant_c = plant
            # Generic valve source-power/emitter calibration (issue #55): for
            # valve-driven plants without a direct source mode, fit the bounded
            # emitter heat scale and source power map scale on the train-split
            # closed-loop measured heat/power of this exact candidate pair.
            # Train split only; the held-out gate below still decides whether
            # the calibrated pair is deployable.
            if mc._valve_dynamics(plant_c) is not None and plant_c.get("source_q") is None:
                try:
                    plant_c, vinfo = mc.calibrate_valve_source(p_c, plant_c, train)
                except Exception as err:  # noqa: BLE001
                    # A calibration failure must not kill the candidate: keep
                    # the uncalibrated plant and record the reason.
                    info.setdefault(name, {})["valve_source_error"] = str(err)
                else:
                    if vinfo.get("available"):
                        info.setdefault(name, {})["valve_source"] = vinfo
        except Exception as err:
            info[name] = {"error": str(err)}
            continue
        # A candidate is an atomic (building, heat-delivery plant) pair.  In
        # particular, never silently combine a fitted building with the prior
        # plant and then validate a different pair.  The prior-building
        # waterfit/controller candidates are explicit alternatives instead.
        fitted_plant_c = plant_c
        deployed_p = p0 if prior_building else p_c
        deployed_plant = fitted_plant_c
        made[name] = (deployed_p, deployed_plant)
        if not len(vstarts):
            info.setdefault(name, {}).update({"rmse_train": sc["rmse_all"], "no_val": True,
                                              **_diag(p_c, ct)})
            # Without held-out closed-loop transitions there is no evidence
            # that the fit is better than the prior; keep the prior by default.
            continue
        s_new = mc.score(deployed_p, val, vstarts, L=L_VAL)["rmse_all"]
        cl_new = mc.closed_loop_score(deployed_p, deployed_plant, val, vstarts, L=L_VAL)
        deployed_cl = _safe_plant_score(deployed_p, deployed_plant, val, vstarts, L_VAL)
        deployed_cl_1step = _safe_plant_score(
            deployed_p, deployed_plant, val, transition_starts, 1)
        prior_pair_cl = _safe_plant_score(p0, plant_prior, val, vstarts, L_VAL)
        info.setdefault(name, {})["plant_closed_loop"] = {
            "deployed": deployed_cl, "prior": prior_pair_cl,
            "deployed_one_step": deployed_cl_1step,
            "reference_one_step": building_reference_1step,
        }
        # update (not overwrite) so the emitter-calibration "ua" recorded above survives
        info.setdefault(name, {}).update({"rmse_train": sc["rmse_all"], "rmse_val": round(s_new, 3),
                                          "cl_val": round(cl_new, 3), "unc": sc.get("unc"),
                                          **_diag(p_c, ct)})
        heat_cl_new = float("nan")
        if water_info.get("available"):
            try:
                heat_cl_new = mc.closed_loop_heat_score(
                    deployed_p, deployed_plant, val, vstarts, L=L_VAL, storage_c=heat_storage_c,
                    require_measured_start=require_deployment)
            except Exception as err:  # noqa: BLE001
                info.setdefault(name, {})["heat_closed_loop_error"] = str(err)
        info.setdefault(name, {})["heat_cl"] = heat_cl_new
        if name == "controller":
            # This is a compatibility route for a prior that cannot propagate
            # its own internal fan state.  It requires independent held-out
            # one-step evidence and does not claim to beat the raw prior's
            # unavailable full-plant score.
            better = bool(controller_validation.get("generalizes")
                          and _finite(deployed_cl) and _finite(cl_new)
                          and cl_new <= 1.10 * prior_cl and s_new <= 1.20 * prior_rmse)
            acceptance_reason = ("controller_closed_loop_validation" if better
                                 else "controller_validation_failed")
        else:
            better, acceptance_reason = _fit_acceptance(
                prior_rmse, prior_cl, s_new, cl_new,
                building_reference_cl, deployed_cl,
                prior.get("heat_cl", float("nan")), heat_cl_new)
        if better and not actuator_provenance:
            better = False
            acceptance_reason = "actuator_provenance_unavailable"
        if better and not _finite(building_reference_cl):
            better = False
            acceptance_reason = "plant_closed_loop_reference_unavailable"
        if better and not _finite(building_reference_1step):
            better = False
            acceptance_reason = "deployed_one_step_reference_unavailable"
        if (better and not prior_deployable and pi_info.get("available")
                and deployed_plant.get("fcu_pi") is not None
                and not controller_validation.get("generalizes")):
            better = False
            acceptance_reason = "controller_validation_failed"
        # Every acceptance route, including heat-only and open-loop/closed-loop
        # routes, is subject to the same exact deployed-pair guard.
        if better and not _finite(deployed_cl):
            better = False
            acceptance_reason = "plant_closed_loop_unavailable"
        if (better and _finite(building_reference_cl) and _finite(deployed_cl)
                and deployed_cl > 1.10 * building_reference_cl):
            better = False
            acceptance_reason = "deployed_plant_not_validated"
        if (better and _finite(building_reference_1step)
                and (not _finite(deployed_cl_1step)
                     or deployed_cl_1step > 1.10 * building_reference_1step + 0.10)):
            better = False
            acceptance_reason = "deployed_one_step_not_validated"
        if better and not _plant_deployable(deployed_plant, require_source=require_source):
            better = False
            acceptance_reason = "plant_deployability_unavailable"
        info.setdefault(name, {})["acceptance_reason"] = acceptance_reason
        # Rank by the score of the exact pair that would actually be deployed,
        # never by the plant-blind Kalman score of a different pair.
        candidate_val = deployed_cl if _finite(deployed_cl) else float("inf")
        if better and (best_val is None or candidate_val < best_val):
            best, best_plant, info["accepted"] = deployed_p, deployed_plant, name
            best_validated = True
            best_val = candidate_val
            info["_best_val"] = candidate_val
    forced_applied = False
    if force and force != "auto":
        # Forced candidates remain diagnostic: they never become deployment-
        # valid merely by bypassing the gate's acceptance decision.
        if force == "prior":
            best, best_plant, info["accepted"] = p0, plant_prior, "prior"
            best_validated = False
            info["forced"] = "prior"
            forced_applied = True
        elif force in made:
            best, best_plant = made[force]
            best_validated = False
            info["accepted"] = force
            info["forced"] = force
            forced_applied = True
        else:
            info["forced"] = f"{force} unavailable; auto selection kept"

    # Strict candidate-in-the-loop policy validation for the exact (p, plant)
    # pair.  When require_deployment=True this is mandatory: replay scores
    # (closed_loop_score_sim / closed_loop_heat_score) are diagnostics only
    # and can never substitute for a valid free-run policy rollout.  The
    # callback's separate action-matched model_errors drive the Q/P guard.
    policy_validated = False
    policy_error = None
    if require_deployment:
        if policy_validation is None:
            policy_error = "no strict policy_validation callback supplied"
        elif not len(vstarts):
            policy_error = "no held-out segment starts for policy rollout"
        else:
            # Determine the compatible reference pair.  The raw prior is only
            # a valid reference when it is deployable (source maps present for
            # heat_pump, compatible fan state for air).  Otherwise use the
            # documented compatible reference candidate: the training-fitted
            # controller plant paired with the prior building (exact
            # (p0, plant) pairing).  If no compatible reference exists, fail
            # closed with a clear reason.
            reference_plant = (policy_reference_plant if policy_reference_plant is not None
                               else plant)
            if prior_deployable:
                ref_pair = (p0, plant_prior)
                ref_kind = "raw_prior"
            elif _plant_deployable(reference_plant, require_source=require_source):
                # A training-fitted source or controller plant can be the
                # compatible reference even when the raw prior cannot drive
                # the FMU.  If a fallback was applied, this is deliberately
                # the pre-fallback plant so the guard compares distinct models.
                ref_pair = (p0, reference_plant)
                ref_kind = "training_fitted_plant"
            else:
                ref_pair = None
                ref_kind = None
            if ref_pair is None:
                policy_error = (
                    "no compatible reference pair for strict policy validation: "
                    f"raw prior deployable={prior_deployable}, "
                    f"training-fitted plant deployable="
                    f"{_plant_deployable(reference_plant, require_source=require_source)}")
            elif best is None or best_plant is None:
                policy_error = "selected candidate is None; cannot policy-validate"
            else:
                # Build the role bundle: full forecast data + held-out target data.
                # Reference and selected exact pair use identical starts/forecasts/targets.
                policy_starts = _policy_segment_subset(
                    vstarts, (forecast_context or {}).get("max_policy_segments"))
                bundle = {
                    "val": val,
                    "starts": policy_starts,
                    # The free-run optimizer is bounded to a few segments, but
                    # the cheap action-matched model score uses every held-out
                    # segment rather than selecting a convenient subset.
                    "model_starts": np.asarray(vstarts, int),
                    "model_segment_len": L_VAL,
                    "val_start": val_start,
                    "segment_len": (forecast_context or {}).get("policy_segment_len", L_VAL),
                    "forecast": forecast_context,
                }
                # Validate the compatible reference pair and the selected
                # candidate on identical starts/forecasts/targets.
                policy_results = {}
                for label, pv, pplant in (("reference", ref_pair[0], ref_pair[1]),
                                          ("selected", best, best_plant)):
                    try:
                        res = policy_validation(pv, pplant, bundle)
                        policy_results[label] = res
                        if not res.get("valid", False):
                            policy_error = (f"{label} policy rollout invalid: "
                                            f"{res.get('validity_reasons', [])}")
                            break
                        if res.get("model_valid") is False:
                            policy_error = (f"{label} model validation unavailable: "
                                            f"{res.get('model_validation_error', 'unknown error')}")
                            break
                    except Exception as exc:  # noqa: BLE001
                        policy_error = f"{label} policy rollout failed: {exc}"
                        break
                if policy_error is None and len(policy_results) == 2:
                    # Use the same policy comparison for the selected candidate
                    # as for alternatives: free-run Tz is the deployment axis,
                    # while Q/P come from action-matched teacher-forced scoring.
                    # Using model_errors alone here would accept a candidate
                    # whose causal trajectory is worse than the prior.
                    reference_policy_errors, reference_strict = _policy_guard_view(
                        policy_results["reference"])
                    selected_policy_errors, selected_strict = _policy_guard_view(
                        policy_results["selected"])
                    selected_is_reference = (best is ref_pair[0] and best_plant is ref_pair[1])
                    regression = None
                    if reference_strict and not _finite(reference_policy_errors.get("rmse_Tz")):
                        policy_error = "reference policy rollout lacks finite Tz"
                    elif selected_strict and not _finite(selected_policy_errors.get("rmse_Tz")):
                        # A missing selected trajectory metric rejects this
                        # candidate; a valid prior may still be the fallback.
                        regression = "rmse_Tz"
                    elif selected_is_reference and ref_kind != "raw_prior":
                        # A fallback reference is only useful for regression
                        # comparison when it is distinct from the deployment
                        # candidate.  Otherwise this rollout is a self-A/B and
                        # cannot satisfy the distinct-prior validation contract.
                        policy_error = (
                            "selected candidate is identical to the compatible reference pair; "
                            "strict policy validation compared the deployed pair to itself")
                    elif not selected_is_reference:
                        regression = _strict_policy_regression(
                            selected_policy_errors, reference_policy_errors)
                    rejected = None
                    if policy_error is None and regression is not None and not forced_applied:
                        rejected = {
                            "axis": regression,
                            "reference": reference_policy_errors,
                            "selected": selected_policy_errors,
                            "reason": "policy/model regression versus compatible prior",
                        }
                        if ref_kind == "raw_prior":
                            # Keep the compatible prior as the fallback.  The
                            # alternative search below can still select a
                            # candidate that improves every required axis.
                            best, best_plant = ref_pair
                            best_validated = True
                            info["accepted"] = "prior"
                            policy_results["selected"] = policy_results["reference"]
                        else:
                            policy_error = (
                                f"selected policy rollout regressed {regression} "
                                "versus compatible reference")
                    if policy_error is None:
                        policy_validated = True
                        info["policy_rollout"] = {
                            "starts": np.asarray(policy_starts, int).tolist(),
                            "reference_kind": ref_kind,
                            "reference": _policy_result_view(policy_results["reference"]),
                            "selected": _policy_result_view(policy_results["selected"]),
                        }
                        if rejected is not None:
                            info["policy_rollout"]["selected_rejected"] = rejected
                    # Replay scores can be too pessimistic for a plant whose
                    # replay actuator semantics differ from the deployed FMU.
                    # Give every deployable fitted pair a second, independent
                    # chance on the same causal policy rollout.  This is not a
                    # forced-candidate path and never compares a pair to itself.
                    if (policy_error is None and not forced_applied
                            and force in (None, "auto")
                            and info.get("accepted") == "prior"):
                        reference_comparison = _policy_comparison_errors(policy_results["reference"])
                        alternatives = []
                        alternative_report = {}
                        for name, (pv, pplant) in made.items():
                            if pv is best and pplant is best_plant:
                                continue
                            if pv is ref_pair[0] and pplant is ref_pair[1]:
                                continue  # explicit self-comparison guard
                            if not actuator_provenance or not _plant_deployable(
                                    pplant, require_source=require_source):
                                continue
                            if info.get(name, {}).get("acceptance_reason") == "actuator_provenance_unavailable":
                                continue
                            try:
                                result = policy_validation(pv, pplant, bundle)
                            except Exception as exc:  # noqa: BLE001
                                alternative_report[name] = {"valid": False,
                                                            "reason": str(exc)}
                                continue
                            alternative_report[name] = _policy_result_view(result)
                            if not result.get("valid", False):
                                continue
                            if result.get("model_valid") is False:
                                alternative_report[name]["reason"] = result.get(
                                    "model_validation_error", "model validation unavailable")
                                continue
                            comparison = _policy_comparison_errors(result)
                            if _strict_policy_improvement(comparison, reference_comparison):
                                alternatives.append((name, pv, pplant, result))
                        if alternatives:
                            # Select by held-out causal temperature error, with
                            # heat error as a deterministic tie-breaker.
                            name, pv, pplant, result = min(
                                alternatives,
                                key=lambda item: (
                                    float(_policy_comparison_errors(item[3]).get("rmse_Tz", float("inf"))),
                                    float(_policy_comparison_errors(item[3]).get("rmse_Q", float("inf"))),
                                    item[0]))
                            best, best_plant = pv, pplant
                            best_validated = True
                            info["accepted"] = name
                            info[name]["acceptance_reason"] = "strict_policy_closed_loop"
                            policy_results["selected"] = result
                            info["policy_rollout"]["selected"] = _policy_result_view(result)
                            info["policy_rollout"]["candidate_alternatives"] = alternative_report
    info["policy_validated"] = bool(policy_validated)
    if policy_error is not None:
        info["policy_validation_error"] = policy_error

    compatible_best = (best is not None and best_validated and _plant_deployable(
        best_plant, require_source=require_source))
    # Deployment is valid only when the exact pair also passed the strict
    # policy rollout.  Forced candidates stay diagnostic (deployment_valid=False).
    info["deployment_valid"] = bool(compatible_best and not forced_applied
                                    and (policy_validated or not require_deployment))
    info.pop("_best_val", None)
    info["prior"] = {k: round(v, 3) for k, v in prior.items()}
    if require_deployment and not info["deployment_valid"]:
        reason = policy_error or "no compatible validated plant; refit or provide a causal reference"
        error = RefitRequired(reason)
        error.info = info
        raise error
    if best is None:
        # Diagnostic callers still need a concrete model to inspect.  Keep the
        # acceptance state honest: this is a fallback, not a validated prior.
        best, best_plant = p0, plant_prior
        info["fallback"] = "prior_unvalidated"
    return best, best_plant, info


def run_baseline(env, start, days, step_s, schedule=None):
    env.reset(start_time=start, period_s=days * DAY)
    env.comfort_schedule = schedule
    log = []
    while True:
        obs, _, terminated, _, _ = env.step(None)
        interval = obs.get("interval", obs)
        log.append({"t": obs["time"], "T": list(obs["temp"]),
                    "P": interval["p_hp"] + interval["p_pump"] + interval.get("p_ele", 0.0),
                    "q": interval["q_energy"], "q_end": obs["q_energy"],
                    "q_heat": list(np.asarray(interval.get("q_heat", []), float).ravel()),
                    "q_cool": list(np.asarray(interval.get("q_cool", []), float).ravel()),
                    "p_heat": float(interval.get("p_heat", 0.0)),
                    "p_cool": float(interval.get("p_cool", 0.0)),
                    "p_fan": float(interval.get("p_pump", 0.0)),
                    "t_set": list(obs["t_set"]), "price": interval.get("price", env.price_at(obs["time"]))})
        if terminated:
            break
    kpi = env.kpis()
    env.close()
    return kpi, log


def _zone_temperatures(obs, apply_all=False):
    temps = np.asarray(obs["temp"], float)
    return np.array([float(np.mean(temps))]) if apply_all else temps


def _sample_mean(sample, key):
    # Fine-grained FMU samples carry interval-mean weather as well as endpoints.
    # Prefer that mean when it is available; legacy samples use the endpoint mean.
    interval = sample.get("interval") or {}
    if key in interval:
        return interval[key]
    start = np.asarray(sample["start"].get(key, 0.0), float)
    end = np.asarray(sample["end"].get(key, 0.0), float)
    return 0.5 * (start + end)


def _merge_samples(samples):
    """Aggregate fine FMU samples into one interval without losing pulse energy."""
    if len(samples) == 1:
        return samples[0]
    first, last = samples[0], samples[-1]
    dts = np.asarray([float(s["interval"]["dt_s"]) for s in samples], float)
    total = float(dts.sum())
    interval = {"start_time": first["interval"].get("start_time", first["start"].get("time")),
                "end_time": last["interval"].get("end_time", last["end"].get("time")),
                "dt_s": total}
    for key in first["interval"]:
        if key in ("start_time", "end_time", "dt_s"):
            continue
        values = [s["interval"].get(key) for s in samples]
        if any(v is None for v in values):
            continue
        if any(np.asarray(v).ndim > 0 for v in values):
            interval[key] = sum((np.asarray(v, float) * dt for v, dt in zip(values, dts)),
                                np.zeros_like(np.asarray(values[0], float))) / total
        else:
            interval[key] = float(np.dot([float(v) for v in values], dts) / total)
    return {"start": first["start"], "end": last["end"], "interval": interval}


def _estimator_groups(samples, step_s):
    """Group fine KPI samples onto the production-estimator grid anchored at its first sample.

    A sample that crosses a boundary cannot be split without rewinding the FMU;
    reject it rather than feeding a skewed interval to a fixed-DT Kalman filter.
    Samples without timestamps are accepted as already aligned for legacy callers.
    """
    if not samples or step_s is None:
        return samples
    aligned = all(isinstance(s.get("interval"), dict) and "dt_s" in s["interval"]
                  and "time" in s.get("start", {}) and "time" in s.get("end", {})
                  for s in samples)
    if not aligned:
        return samples
    step_s = float(step_s)
    first = samples[0]
    origin = float(first["interval"].get("start_time", first["start"]["time"]))
    grouped = {}
    for sample in samples:
        start = float(sample["interval"].get("start_time", sample["start"]["time"]))
        end = float(sample["interval"].get("end_time", sample["end"]["time"]))
        key = int(math.floor((start - origin + 1e-6) / step_s))
        boundary = origin + (key + 1) * step_s
        if end > boundary + 1e-6:
            raise ValueError(
                f"FMU sample [{start}, {end}] crosses the {step_s:g} s estimator boundary; "
                "choose an integration step that divides the estimator grid")
        grouped.setdefault(key, []).append(sample)
    groups = []
    for key in sorted(grouped):
        merged = _merge_samples(grouped[key])
        dt = float(merged["interval"]["dt_s"])
        if abs(dt - step_s) > 1e-6:
            raise ValueError(
                f"incomplete {step_s:g} s estimator interval at {origin + key * step_s:g}: "
                f"got {dt:g} s; align the control and integration steps")
        groups.append(merged)
    return groups


def _optional_sample_sum(sample, key):
    """Read an optional scalar/vector FMU channel without inventing a zero."""
    if not any(key in sample.get(part, {}) for part in ("interval", "start", "end")):
        return None
    return float(np.sum(_sample_mean(sample, key)))


def _known_heat_parts_sample(p, est, sample):
    """Return direct zone heat, emitter heat and radiant mass heat for one update."""
    tm = np.asarray(est.T, float)[:mc.NZ]
    t_out = float(_sample_mean(sample, "t_out"))
    solar = max(0.0, float(_sample_mean(sample, "solar")))
    internal = float(np.sum(_sample_mean(sample, "internal")))
    qv = float(_sample_mean(sample, "Qv")) if "Qv" in sample.get("interval", {}) or "Qv" in sample.get("start", {}) else 120.0
    split = {}
    for key, obs_key in (("S_rad", "solar_rad"), ("S_con", "solar_con"),
                         ("I_rad", "internal_rad"), ("I_con", "internal_con"),
                         ("I_lat", "internal_lat")):
        value = _optional_sample_sum(sample, obs_key)
        if value is not None:
            split[key] = np.array([value])
    direct, mass, hv = mc.zone_heat_inputs_split(
        p, np.array([solar]), np.array([internal]), np.array([qv]), tm, **split)
    direct = np.asarray(direct, float).ravel()[:mc.NZ]
    mass = np.asarray(mass, float).ravel()[:mc.NZ]
    direct = direct + np.asarray(hv, float).ravel()[:mc.NZ] * (t_out - tm)
    qrad = np.asarray(sample["interval"].get("qrad", np.zeros(mc.NZ)), float).ravel()
    if qrad.size == 0 and mc.NZ == 1:
        # Lumped cases have only total boiler/coil heat, not per-zone emitters.
        qrad = np.array([float(sample["interval"].get("q_energy", 0.0))])
    if qrad.size < mc.NZ:
        qrad = np.pad(qrad, (0, mc.NZ - qrad.size))
    return direct, qrad[:mc.NZ], mass


def _known_heat_sample(p, est, sample):
    """Legacy combined heat diagnostic; estimator updates use the parts above."""
    direct, qrad, mass = _known_heat_parts_sample(p, est, sample)
    return direct + qrad + mass


def advance_bench_estimator(est, samples, p, apply_all=False, estimator_step_s=mc.DT):
    """Advance the production estimator on its 900 s grid.

    The FMU may communicate more finely for KPI integration; those samples are
    aggregated first so the filter does not accidentally take 60 s process-noise
    steps while its model matrices are built for 900 s.
    """
    if apply_all and mc.NZ != 1:
        raise ValueError("a lumped mean measurement requires a one-zone estimator model")
    for sample in _estimator_groups(samples, estimator_step_s):
        direct, qrad, mass = _known_heat_parts_sample(p, est, sample)
        t_out = float(_sample_mean(sample, "t_out"))
        y = _zone_temperatures(sample["end"], apply_all)
        est.step(t_out, t_out + 3.0, direct, y, qrad, mass)


def _apply_fan_dynamics(plant, env, obs=None):
    """Copy the FMU's measured fan-filter parameters and current state."""
    if not env.spec.get("fan_dynamics"):
        return plant
    obs = env._obs() if obs is None else obs
    out = dict(plant)
    out.update({
        "fan_rise_time": float(obs["fan_rise_time"]),
        "fan_filter_order": int(round(float(obs["fan_filter_order"]))),
        "fan_filter_normalized": bool(obs["fan_filter_normalized"]),
        "fan_filter_state0": np.asarray(obs["fan_filter_state"], float).copy(),
    })
    return out


def _apply_valve_dynamics(plant, env, obs=None):
    """Copy FMU valve/pump parameters and the current measured start states.

    This is called only at a reset or at the current receding-horizon origin.
    It never copies a future valve/pump trajectory into a forecast.
    """
    if not env.spec.get("valve_dynamics"):
        return plant
    obs = env._obs() if obs is None else obs
    out = dict(plant)
    out["valve_dynamics"] = {
        "bandwidth": np.asarray(obs["valve_bandwidth"], float).copy(),
        "rise_time": np.asarray(obs["valve_rise_time"], float).copy(),
        "filter_order": np.asarray(obs["valve_filter_order"], float).copy(),
        "filter_normalized": np.asarray(obs["valve_filter_normalized"], bool).copy(),
        "R": np.asarray(obs["valve_R"], float).copy(),
        "leakage": np.asarray(obs["valve_leakage"], float).copy(),
        "delta0": np.asarray(obs["valve_delta0"], float).copy(),
        "pump_threshold": np.asarray(obs["valve_pump_threshold"], float).copy(),
        "nominal_zone_flow": np.asarray(obs["valve_nominal_zone_flow"], float).copy(),
        "pump_nominal_flow": float(obs["pump_nominal_flow"]),
        "pump_rise_time": float(obs["pump_rise_time"]),
        "pump_filter_order": float(obs["pump_filter_order"]),
        "pump_filter_normalized": bool(obs["pump_filter_normalized"]),
        "state0": np.asarray(obs["valve_filter_state"], float).copy(),
        "latch0": np.asarray(obs["valve_latch"], bool).copy(),
        "command0": np.asarray(obs["valve_command"], float).copy(),
        "actual0": np.asarray(obs["valve_actual"], float).copy(),
        "pump_state0": np.asarray(obs["pump_filter_state"], float).copy(),
        "pump_request0": float(obs["pump_request"]),
    }
    # Zone valves, not a constant-flow radiator assumption, own twozone heat.
    out["constant_flow"] = False
    return out


def _apply_pump_dynamics(plant, env, obs=None, n_controlled=None):
    """Refresh the endogenous circulation-pump PI state from the current obs.

    The pump_pi configuration (parameters and measurement zone) is built once
    from the identification dataset by :func:`_pump_plant_from_data`; this
    helper only re-reads the measured integrator, setpoint and the constant
    parameters at the current receding-horizon origin.  Zone inference from a
    single observation is deliberately NOT attempted: at reset all zone
    temperatures can be identical, so no unique match exists.  When the
    current observation does yield a unique zone match it is verified against
    the cached zone (fail closed on contradiction).  A plant without a cached
    pump_pi (no-fit mode) is returned unchanged: the endogenous model requires
    identification.
    """
    if not env.spec.get("pump_pi"):
        return plant
    cached = plant.get("pump_pi")
    if not isinstance(cached, dict) or cached.get("zone") is None:
        # No-fit mode (or an invalid cached config): the endogenous model
        # requires identification, which builds pump_pi from the dataset.
        # Keep the legacy behaviour instead of raising on a degenerate
        # initial observation.
        return plant
    obs = env._obs() if obs is None else obs
    if n_controlled is None:
        spec = env.spec
        zones = spec.get("zones") or []
        n_controlled = len(zones) - len(spec.get("uncontrolled_zones") or [])
    required = ("pump_pi_k", "pump_pi_ti", "pump_pi_ni", "pump_pi_ymin", "pump_pi_ymax",
                "pump_pi_gain", "pump_nominal", "pump_setpoint", "pump_pi_integral",
                "pump_pi_measurement", "pump_error")
    values = {}
    for key in required:
        if key not in obs:
            raise ValueError(f"pump_pi observation is missing required channel '{key}'")
        value = float(obs[key])
        if not math.isfinite(value):
            raise ValueError(f"pump_pi observation channel '{key}' is NaN/inf")
        values[key] = value
    out = dict(plant)
    pump_pi = dict(cached)
    for name, obs_key in (("k", "pump_pi_k"), ("ti", "pump_pi_ti"), ("ni", "pump_pi_ni"),
                          ("ymin", "pump_pi_ymin"), ("ymax", "pump_pi_ymax"),
                          ("gain", "pump_pi_gain"), ("nominal", "pump_nominal"),
                          ("setpoint", "pump_setpoint")):
        pump_pi[name] = values[obs_key]
    out["pump_pi"] = pump_pi
    out["pump_integral0"] = values["pump_pi_integral"]
    out["pump_setpoint0"] = values["pump_setpoint"]
    # Verify consistency only when the current observation yields a unique
    # zone match; at reset (identical zone temperatures) no unique match
    # exists and the cached zone from the identification dataset stands.
    temp = np.asarray(obs.get("temp", []), float).ravel()
    if n_controlled >= 1 and temp.size >= n_controlled:
        measurement = values["pump_pi_measurement"]
        matches = [i for i in range(n_controlled) if abs(temp[i] - measurement) <= 1e-6]
        if len(matches) == 1:
            cached_zone = int(pump_pi["zone"])
            if matches[0] != cached_zone:
                raise ValueError(f"pump_pi measurement uniquely matches controlled zone "
                                 f"{matches[0]} but the identified zone is {cached_zone}")
            # Verified FMU fact: the PI error is setpoint - measurement (a
            # difference, in K, while setpoint/measurement are degC).
            expected_error = values["pump_setpoint"] - measurement
            if not abs(values["pump_error"] - expected_error) < 1e-6:
                raise ValueError(f"pump_error {values['pump_error']:g} K is inconsistent with "
                                 f"setpoint {values['pump_setpoint']:g} - measurement "
                                 f"{measurement:g} = {expected_error:g} K")
    return out


def _pump_plant_from_data(plant, d, n_controlled):
    """Build plant['pump_pi'] from the recorded identification dataset.

    The pump measurement room cannot be inferred from a single observation
    (at reset all zone temperatures can be identical); it is inferred from
    the whole dataset: exactly one controlled zone's Tz column must match the
    recorded pump measurement within 1e-6 degC for (almost) all finite rows.
    The PI parameters are read from the dataset's constant parameter series
    (finite and consistent values required).  Fails closed with ValueError on
    missing/inconsistent parameters or an ambiguous/missing zone match.
    """
    out = dict(plant)
    values = {}
    for name, key in (("k", "pump_pi_k"), ("ti", "pump_pi_ti"), ("ni", "pump_pi_ni"),
                      ("ymin", "pump_pi_ymin"), ("ymax", "pump_pi_ymax"),
                      ("gain", "pump_pi_gain"), ("nominal", "pump_nominal")):
        if key not in d:
            raise ValueError(f"identification dataset lacks the pump parameter series '{key}'")
        series = np.asarray(d[key], float).reshape(-1)
        finite = series[np.isfinite(series)]
        if finite.size == 0:
            raise ValueError(f"dataset pump parameter series '{key}' has no finite values")
        if float(finite.max() - finite.min()) > 1e-9 * max(1.0, abs(float(finite[0]))):
            raise ValueError(f"dataset pump parameter series '{key}' is not a consistent constant")
        values[name] = float(finite[0])
    if "pump_setpoint" not in d:
        raise ValueError("identification dataset lacks the 'pump_setpoint' series")
    sp_series = np.asarray(d["pump_setpoint"], float).reshape(-1)
    sp_finite = sp_series[np.isfinite(sp_series)]
    if sp_finite.size == 0:
        raise ValueError("dataset 'pump_setpoint' series has no finite values")
    setpoint = float(sp_finite[0])
    # Zone inference over all finite rows, using every consistent pairing of
    # the recorded measurement with the zone temperatures: the interval-start
    # measurement against Tz, the interval mean against Tz_interval, and the
    # interval mean against Tz.  A zone qualifies when it matches within
    # 1e-6 degC for (almost) all finite rows of a pairing.
    if "Tz" not in d or "pump_measurement" not in d:
        raise ValueError("identification dataset lacks Tz/pump_measurement for pump zone inference")
    tz = np.asarray(d["Tz"], float)
    if tz.ndim != 2 or tz.shape[1] < n_controlled:
        raise ValueError("dataset Tz does not cover the controlled zones")
    n_rows = tz.shape[0]
    pairings = []
    if "pump_measurement_start" in d:
        pairings.append((np.asarray(d["pump_measurement_start"], float).reshape(-1), tz))
    if "Tz_interval" in d:
        pairings.append((np.asarray(d["pump_measurement"], float).reshape(-1),
                         np.asarray(d["Tz_interval"], float)))
    pairings.append((np.asarray(d["pump_measurement"], float).reshape(-1), tz))
    qualifying = set()
    for meas, temps in pairings:
        if temps.ndim != 2 or temps.shape[0] < n_rows or temps.shape[1] < n_controlled:
            continue
        m = meas[:n_rows]
        t = temps[:n_rows, :n_controlled]
        rows = np.isfinite(m)
        if not rows.any():
            continue
        n_finite = int(rows.sum())
        allowed = max(2, int(0.01 * n_finite))
        for zone in range(n_controlled):
            col = t[rows, zone]
            ok = np.isfinite(col) & (np.abs(col - m[rows]) <= 1e-6)
            if int((~ok).sum()) <= allowed:
                qualifying.add(zone)
    if len(qualifying) != 1:
        raise ValueError(f"pump zone inference over the identification dataset found "
                         f"{len(qualifying)} controlled zones matching the pump measurement "
                         f"within 1e-6 degC for (almost) all rows; exactly one is required")
    zone = int(qualifying.pop())
    out["pump_pi"] = {
        "k": values["k"], "ti": values["ti"], "ni": values["ni"],
        "ymin": values["ymin"], "ymax": values["ymax"],
        "gain": values["gain"], "nominal": values["nominal"],
        "zone": zone, "setpoint": setpoint,
    }
    out["pump_setpoint0"] = setpoint
    if "pump_integral_start" in d:
        integral = np.asarray(d["pump_integral_start"], float).reshape(-1)
        if integral.size and np.isfinite(integral[0]):
            out["pump_integral0"] = float(integral[0])
    return out


def _water_topology_supported(data):
    """Return false only for an explicitly unsupported water topology.

    Legacy datasets without metadata retain their old behavior; newly recorded
    mixed/multi-tank datasets are never silently treated as one tank.
    """
    topology = data.get("water_topology") if hasattr(data, "get") else None
    if not topology:
        return True
    return isinstance(topology, dict) and bool(topology.get("supported_single_tank", True))


def _disable_water_storage(plant):
    """Remove water-state parameters that would average unsupported tanks."""
    out = dict(plant)
    for key in ("storage_c", "storage_T0", "storage_ua", "storage_off_ua",
                "storage_amb", "storage_t_max", "emitter_q0"):
        out.pop(key, None)
    out["water_storage_unavailable"] = True
    return out


def _storage_plant(plant, obs, emitter_tau=None):
    """Derive bench water-storage and optional emitter-lag states from the FMU.

    FMU cases that expose water states get a physical single-tank approximation:
    capacity is the measured water mass times water's specific heat, and the
    current measured mean temperature initialises the tank.  Cases without those
    states retain their original algebraic plant model.
    """
    out = dict(plant)
    if not _water_topology_supported(obs):
        return _disable_water_storage(out)
    mass = np.asarray(obs.get("water_mass", []), float)
    water = np.asarray(obs.get("water", []), float)
    if mass.size or water.size:
        # Use exactly the same measured-state aggregation as closed-loop
        # validation.  In particular, multiple temperatures are mass-weighted
        # only with their matching masses; they are never averaged as one tank.
        water_data = {
            "Tw_start": (water.reshape(1, -1) if water.size
                         else np.full((1, 1), np.nan)),
            "Tw": (water.reshape(1, -1) if water.size
                   else np.full((1, 1), np.nan)),
            "water_topology": obs.get("water_topology"),
        }
        if mass.size:
            water_data["water_mass_start"] = mass.reshape(1, -1)
            water_data["water_mass"] = mass.reshape(1, -1)
        capacity, measured_tw = mc._measured_water_observation(water_data, 0)
        if capacity is not None:
            out["storage_c"] = capacity  # J/K; water cp
            out.setdefault("storage_ua", 0.0)
            out.setdefault("storage_off_ua", float(np.sum(out.get("UA", []))))
        if measured_tw is not None and float(out.get("storage_c", 0.0)) > 0.0:
            out["storage_T0"] = measured_tw
    temp = np.asarray(obs.get("temp", []), float)
    if temp.size:
        out["storage_amb"] = float(np.mean(temp))
    if emitter_tau is not None:
        out["emitter_tau"] = float(emitter_tau)
    if float(out.get("emitter_tau", 0.0) or 0.0) > 0.0:
        temp = np.asarray(obs.get("temp", []), float)
        q0 = np.asarray(obs.get("qrad", np.zeros(mc.NC)), float).ravel()
        if out.get("source_q") is not None and q0.size == mc.NC:
            # Direct-source cases measure the actual emitter heat; do not
            # replace it with UA*(water-room), which is only the passive part.
            pass
        elif water.size and temp.size and water.size == temp.size == mc.NC:
            q0 = np.asarray(out["UA"], float) * np.maximum(water - temp, 0.0)
        elif mc.NC == 1 and water.size and temp.size:
            q0 = np.array([float(out["UA"][0]) *
                           max(float(np.mean(water)) - float(np.mean(temp)), 0.0)])
        q0 = np.asarray(q0, float).ravel()[:mc.NC]
        if q0.size < mc.NC:
            q0 = np.pad(q0, (0, mc.NC - q0.size))
        out["emitter_q0"] = np.maximum(np.nan_to_num(q0, nan=0.0), 0.0)
    return out


def _plant_q_loss_w(plant):
    """Constant pipe/standby loss (W) that plan_terms adds when Qsrc is absent.

    When the plant carries an identified circuit-loss model, simulate()
    already includes those losses in the emitted Qsrc, so the constant
    q_loss must be zeroed to avoid double counting (issue #55 P3).
    """
    if plant is None or mc.emits_circuit_qsrc(plant):
        return 0.0
    return float(plant.get("q_loss", 0.0) or 0.0)


def _apply_measured_safe_band(ctx, squared_errors, min_samples=8, max_samples=48,
                              control_pref=None):
    """Narrow scored/control lower bands using only causal endpoint errors.

    Legacy callers use one error column per controlled zone.  With an official
    ``score_map``, errors are collected per mapped model zone (including a
    measured passive room), but a passive room gets no invented preference:
    its raw official lower band is left unchanged.  Controlled official score
    columns receive the same one-sided narrowing as the legacy scored band.
    """
    pref = np.asarray(ctx["pref"], float)
    if pref.ndim != 2:
        raise ValueError("safe_band requires a (time, zone) preference matrix")
    n_controlled = pref.shape[1]
    control_pref = pref if control_pref is None else np.asarray(control_pref, float)
    if control_pref.shape != pref.shape:
        raise ValueError("control_pref must have the same (time, zone) shape as pref")
    score_map = ctx.get("score_map")
    if score_map is None:
        error_indices = list(range(n_controlled))
    else:
        error_indices = _integral_index_vector(
            score_map["error_zone_indices"], "score_map error_zone_indices"
        ).tolist()
        if any(i < 0 or i >= mc.NZ for i in error_indices):
            raise ValueError("score_map has invalid error_zone_indices")
        if any(i not in error_indices for i in range(n_controlled)):
            raise ValueError("score_map error history does not cover every controlled zone")
    n_errors = len(error_indices)
    history = np.asarray(squared_errors, float)
    if history.ndim == 1:
        if history.size % n_errors:
            raise ValueError("safe-band error history has the wrong zone dimension")
        history = history.reshape(-1, n_errors)
    elif history.ndim == 2:
        if history.shape[1] != n_errors:
            raise ValueError("safe-band error history has the wrong zone dimension")
    else:
        raise ValueError("safe-band error history must be a vector or a (samples, zones) matrix")
    if history.size:
        history = history[-max_samples:]
    rmse = []
    for z in range(n_errors):
        values = history[:, z] if history.size else np.array([])
        values = values[np.isfinite(values)]
        rmse.append(float(np.sqrt(np.mean(values))) if len(values) >= min_samples else None)
    band = np.asarray(crit.safe_band(1.0, rmse, fallback_cold=1.0, floor=0.25), float)
    band_by_zone = {zone: band[index] for index, zone in enumerate(error_indices)}
    controlled_band = np.asarray([band_by_zone[zone] for zone in range(n_controlled)], float)
    # Narrowing is one-sided: an already stricter band is never widened.
    ctx["lower"] = np.maximum(np.asarray(ctx["lower"], float),
                              pref - controlled_band[None, :])
    if "tail_lower" in ctx and "tail_pref" in ctx:
        tail_pref = np.asarray(ctx["tail_pref"], float)
        ctx["tail_lower"] = np.maximum(np.asarray(ctx["tail_lower"], float),
                                       tail_pref - controlled_band[None, :])
    ctx["control_lower"] = np.maximum(np.asarray(ctx["control_lower"], float),
                                      control_pref - controlled_band[None, :])
    if score_map is not None:
        model_indices = _integral_index_vector(
            score_map["model_zone_indices"], "score_map model_zone_indices"
        ).tolist()
        if any(i < 0 or i >= mc.NZ for i in model_indices):
            raise ValueError("score_map model_zone_indices exceed the model zones")
        score_lower = np.asarray(ctx["score_lower"], float)
        if score_lower.ndim == 1:
            score_lower = score_lower.reshape(-1, 1)
        if score_lower.ndim != 2 or score_lower.shape[1] != len(model_indices):
            raise ValueError("score_lower does not match score_map")
        for column, zone in enumerate(model_indices):
            if zone >= n_controlled:
                continue  # no passive preference is invented
            candidate = pref[:, zone] - band_by_zone[zone]
            score_lower[:, column] = np.maximum(score_lower[:, column], candidate)
        ctx["score_lower"] = score_lower
        if "tail_score_lower" in ctx and "tail_pref" in ctx:
            tail_pref = np.asarray(ctx["tail_pref"], float)
            tail_score = np.asarray(ctx["tail_score_lower"], float)
            if tail_score.ndim == 1:
                tail_score = tail_score.reshape(-1, 1)
            if tail_score.ndim != 2 or tail_score.shape[1] != len(model_indices):
                raise ValueError("tail_score_lower does not match score_map")
            for column, zone in enumerate(model_indices):
                if zone >= n_controlled:
                    continue
                candidate = tail_pref[:, zone] - band_by_zone[zone]
                tail_score[:, column] = np.maximum(tail_score[:, column], candidate)
            ctx["tail_score_lower"] = tail_score
    return rmse


def _measured_endpoint_squared_errors(opt, obs, control_substeps, apply_all=False,
                                      zone_indices=None):
    """Squared measured-minus-predicted endpoint errors for selected model zones.

    ``opt['res']['T']`` is the prediction for the plan whose first block was
    just applied.  Row ``control_substeps`` is the endpoint of that applied
    interval; ``obs`` is the measurement at that same endpoint.  Missing or
    non-finite measurements remain NaN and are excluded by the safe-band RMSE.
    ``zone_indices`` is used only for an explicit official score map; legacy
    callers retain the controlled-prefix behavior.
    """
    predicted = np.asarray(opt["res"]["T"], float)
    if predicted.ndim != 2 or len(predicted) <= control_substeps:
        raise ValueError("MPC prediction does not contain the applied interval endpoint")
    if predicted.shape[1] < mc.NZ:
        raise ValueError("MPC prediction does not contain every model zone")
    measured = np.asarray(_zone_temperatures(obs, apply_all), float).ravel()
    if zone_indices is not None:
        indices = _integral_index_vector(zone_indices, "zone_indices")
        if np.any(indices < 0) or np.any(indices >= mc.NZ) \
                or np.any(indices >= measured.size):
            raise ValueError("zone_indices exceed measured or predicted model-zone dimensions")
        predicted = predicted[control_substeps, indices]
        measured = measured[indices]
    elif apply_all:
        # The lumped fit target is the mean of all FMU/model zones.  Compare
        # the same representation on both sides, never the first zone alone.
        predicted = np.array([np.mean(predicted[control_substeps, :mc.NZ])])
        if measured.size != 1:
            raise ValueError("lumped endpoint measurement must contain one mean temperature")
    else:
        predicted = predicted[control_substeps, :mc.NC]
        measured = measured[:mc.NC]
    if measured.size != predicted.size:
        raise ValueError("measured and predicted zone dimensions do not match")
    with np.errstate(invalid="ignore"):
        return (measured - predicted) ** 2


def _mpc_grid_sizes(step_s, horizon_h, tail_h):
    """Validate the bench grid before any weather scan or FMU step.

    The grey-box model advances in 900 s rows.  A control action can cover
    several rows, but the horizon and reference tail must contain complete
    control intervals; otherwise the schedule/terminal indexing would silently
    floor or clip a forecast.
    """
    step_s = float(step_s)
    horizon_h = float(horizon_h)
    tail_h = float(tail_h)
    if step_s <= 0 or horizon_h <= 0 or tail_h <= 0:
        raise ValueError("step, horizon and tail must be positive")
    control_substeps_float = step_s / mc.DT
    control_substeps = int(round(control_substeps_float))
    if control_substeps < 1 or abs(control_substeps_float - control_substeps) > 1e-9:
        raise ValueError("control step must be a positive multiple of the 900 s model step")
    horizon_rows_float = horizon_h * 4.0
    tail_h = min(tail_h, horizon_h)
    tail_rows_float = tail_h * 4.0
    n_h = int(round(horizon_rows_float))
    tail_n = int(round(tail_rows_float))
    if n_h < 1 or tail_n < 1 or abs(horizon_rows_float - n_h) > 1e-9 \
            or abs(tail_rows_float - tail_n) > 1e-9:
        raise ValueError("horizon and tail must be whole multiples of the 900 s model step")
    if n_h % control_substeps or tail_n % control_substeps:
        raise ValueError(
            f"horizon and tail must contain whole {step_s:g} s control intervals; "
            f"got horizon={n_h} and tail={tail_n} model rows for {control_substeps} rows/control step")
    return n_h, tail_n, control_substeps


def _thermal_plan(spec):
    """Whether the FMU's KPI energy includes a thermal fuel input.

    Explicit metadata wins.  For older specs, a source-heat channel plus a
    separate gas/input channel and no heat-pump electric channel is the
    physical declaration of a gas/thermal plan; do not infer it from a case
    name or tune it per benchmark.
    """
    if "thermal_plan" in spec:
        return bool(spec["thermal_plan"])
    return bool(spec.get("source_heat") and spec.get("q_energy")
                and not spec.get("p_hp"))


def _mpc_optimiser_options(spec):
    """Return the case-independent optimizer options used by production MPC.

    Keep this in one place so strict candidate validation cannot silently use
    a different decision space from the controller that will be deployed.
    """
    if spec.get("fan_only") and not spec.get("internal_fcu_control"):
        return {"shift_set": (0.0,), "zone_offsets": (0.0,), "sup_delta": (0,)}
    return {}


def _control_band_intersection(start, end, lower_width=1.0, upper_width=3.0):
    """Return hard bounds for a held command without inventing a start KPI.

    BOPTEST counts comfort at the interval endpoint, not at its start.  Use the
    start/end intersection when it exists; for a large setback where the two
    bands are disjoint, fall back per zone to the endpoint KPI band.  Raising
    an error here would make ordinary night setbacks impossible even though
    the start temperature is not a scored KPI.
    """
    start = np.asarray(start, float)
    end = np.asarray(end, float)
    if start.shape != end.shape:
        raise ValueError("start and endpoint comfort schedules must have the same shape")
    lower = np.maximum(start - lower_width, end - lower_width)
    upper = np.minimum(start + upper_width, end + upper_width)
    disjoint = lower > upper + 1e-9
    lower = np.where(disjoint, end - lower_width, lower)
    upper = np.where(disjoint, end + upper_width, upper)
    return lower, upper


def _official_year_origin(env, time_origin, year_start=None):
    """Pin one official resource year origin for a complete forecast window.

    The live KPI accumulator pins its origin at the first observed sample.
    Reuse it only for the same live window; otherwise a forecast could silently
    use a different exact-boundary/year-wrap convention than the KPI being
    audited.  An explicit origin is allowed for a fresh forecast context, but
    must agree with an already pinned accumulator.
    """
    time_origin = float(time_origin)
    if not math.isfinite(time_origin):
        raise ValueError("official forecast time origin must be finite")
    accumulator = getattr(env, "_official_accumulator", None)
    year_s = float(getattr(accumulator, "year_s", DEFAULT_YEAR_S))
    if not math.isfinite(year_s) or year_s <= 0.0:
        raise ValueError("official KPI year length must be positive and finite")
    expected = math.floor(time_origin / year_s) * year_s
    pinned = getattr(accumulator, "_year_start", None)
    pinned = None if pinned is None else float(pinned)
    if pinned is not None and not math.isfinite(pinned):
        raise ValueError("official KPI accumulator has a non-finite year origin")
    if pinned is not None and abs(pinned - expected) > 1e-6:
        raise ValueError(
            f"official accumulator year origin {pinned:g} does not match forecast "
            f"window origin {expected:g}; reset the live window or use a fresh forecast context"
        )
    if year_start is not None:
        origin = float(year_start)
        if not math.isfinite(origin):
            raise ValueError("explicit official year origin must be finite")
        if pinned is not None and abs(origin - pinned) > 1e-6:
            raise ValueError(
                f"explicit official year origin {origin:g} disagrees with live KPI origin {pinned:g}"
            )
        return origin
    return expected if pinned is None else pinned


def _integral_index_vector(values, label):
    """Return an integral index vector without silently truncating floats."""
    array = np.asarray(values, float)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{label} must be a non-empty one-dimensional index vector")
    if (not np.all(np.isfinite(array))
            or not np.all(array == np.floor(array))):
        raise ValueError(f"{label} must contain finite integral indices")
    return array.astype(int)


def _validate_official_lumped_spec(spec):
    """Reject a mean-temperature model for per-zone official KPI scoring.

    A lumped fit has one mean temperature and total source heat.  It is a valid
    fit basis only for a genuine one-zone official case.  Multi-zone or
    passive-zone official sources require their own measured zone vectors;
    silently scoring that mean against per-zone bands would be a different,
    unvalidated KPI contract.
    """
    controlled = controlled_zone_ids(spec)
    passive = [str(z["id"]) for z in spec.get("uncontrolled_zones", [])]
    if len(controlled) != 1 or passive:
        raise ValueError(
            "official lumped comfort requires a genuine one-zone model with no passive zones; "
            "use the full per-zone model for this case"
        )


def _official_score_map(env, *, apply_all=False, model_zone_ids=None):
    """Bind every official KPI signal to an exact model zone by channel/ID."""
    case = env._official_case
    bindings = getattr(env, "_zone_bindings", None) or zone_bindings(env.spec)
    ids = list(model_zone_ids) if model_zone_ids is not None else list(mc.ZONES)
    if len(ids) != len(set(ids)):
        raise ValueError("model zone IDs must be unique")
    controlled = list(bindings["controlled_zone_ids"])
    if tuple(ids[:len(controlled)]) != tuple(controlled):
        raise ValueError("model controlled-zone order does not match the bench binding")
    if apply_all:
        _validate_official_lumped_spec(env.spec)
    temp_zone = bindings["temp_zone_by_signal"]
    source_by_signal = {
        signal: source for source in case.sources for signal in source.signals
    }
    signals = list(case.signals)
    model_zones = []
    model_indices = []
    source_zone_ids = []
    for signal in signals:
        if signal not in temp_zone or signal not in source_by_signal:
            raise ValueError(f"official signal {signal!r} has no declared zone binding")
        zone = temp_zone[signal]
        if zone not in ids:
            raise ValueError(f"official signal {signal!r} maps to unknown model zone {zone!r}")
        model_zones.append(zone)
        model_indices.append(ids.index(zone))
        source_zone_ids.append(source_by_signal[signal].zone_id)
    missing = [zone for zone in controlled if zone not in model_zones]
    if missing:
        raise ValueError(f"official KPI sources do not cover controlled zones: {missing}")
    if apply_all and (len(controlled) != 1 or len(ids) != 1
                      or len(signals) != 1 or model_indices[0] != 0):
        raise ValueError("lumped control cannot represent the official multi-zone score view")
    error_indices = tuple(sorted(set(range(len(controlled))).union(model_indices)))
    return {
        "signals": tuple(signals),
        "source_zone_ids": tuple(source_zone_ids),
        "model_zone_ids": tuple(ids),
        "controlled_zone_ids": tuple(controlled),
        "model_zone_indices": tuple(model_indices),
        "controlled": tuple(zone in set(controlled) for zone in model_zones),
        "error_zone_indices": error_indices,
    }


def _sample_official_signal_bands(case, times_s, year_start, year_s=DEFAULT_YEAR_S):
    """Sample official bands in ``case.signals`` order, without edge clipping."""
    query = np.asarray(times_s, float)
    if query.ndim != 1 or not len(query):
        raise ValueError("official band query times must be a non-empty vector")
    if not np.all(np.isfinite(query)):
        raise ValueError("official band query times must be finite")
    lower_columns = []
    upper_columns = []
    for source in case.sources:
        lower, upper = case.sample_setpoints(
            source.zone_id, query, interpolation="forward_fill",
            allow_extrapolate=False, wrap_year=True, year_s=year_s,
            year_start=year_start,
        )
        for _ in source.signals:
            lower_columns.append(lower)
            upper_columns.append(upper)
    if len(lower_columns) != len(case.signals):
        raise ValueError("official signal/band mapping is inconsistent")
    return np.column_stack(lower_columns), np.column_stack(upper_columns)


def _controlled_official_bands(lower, upper, model_indices, n_controlled):
    """Aggregate exact signals to controlled model zones, never to passive ones."""
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    if lower.ndim == 1:
        lower = lower.reshape(-1, 1)
    if upper.ndim == 1:
        upper = upper.reshape(-1, 1)
    model_indices = _integral_index_vector(model_indices, "official model_zone_indices").tolist()
    if lower.ndim != 2 or upper.shape != lower.shape \
            or lower.shape[1] != len(model_indices):
        raise ValueError("official band matrix does not match score_map")
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) \
            or np.any(lower > upper + 1e-9):
        raise ValueError("official source contains an empty or non-finite band")
    result_lower = np.empty((lower.shape[0], n_controlled), float)
    result_upper = np.empty((upper.shape[0], n_controlled), float)
    for zone in range(n_controlled):
        columns = [i for i, model_zone in enumerate(model_indices) if model_zone == zone]
        if not columns:
            raise ValueError(f"no official signal maps to controlled zone {zone}")
        # Multiple KPI signals for one physical zone all constrain actuation;
        # use the strictest band rather than averaging contradictory sources.
        result_lower[:, zone] = np.max(lower[:, columns], axis=1)
        result_upper[:, zone] = np.min(upper[:, columns], axis=1)
        if np.any(result_lower[:, zone] > result_upper[:, zone] + 1e-9):
            raise ValueError(f"conflicting official bands for controlled zone {zone}")
    return result_lower, result_upper


def _intersect_official_control_bands(start_lower, start_upper, end_lower, end_upper):
    """Intersect start/end official bands with the established setback fallback."""
    start_lower = np.asarray(start_lower, float)
    start_upper = np.asarray(start_upper, float)
    end_lower = np.asarray(end_lower, float)
    end_upper = np.asarray(end_upper, float)
    if not (start_lower.shape == start_upper.shape == end_lower.shape == end_upper.shape):
        raise ValueError("official start/end control bands have different shapes")
    lower = np.maximum(start_lower, end_lower)
    upper = np.minimum(start_upper, end_upper)
    disjoint = lower > upper + 1e-9
    lower = np.where(disjoint, end_lower, lower)
    upper = np.where(disjoint, end_upper, upper)
    if np.any(lower > upper + 1e-9):
        raise ValueError("official control band is empty")
    return lower, upper


def _official_band_fields(env, s_idx, comfort_s_idx, time_origin, *,
                          apply_all=False, year_start=None, model_zone_ids=None,
                          score_end_s_idx=None):
    """Build raw per-signal score bands and controlled-only command bands.

    ``score_end_s_idx`` optionally supplies a different right-endpoint grid for
    the per-signal score bands.  The bench uses this for the 900 s physical
    guard while retaining the block-end grid for held actuator commands.  At
    official KPI endpoints both grids are identical.
    """
    case = env._official_case
    score_map = _official_score_map(
        env, apply_all=apply_all, model_zone_ids=model_zone_ids
    )
    # Reuse the exact binding that produced score_map; do not recompute a
    # potentially different controlled-zone order for band aggregation.
    n_controlled = len(score_map["controlled_zone_ids"])
    origin = _official_year_origin(env, time_origin, year_start)
    accumulator = getattr(env, "_official_accumulator", None)
    year_s = float(getattr(accumulator, "year_s", DEFAULT_YEAR_S))
    s_idx = _integral_index_vector(s_idx, "official forecast start indices")
    comfort_s_idx = _integral_index_vector(comfort_s_idx, "official forecast endpoint indices")
    if s_idx.shape != comfort_s_idx.shape:
        raise ValueError("official forecast start and endpoint index dimensions differ")
    if score_end_s_idx is not None:
        score_end_s_idx = _integral_index_vector(
            score_end_s_idx, "official score endpoint indices"
        )
        if score_end_s_idx.shape != comfort_s_idx.shape:
            raise ValueError("official score and command endpoint index dimensions differ")
    start_times = float(time_origin) + s_idx * mc.DT
    end_times = float(time_origin) + comfort_s_idx * mc.DT
    start_lower, start_upper = _sample_official_signal_bands(case, start_times, origin, year_s=year_s)
    end_lower, end_upper = _sample_official_signal_bands(case, end_times, origin, year_s=year_s)
    if score_end_s_idx is None:
        score_end_lower, score_end_upper = end_lower, end_upper
    else:
        score_end_times = float(time_origin) + score_end_s_idx * mc.DT
        score_end_lower, score_end_upper = _sample_official_signal_bands(
            case, score_end_times, origin, year_s=year_s
        )
    start_controlled = _controlled_official_bands(
        start_lower, start_upper, score_map["model_zone_indices"], n_controlled
    )
    end_controlled = _controlled_official_bands(
        end_lower, end_upper, score_map["model_zone_indices"], n_controlled
    )
    control_lower, control_upper = _intersect_official_control_bands(
        start_controlled[0], start_controlled[1], end_controlled[0], end_controlled[1]
    )
    return {
        "score_map": score_map,
        "score_lower": score_end_lower,
        "score_upper": score_end_upper,
        "lower": end_controlled[0],
        "upper": end_controlled[1],
        "control_lower": control_lower,
        "control_upper": control_upper,
    }


def _common_setpoint_command(sp_full, planned_mean, lower, upper):
    """Map one lumped setpoint onto zone schedules without changing its mean.

    The optimizer sees the mean schedule.  Applying its planned mean through a
    common shift preserves zone-to-zone schedule differences while respecting
    every zone's hard bounds.  Bisection is monotone because each clipped zone
    is non-decreasing in the common shift.  An infeasible mean is an explicit
    topology/band error, never a silent comfort-band bypass.
    """
    sp_full = np.asarray(sp_full, float).ravel()
    lower = np.asarray(lower, float).ravel()
    upper = np.asarray(upper, float).ravel()
    if not (sp_full.size == lower.size == upper.size) or not sp_full.size:
        raise ValueError("lumped command and zone bands must have the same non-empty shape")
    if not np.isfinite(planned_mean) or np.any(~np.isfinite(sp_full)) \
            or np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        raise ValueError("lumped setpoint command contains non-finite values")
    if np.any(lower > upper + 1e-9):
        raise ValueError("lumped command has an empty zone comfort band")

    def command(delta):
        return np.clip(sp_full + delta, lower, upper)

    # At delta_lo every zone is at its lower bound; at delta_hi every zone is
    # at its upper bound.  Thus these are the exact feasible mean endpoints.
    delta_lo = float(np.min(lower - sp_full))
    delta_hi = float(np.max(upper - sp_full))
    mean_lo = float(np.mean(lower))
    mean_hi = float(np.mean(upper))
    target = float(planned_mean)
    tol = 1e-9
    if target < mean_lo - tol or target > mean_hi + tol:
        raise ValueError(f"lumped planned mean {target:.6g} K is outside the feasible zone-band mean "
                         f"[{mean_lo:.6g}, {mean_hi:.6g}] K")
    target = float(np.clip(target, mean_lo, mean_hi))
    lo, hi = delta_lo, delta_hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.mean(command(mid))) < target:
            lo = mid
        else:
            hi = mid
    return command(0.5 * (lo + hi))


def _safe_band_prediction_error(history, obs, obs_time):
    """Return a causal 1 h-lead error from a previously stored MPC plan.

    A plan is useful for the safe band only when it was made exactly one hour
    before the measurement and its prediction contains that measurement's
    900 s row.  Other lead times are not silently relabelled as 1 h errors.
    """
    target_origin = float(obs_time) - 3600.0
    candidates = [r for r in history if abs(float(r["origin"]) - target_origin) <= 1e-6]
    if not candidates:
        return None
    record = candidates[-1]
    row_float = (float(obs_time) - float(record["origin"])) / mc.DT
    row = int(round(row_float))
    if abs(row_float - row) > 1e-6 or row < 0 or row >= len(record["T"]):
        return None
    return _measured_endpoint_squared_errors(
        {"res": {"T": record["T"]}}, obs, row, record["apply_all"],
        zone_indices=record.get("zone_indices"))


def _update_safe_band_history(history, errors, obs_time, max_age_s=48 * 3600.0):
    """Aggregate causal 1 h-lead squared errors into at most 48 hourly samples."""
    errors = np.asarray(errors, float)
    if errors.ndim == 0:
        errors = errors.reshape(1)
    if errors.ndim != 1 or not len(errors):
        raise ValueError("safe-band errors must be a non-empty zone vector")
    if any(item["sum"].shape != errors.shape for item in history.values()):
        raise ValueError("safe-band error zone dimension changed during the episode")
    bucket = int(math.floor(float(obs_time) / 3600.0))
    entry = history.get(bucket)
    if entry is not None and entry["sum"].shape != errors.shape:
        raise ValueError("safe-band error zone dimension changed within an hourly bucket")
    if entry is None:
        entry = {"sum": np.zeros_like(errors), "count": np.zeros_like(errors),
                 "last": float(obs_time)}
        history[bucket] = entry
    finite = np.isfinite(errors)
    entry["sum"] += np.where(finite, errors, 0.0)
    entry["count"] += finite.astype(float)
    entry["last"] = max(float(entry["last"]), float(obs_time))
    cutoff = float(obs_time) - float(max_age_s)
    for key in list(history):
        if history[key]["last"] < cutoff:
            del history[key]
    result = []
    for key in sorted(history):
        item = history[key]
        result.append(np.divide(item["sum"], item["count"],
                                out=np.full_like(item["sum"], np.nan), where=item["count"] > 0))
    return result


def run_mpc(env, weather, schedule, p, plant, start, days, step_s, weather_start=0.0, horizon_h=36.0,
            tail_h=24.0, apply_all=False, official_comfort=False):
    """Receding horizon: optimise() each control step on the fitted model, apply first block."""
    n_h, tail_n, control_substeps = _mpc_grid_sizes(step_s, horizon_h, tail_h)
    if control_substeps > n_h:
        raise ValueError("control step exceeds the MPC horizon")
    if apply_all and (mc.NC != 1 or mc.NZ != 1):
        raise ValueError("apply_all/lumped control requires a genuine one-zone optimizer model")
    if apply_all and official_comfort:
        _validate_official_lumped_spec(env.spec)
    if float(days) <= 0:
        raise ValueError("evaluation period must be positive")
    period_s = float(days) * DAY
    period_rows = period_s / mc.DT
    if abs(period_rows - round(period_rows)) > 1e-9:
        raise ValueError("evaluation period must span whole 900 s model rows")
    env.reset(start_time=start, period_s=period_s)
    env.comfort_schedule = schedule
    pi_spec = env.spec.get("pi")
    cool_pi_spec = env.spec.get("pi_cool")
    if pi_spec:
        plant["pi_integral0"] = float(env._get(pi_spec["integral"]))
    if cool_pi_spec:
        plant["pi_cool_integral0"] = float(env._get(cool_pi_spec["integral"]))
        plant["cooling_mode0"] = bool(env._get_boolean(cool_pi_spec["switch"]))
    actuator_spec = env.spec["inputs"].get("actuator")
    if env.spec.get("valve_dynamics"):
        # The twozone pump request is generated by the zone valves.  Do not
        # turn the legacy scalar pump channel into an independent MPC decision.
        actuator_spec = None
    if env.spec.get("internal_fcu_control"):
        # The internal heating/cooling PI loops coordinate fan and coil supply.
        # An independent fan overwrite can force cooling while the heating PI
        # output is zero, so leave this actuator under the FMU controller.
        actuator_spec = None
    elif actuator_spec and not actuator_spec.get("override", True):
        # The pump remains owned by the FMU controller.  It is not an MPC
        # decision and its future baseline measurement is not a forecast.
        actuator_spec = None
    # The supply input exists independently of whether the pump can be
    # overridden.  Always use the FMU's declared limits, including for a
    # non-override pump; a hardcoded fallback must not change the identified
    # actuation regime between identification and evaluation.
    supply_limits = (env.supply_limits() if hasattr(env, "supply_limits") else None) or (20.0, 50.0)
    # 20 C is the bench's documented off/low supply state.  It is useful as
    # a model off-state even when the FMU's continuous pump override is unsafe.
    off_supply = 20.0 if env.spec["inputs"].get("supply") else None
    # Non-override pumps were cleared above.  Any remaining actuator is
    # explicitly deployable, including a binary boiler pump alongside a
    # supply-temperature actuator; keep it as an independent MPC decision.
    explicit_actuator = bool(actuator_spec)
    sp_model = schedule.mean(axis=1, keepdims=True) if apply_all else schedule
    # Use the same estimator as production.  Fine FMU samples are aggregated
    # back onto its 900 s grid even when the control action is held for an hour.
    est = mc.Estimator(p)
    obs_init = env._obs()
    if not _water_topology_supported(obs_init):
        plant = _disable_water_storage(plant)
    plant = _apply_fan_dynamics(plant, env, obs_init)
    plant = _apply_valve_dynamics(plant, env, obs_init)
    plant = _apply_pump_dynamics(plant, env, obs_init)
    mc._require_fan_filter_compatible(plant)
    if not env.spec["inputs"].get("supply"):
        # There is no supply actuator in this test case.  Do not invent a 38 C
        # decision that the FMU never receives: use the measured supply state
        # and let the real pump/fan/setpoint actuators carry the control.
        source_sup = float(np.mean(obs_init.get("t_sup", 38.0)))
        supply_limits = (source_sup, source_sup)
    plant = _storage_plant(plant, obs_init, emitter_tau=env.spec.get("emitter_tau"))
    # A fresh evaluation FMU can have a different initial state from the end
    # of identification.  Always anchor the filter to this episode's first
    # measurement; identification history is not continuous with this reset.
    est.init(_zone_temperatures(obs_init, apply_all))
    log = []
    init = None
    # Safe-band samples are causal 1 h prediction/measurement pairs, aggregated
    # per hour and retained for 48 h.  Control-call count is not a lead-time
    # proxy: 900 s and 3600 s control steps have different prediction leads.
    squared_errors = []
    safe_band_history = {}
    prediction_history = []
    t = float(start)
    evaluation_end = t + period_s
    while t < evaluation_end - 1e-9:
        # Correct the storage/PI state from the latest FMU measurement before
        # every receding-horizon plan; the building estimator remains separate.
        if pi_spec:
            plant["pi_integral0"] = float(env._get(pi_spec["integral"]))
        if cool_pi_spec:
            plant["pi_cool_integral0"] = float(env._get(cool_pi_spec["integral"]))
            plant["cooling_mode0"] = bool(env._get_boolean(cool_pi_spec["switch"]))
        obs_now = env._obs()
        plant = _storage_plant(plant, obs_now, emitter_tau=env.spec.get("emitter_tau"))
        plant = _apply_fan_dynamics(plant, env, obs_now)
        plant = _apply_valve_dynamics(plant, env, obs_now)
        plant = _apply_pump_dynamics(plant, env, obs_now)
        mc._require_fan_filter_compatible(plant)
        k15 = (t - weather_start) / 900.0
        x0 = est.T
        d0 = est.d
        # forecast inputs from the weather scan
        idx = _forecast_indices(k15, n_h, len(weather), "weather")
        inp = {"T_o": np.array([weather[i]["t_out"] for i in idx]),
               "T_att": np.array([weather[i]["t_out"] for i in idx]) + 3.0,
               "S": np.clip([weather[i]["solar"] for i in idx], 0, None),
               "I": np.array([float(np.sum(weather[i]["internal"])) for i in idx]),
               "Qv": np.array([float(weather[i].get("Qv", 120.0)) for i in idx]),
               "T_set_cool": np.array([float(np.mean(weather[i].get("t_set_cool", 24.0))) for i in idx]),
               "T_set_cool_raw": np.array([float(np.mean(weather[i].get("t_set_cool_raw", weather[i].get("t_set_cool", 24.0)))) for i in idx])}
        _add_split_weather_inputs(inp, weather, idx)
        # Weather, price and actuation use interval-start rows.  Comfort is
        # evaluated at each 900 s model endpoint, independently of the longer
        # control-step duration; never shift the actuation schedule by step_s.
        s_idx, comfort_s_idx, comfort_weight = _control_schedule_forecast_indices(
            (t - start) / 900.0, n_h, len(schedule), control_substeps, "schedule")
        sp_base = np.array([sp_model[i] for i in s_idx])        # control at interval start
        sp_comfort = np.array([sp_model[i] for i in comfort_s_idx])  # KPI at interval end
        sup_base = np.full(n_h, float(np.clip(38.0, *supply_limits)))
        price = np.array([env.price_average(t + j * 900.0, 900.0) for j in range(n_h)])
        tail_idx = _forecast_indices(k15 + n_h, tail_n, len(weather), "weather tail")
        tail_s_idx, tail_comfort_s_idx, tail_comfort_weight = _control_schedule_forecast_indices(
            (t - start) / 900.0 + n_h, tail_n, len(schedule), control_substeps, "schedule tail")
        tail_inp = {"T_o": np.array([weather[i]["t_out"] for i in tail_idx]),
                    "T_att": np.array([weather[i]["t_out"] for i in tail_idx]) + 3.0,
                    "S": np.clip([weather[i]["solar"] for i in tail_idx], 0, None),
                    "I": np.array([float(np.sum(weather[i]["internal"])) for i in tail_idx]),
                    "Qv": np.array([float(weather[i].get("Qv", 120.0)) for i in tail_idx]),
                    "T_set_cool": np.array([float(np.mean(weather[i].get("t_set_cool", 24.0))) for i in tail_idx]),
                    "T_set_cool_raw": np.array([float(np.mean(weather[i].get("t_set_cool_raw", weather[i].get("t_set_cool", 24.0)))) for i in tail_idx])}
        _add_split_weather_inputs(tail_inp, weather, tail_idx)
        tail_sp = np.array([sp_model[i] for i in tail_s_idx])
        tail_sp_comfort = np.array([sp_model[i] for i in tail_comfort_s_idx])
        tail_sup = np.full(tail_n, float(np.clip(38.0, *supply_limits)))
        tail_price = np.array([env.price_average(t + (n_h + j) * 900.0, 900.0)
                               for j in range(tail_n)])
        official_h = official_t = None
        if official_comfort:
            origin = _official_year_origin(env, start)
            row_comfort_s_idx = _forecast_indices(
                (t - start) / 900.0 + 1.0, n_h, len(schedule), "schedule row comfort"
            )
            tail_row_comfort_s_idx = _forecast_indices(
                (t - start) / 900.0 + n_h + 1.0, tail_n, len(schedule),
                "schedule tail row comfort"
            )
            official_h = _official_band_fields(
                env, s_idx, comfort_s_idx, start, apply_all=apply_all,
                year_start=origin, score_end_s_idx=row_comfort_s_idx,
            )
            official_h["comfort_guard_all_rows"] = True
            official_t = _official_band_fields(
                env, tail_s_idx, tail_comfort_s_idx, start, apply_all=apply_all,
                year_start=origin, score_end_s_idx=tail_row_comfort_s_idx,
            )
            official_t["tail_comfort_guard_all_rows"] = True
        if plant.get("pump_pi") is not None:
            # Endogenous pump PI: the FMU controller follows the baseline
            # living-room setpoint schedule (exogenous, independent of the MPC
            # setpoint/supply overrides), not a constant.  Provide the
            # trajectory on the same interval-start rows as sp_base/tail_sp;
            # the core consumes inp['pump_setpoint'] for the horizon and the
            # tail_inp entry for the tail.  plant['pump_setpoint0'] stays
            # refreshed from obs_now for the current step.
            pump_zone = int(plant["pump_pi"]["zone"])
            sp_base_arr = np.asarray(sp_base, float)
            tail_sp_arr = np.asarray(tail_sp, float)
            if sp_base_arr.ndim != 2 or sp_base_arr.shape[1] <= pump_zone:
                raise ValueError("pump_pi zone does not match the schedule columns")
            inp["pump_setpoint"] = sp_base_arr[:, pump_zone]
            tail_inp["pump_setpoint"] = tail_sp_arr[:, pump_zone]
        # Legacy fallback: schedule - 1 K / +3 K, matching the old bench KPI.
        # The real bench enables official_comfort below, which adds exact
        # official soft-score bands while retaining these legacy hard commands.
        control_lower, control_upper = _control_band_intersection(sp_base, sp_comfort)
        ctx = {"pref": sp_comfort, "lower": sp_comfort - 1.0,
               "upper": sp_comfort + 3.0, "warm": sp_comfort + 3.0,
               # Official scoring is a separate per-signal soft view; it does
               # not replace the controlled-zone hard command/guard bands.
               "control_lower": control_lower, "control_upper": control_upper,
               "price_eff": price, "tail_n": tail_n, "tail_inp": tail_inp, "tail_sp": tail_sp,
               "tail_sup": tail_sup, "tail_price_eff": tail_price,
               "control_substeps": int(control_substeps),
               "tail_pref": tail_sp_comfort, "tail_lower": tail_sp_comfort - 1.0,
               "tail_upper": tail_sp_comfort + 3.0, "tail_warm": tail_sp_comfort + 3.0,
               "comfort_weight": comfort_weight, "tail_comfort_weight": tail_comfort_weight,
               # The bench scores interval endpoints; never let a relative tail
               # value reward heat depletion from an infeasible reference state.
               "terminal_comfort_guard": True}
        if official_h is not None:
            ctx.update({k: official_h[k] for k in (
                "score_map", "score_lower", "score_upper")})
            ctx.update({
                "official_command": False,
                "official_guard": False,
                "comfort_guard_all_rows": official_h["comfort_guard_all_rows"],
                "tail_score_lower": official_t["score_lower"],
                "tail_score_upper": official_t["score_upper"],
                "tail_comfort_guard_all_rows": official_t["tail_comfort_guard_all_rows"],
            })
        if explicit_actuator:
            initial_actuator = float(obs_now.get("actuator", obs_init.get("actuator", 1.0)))
            if not math.isfinite(initial_actuator):
                raise ValueError("deployable actuator base state is missing/non-finite")
            levels = actuator_spec.get("levels") or (
                [0.0, 1.0] if actuator_spec["kind"] == "binary" else [0.0, 0.25, 0.5, 0.75, 1.0])
            act_base = np.full(n_h, initial_actuator)
            tail_act_base = np.full(tail_n, initial_actuator)
            ctx["actuator"] = {"base": act_base, "levels": levels}
            ctx["tail_actuator"] = tail_act_base
        if off_supply is not None and not env.spec.get("valve_dynamics") \
                and not plant.get("pump_pi"):
            # Also for a non-override pump: optimise() derives the deployable
            # on/off flow from each candidate supply, never from a future
            # baseline measurement.  Twozone valves/pump instead generate
            # their own commands from predicted zone temperatures.  An
            # endogenous pump PI owns the flow itself: a supply-derived binary
            # proxy would override it and disable the endogenous model.
            ctx["actuator_off_supply"] = off_supply
        # thermally priced cases: plan on the price per delivered kWh (the env prices q_energy at
        # price x thermal_factor), not on a heat-pump COP (#27: heat source per end-use). Measured on the
        # CI gate window: multizone_residential_hydronic -22.4 -> -33.0 %, bestest_air -20.0 -> -26.6 %;
        # bestest_hydronic -14.1 -> +3.4 % (see #55: a terminal-value retention by the mass time
        # constant did not fix it and cost multizone its gain), so that case keeps the COP valuation
        if _thermal_plan(env.spec):
            th = (np.full(n_h, env.thermal_price) if env.thermal_price is not None
                  else price * env.thermal_factor)
            th_tail = (np.full(tail_n, env.thermal_price) if env.thermal_price is not None
                       else tail_price * env.thermal_factor)
            # heat_eta is identified from source heat / fuel input for every
            # thermal carrier; it defaults to one only when no such measurement
            # exists.  This keeps the objective on the KPI's fuel-input axis.
            gas_eta = float(plant.get("heat_eta", 1.0))
            # q_loss is the constant pipe/standby loss (W) that plan_terms adds
            # when Qsrc does not already contain circuit losses; with an
            # identified circuit-loss model simulate()'s Qsrc contains them, so
            # it is zeroed to avoid double counting (issue #55 P3).
            q_loss_w = _plant_q_loss_w(plant)
            ctx.update(heat_carrier="gas", price_gas=th, gas_eta=gas_eta, q_loss_w=q_loss_w,
                       tail_price_gas=th_tail)
        # Legacy fan-only mode keeps the baseline setpoint while an
        # independently overridden fan regulates the coil.  Strict validation
        # uses this same helper instead of maintaining a second decision space.
        opt_options = _mpc_optimiser_options(env.spec)
        safe_band_rmse = _apply_measured_safe_band(ctx, squared_errors, control_pref=sp_comfort)
        # The first optimizer block must cover the whole action held by the
        # FMU.  The default 2 h block is too short for 3 h+ control steps.
        block_h = max(2, int(math.ceil(control_substeps / 4.0)))
        opt = mc.optimise(mc.build_system(p), p, plant, x0, d0, inp,
                          sp_base, sup_base, ctx, sup_limits=supply_limits, init=init,
                          block_h=block_h, **opt_options)
        init = opt["decisions"]
        stored_j = horizon_stored_j(p, opt, plant)  # building + water heat left at horizon end
        term_eur = float(opt["terminal"])         # what the plan's terminal value prices it at
        # A receding-horizon plan is newly optimised at every control step:
        # always apply its first block.  Indexing by absolute elapsed time
        # would apply a future block of this new plan and make the measured
        # endpoint disagree with the prediction used for feedback.
        shift = float(opt["shift_blocks"][0])
        zoff = np.asarray(opt["decisions"]["zoff"], float).ravel()
        if zoff.size != mc.NC:
            raise ValueError("optimizer zone-offset dimension does not match the bench model")
        planned_sp = opt.get("sp")
        if apply_all:
            sp_full = np.array([schedule[i] for i in s_idx])
            sp_comfort_full = np.array([schedule[i] for i in comfort_s_idx])
            if ctx.get("official_command", ctx.get("score_map") is not None):
                full_lower = np.asarray(ctx["control_lower"], float)[0]
                full_upper = np.asarray(ctx["control_upper"], float)[0]
                if full_lower.shape != sp_full[0].shape \
                        or full_upper.shape != sp_full[0].shape:
                    raise ValueError("lumped official control band does not match the action zones")
            else:
                full_lower, full_upper = _control_band_intersection(
                    sp_full[0], sp_comfort_full[0])
            full_lower = full_lower + mc.THERMOSTAT_OFFSET
            full_upper = full_upper + mc.THERMOSTAT_OFFSET
            if planned_sp is None:
                # Compatibility for small test doubles; production optimise()
                # always returns its already-clipped sp trajectory.
                planned_mean = float(np.clip(
                    sp_base[0, 0] + shift + float(zoff[0]),
                    ctx["control_lower"][0, 0] + mc.THERMOSTAT_OFFSET,
                    ctx["control_upper"][0, 0] + mc.THERMOSTAT_OFFSET))
            else:
                planned_sp = np.asarray(planned_sp, float)
                if planned_sp.ndim != 2 or planned_sp.shape[1] != 1 or not len(planned_sp):
                    raise ValueError("lumped optimizer must return an (time, 1) setpoint trajectory")
                planned_mean = float(planned_sp[0, 0])
            sp_now = _common_setpoint_command(sp_full[0], planned_mean, full_lower, full_upper)
        else:
            if planned_sp is None:
                planned_sp = np.clip(sp_base[0] + shift + zoff,
                                     ctx["control_lower"][0] + mc.THERMOSTAT_OFFSET,
                                     ctx["control_upper"][0] + mc.THERMOSTAT_OFFSET)
            else:
                planned_sp = np.asarray(planned_sp, float)
                if planned_sp.ndim != 2 or planned_sp.shape[1] != mc.NC or not len(planned_sp):
                    raise ValueError("optimizer setpoint trajectory has the wrong zone dimension")
                planned_sp = planned_sp[0]
            # This is normally a no-op: optimise() already clipped to these
            # bounds.  Keep a final hard guard for custom optimizers/test doubles.
            sp_now = np.clip(planned_sp,
                             ctx["control_lower"][0] + mc.THERMOSTAT_OFFSET,
                             ctx["control_upper"][0] + mc.THERMOSTAT_OFFSET)
        # 20 C is the FMU baseline's off/low supply state; clipping it away
        # would make a night setback impossible to realize in the plant.
        sup_now = float(np.clip(opt["sup"][0], *supply_limits))
        action = {"setpoints": list(sp_now), "supply": sup_now}
        if explicit_actuator:
            action[actuator_spec["key"]] = float(opt["actuator"][0])
        obs, _, terminated, truncated, _ = env.step(action)
        interval = obs.get("interval", obs)
        # The last evaluation interval can be shorter than step_s.  Use the
        # actual FMU interval everywhere: endpoint error, prediction slices,
        # estimator advance and the next forecast origin.
        if "dt_s" in interval:
            actual_dt = float(interval["dt_s"])
        elif truncated:
            raise ValueError("a truncated FMU interval must report its actual dt_s")
        elif "time" in obs:
            actual_dt = float(obs["time"]) - t
        else:
            actual_dt = float(step_s)
        remaining = evaluation_end - t
        if actual_dt <= 0 or actual_dt > step_s + 1e-6 or actual_dt > remaining + 1e-6:
            raise ValueError(f"invalid FMU control interval dt_s={actual_dt:g} "
                             f"for step={step_s:g} and remaining={remaining:g}")
        actual_rows_float = actual_dt / mc.DT
        actual_substeps = int(round(actual_rows_float))
        if actual_substeps < 1 or abs(actual_rows_float - actual_substeps) > 1e-6:
            raise ValueError(f"partial FMU interval dt_s={actual_dt:g} is not on the 900 s model grid")
        obs_time = float(obs.get("time", t + actual_dt))
        if abs(obs_time - (t + actual_dt)) > 1e-6:
            raise ValueError("FMU observation time and interval dt_s disagree")

        # Store the just-applied plan before looking up the 1 h-lead pair.  Its
        # forecast was already computed without this measurement; the new
        # measurement is available only afterwards for subsequent plans.  For
        # a 3600 s control step this is exactly the desired one-hour pair.
        prediction_history.append({"origin": float(t),
                                   "T": np.array(opt["res"]["T"], copy=True),
                                   "apply_all": bool(apply_all),
                                   "zone_indices": (ctx.get("score_map") or {}).get(
                                       "error_zone_indices")})
        band_error = _safe_band_prediction_error(prediction_history, obs, obs_time)
        if band_error is not None:
            squared_errors = _update_safe_band_history(safe_band_history, band_error, obs_time)
        prediction_history = [r for r in prediction_history
                              if float(r["origin"]) >= obs_time - 49 * 3600.0]
        advance_bench_estimator(est, env.last_samples, p, apply_all)
        pred_q = np.mean(np.asarray(opt["res"]["Q"][:actual_substeps], float), axis=0)
        pred_qheat = np.mean(np.asarray(opt["res"].get("Qheat", opt["res"]["Q"])[:actual_substeps], float), axis=0)
        pred_qcool = np.mean(np.asarray(opt["res"].get("Qcool", np.zeros_like(opt["res"]["Q"]))[:actual_substeps], float), axis=0)
        p_all = np.asarray(opt["res"]["P"], float)
        pfan_all = np.asarray(opt["res"].get("Pfan", np.zeros(len(p_all))), float)
        if pfan_all.ndim == 0:
            pfan_all = np.full(len(p_all), float(pfan_all))
        pred_p = float(np.mean((p_all + pfan_all)[:actual_substeps]))

        def log_channel(mapping, key, default=np.nan):
            value = mapping.get(key, obs.get(key, default))
            array = np.asarray(value)
            return array.tolist() if array.ndim else float(array)

        log.append({"t": obs["time"], "T": list(obs["temp"]),
                    "T_pred": list(np.asarray(opt["res"]["T"][actual_substeps, :mc.NC], float)),
                    "q_pred": list(pred_q), "qheat_pred": list(pred_qheat), "qcool_pred": list(pred_qcool),
                    "Tw_pred": (float(opt["res"]["Tw"][actual_substeps - 1])
                                if len(opt["res"].get("Tw", [])) >= actual_substeps else None),
                    "P": interval["p_hp"] + interval["p_pump"] + interval.get("p_ele", 0.0),
                    "P_pred": pred_p,
                    "sp": list(sp_now), "sup": sup_now, "actuator": action.get(actuator_spec["key"]) if actuator_spec else None,
                    "q": interval["q_energy"], "q_end": obs["q_energy"],
                    "q_heat": list(np.asarray(interval.get("q_heat", []), float).ravel()),
                    "q_cool": list(np.asarray(interval.get("q_cool", []), float).ravel()),
                    "p_heat": float(interval.get("p_heat", 0.0)),
                    "p_cool": float(interval.get("p_cool", 0.0)),
                    "p_fan": float(interval.get("p_pump", 0.0)),
                    "t_set": list(obs["t_set"]), "price": interval.get("price", env.price_at(obs["time"])),
                    "stored_j": round(stored_j, 0), "term_eur": round(term_eur, 4),
                    "valve_command": log_channel(interval, "valve_command"),
                    "valve_filter_state": log_channel(interval, "valve_filter_state"),
                    "valve_filter_state_end": log_channel(obs, "valve_filter_state"),
                    "valve_actual": log_channel(interval, "valve_actual"),
                    "valve_phi": log_channel(interval, "valve_phi"),
                    "valve_flow": log_channel(interval, "valve_flow"),
                    "valve_latch": log_channel(obs, "valve_latch"),
                    "pump_request": log_channel(interval, "pump_request"),
                    "pump_filter_state": log_channel(interval, "pump_filter_state"),
                    "pump_filter_state_end": log_channel(obs, "pump_filter_state"),
                    "pump_flow": log_channel(interval, "pump_flow"),
                    # Endogenous pump-PI audit channels (NaN for cases without
                    # a pump_pi spec); diagnostics only, KPI computation is
                    # unchanged.
                    "pump_flow_actual": log_channel(interval, "pump_flow_actual"),
                    "pump_pi_integral": log_channel(obs, "pump_pi_integral"),
                    "pump_pi_output": log_channel(interval, "pump_pi_output")})
        t += actual_dt
        if terminated:
            break
    kpi = env.kpis()
    env.close()
    return kpi, log, opt


def _on_grid(value, quantum=900.0, tol=1e-6):
    """True when ``value`` is a whole number of ``quantum`` steps (relative tolerance).

    Shared convention for the CLI grid checks (--step, --integration-step,
    --ident-days/--eval-days) and the evaluation-window validation.
    """
    return abs(float(value) / quantum - round(float(value) / quantum)) < tol


def _resolve_eval_start(start_day, ident_days, eval_start_day=None):
    """Resolve identification/evaluation start times (seconds) from day values.

    Returns ``(start_ident, start_eval)``.  With ``eval_start_day=None`` the
    evaluation starts exactly at identification end (the original behaviour);
    a custom ``eval_start_day`` decouples the evaluation window from
    identification, so a short representative window can share one fitted
    model without re-identifying.
    """
    start_ident = float(start_day) * DAY
    ident_end = start_ident + float(ident_days) * DAY
    start_eval = ident_end if eval_start_day is None else float(eval_start_day) * DAY
    return start_ident, start_eval


def _validate_eval_window(start_ident, start_eval, ident_days, eval_days, grid=900.0):
    """Validate a (possibly decoupled) evaluation window.

    Raises ``ValueError`` when the evaluation overlaps the identification
    period, when the evaluation-start offset from the identification start is
    not on the 900 s grid (same convention as the weather/schedule rows), or
    when ``eval_days`` is not a whole number of grid steps.
    """
    ident_end = start_ident + float(ident_days) * DAY
    if start_eval < ident_end - 1e-9:
        raise ValueError(
            f"evaluation starts at day {start_eval / DAY:g}, before identification ends at "
            f"day {ident_end / DAY:g}; evaluation may not overlap identification "
            f"(use --eval-start-day >= {ident_end / DAY:g})")
    offset = start_eval - start_ident
    if not _on_grid(offset, grid):
        raise ValueError(
            f"evaluation start offset {offset:g} s from the identification start is not on "
            f"the {grid:g} s grid")
    span = float(eval_days) * DAY
    if not _on_grid(span, grid):
        raise ValueError(
            f"eval_days={float(eval_days):g} d is not a whole number of {grid:g} s steps")


def _weather_span(start_ident, start_eval, ident_days, eval_days, forecast_tail):
    """Weather scan span (seconds) from ``start_ident`` covering both phases.

    The scan must reach ``max(identification end, evaluation end)`` plus the
    forecast tail, so that run_identification's rows and run_mpc's forecast
    indices (relative to ``weather_start=start_ident``) stay within the
    recorded rows even when the evaluation starts after identification end.
    """
    ident_end = start_ident + float(ident_days) * DAY
    eval_end = start_eval + float(eval_days) * DAY
    return max(ident_end, eval_end) + float(forecast_tail) - start_ident


def _window_metadata(start_day, start_eval):
    """Reproducibility metadata for the identification/evaluation window (in days).

    ``start_day`` stays the identification start; ``eval_start_day`` records
    the actual evaluation start so decoupled (--eval-start-day) runs can be
    reproduced exactly.
    """
    return {"start_day": float(start_day), "eval_start_day": float(start_eval) / DAY}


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
    ap.add_argument("--eval-start-day", type=float, default=None,
                    help="absolute evaluation start day (like --start-day); may be later than "
                         "identification end but must not overlap identification. Default: "
                         "start-day + ident-days, i.e. evaluation immediately follows "
                         "identification on the same fitted model")
    ap.add_argument("--step", type=float, default=3600.0)
    ap.add_argument("--horizon-h", type=float, default=36.0,
                    help="MPC forecast horizon; weather and schedule scans include this extra tail")
    ap.add_argument("--tail-h", type=float, default=24.0,
                    help="reference tail for terminal cost-to-go (default: 24 h, capped at horizon)")
    ap.add_argument("--integration-step", type=float, default=60.0,
                    help="FMU measurement/integration substep in seconds (default: 60; estimator stays on 900 s)")
    ap.add_argument("--no-fit", action="store_true",
                    help="skip identification, run MPC with the prior model (test cases without per-zone heat output)")
    ap.add_argument("--lumped-fit", action="store_true",
                    help="fit a single lumped zone on mean temperature + total thermal power, and apply "
                         "one shift to all zones (for test cases without per-zone heat output)")
    ap.add_argument("--cooling-probe", action="store_true",
                    help="record separate PI and COP-only identification probes for bestest_air")
    ap.add_argument("--fit-candidate", default="auto",
                    choices=["auto", "no_anchor", "cm_target", "prior"],
                    help="auto = deployment-valid gate selection; any other value is an explicitly "
                         "diagnostic run (ok=false), never a deployment-valid model")
    ap.add_argument("--out", default="/tmp/boptest_results.json")
    ap.add_argument("--gate", action="store_true",
                    help="fast CI gate: short identification/eval and a pass/fail check of delta_cost "
                         "against GATE_MAX_DELTA_COST_PCT (exit 1 on failure)")
    args = ap.parse_args()
    diagnostic_fit = args.fit_candidate not in (None, "auto")
    if args.step <= 0 or args.horizon_h <= 0 or args.tail_h <= 0 or args.integration_step <= 0:
        ap.error("--step, --horizon-h, --tail-h and --integration-step must be positive")

    on_grid = _on_grid  # shared 900 s grid convention (see module-level helper)

    if not on_grid(args.step):
        ap.error("--step must be a positive multiple of 900 seconds for the forecast grid")
    if args.integration_step > 900.0 or not on_grid(900.0, args.integration_step):
        ap.error("--integration-step must be at most 900 s and divide the 900 s estimator grid")
    if args.list_scenarios:
        for n in list_scenarios(tag=args.tag):
            sc = get_scenario(n)
            print(f"{n:28s} tags={','.join(sc.get('tags', [])):30s} start_day={sc.get('start_day')} "
                  f"ident={sc.get('ident_days')} eval={sc.get('eval_days')} price={sc.get('price')}")
        return
    try:
        _mpc_grid_sizes(args.step, args.horizon_h, args.tail_h)
    except ValueError as err:
        ap.error(str(err))
    sc = get_scenario(args.scenario)
    # scenario provides defaults; explicit CLI flags still win
    if args.start_day is None:
        args.start_day = float(sc.get("start_day", 350.0))
    if args.ident_days is None:
        args.ident_days = float(sc.get("ident_days", 3.0))
    if args.eval_days is None:
        args.eval_days = float(sc.get("eval_days", 7.0))
    for label, days in (("ident-days", args.ident_days), ("eval-days", args.eval_days)):
        if not on_grid(days * DAY):
            ap.error(f"--{label} must span a whole number of 900 s steps")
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
    n_controlled = len(spec["inputs"]["setpoints"])
    lumped = args.lumped_fit and not spec["qrad"]
    if lumped:
        # The main bench always enables official per-signal comfort scoring.
        # Reject an unsupported mean-temperature/multi-zone combination before
        # scanning weather or instantiating an FMU.
        _validate_official_lumped_spec(spec)

    start_ident, start_eval = _resolve_eval_start(args.start_day, args.ident_days,
                                                  args.eval_start_day)
    try:
        _validate_eval_window(start_ident, start_eval, args.ident_days, args.eval_days)
    except ValueError as err:
        ap.error(str(err))
    forecast_tail = (args.horizon_h + min(args.tail_h, args.horizon_h)) * 3600.0
    # The weather scan must cover BOTH the identification and the evaluation
    # periods: run_identification reads rows from start_ident, and run_mpc
    # indexes the same scan with weather_start=start_ident while evaluating
    # from start_eval.
    weather_span = _weather_span(start_ident, start_eval, args.ident_days, args.eval_days,
                                 forecast_tail)
    print(f"scanning weather {args.testcase} for {weather_span / DAY:.0f} days "
          f"(including {args.horizon_h:g} h MPC horizon and {min(args.tail_h, args.horizon_h):g} h tail) ...")
    # Weather rows are boundary samples, not energy measurements; keep this scan on the
    # cheaper 900 s grid.  Identification/KPI runs use the finer integration step below.
    weather = record_weather(args.testcase, start_ident, weather_span, step_s=900,
                             integration_step_s=900.0)
    print(f"  {len(weather)} steps, outdoor {min(w['t_out'] for w in weather):.1f}.."
          f"{max(w['t_out'] for w in weather):.1f} C")

    n_model = 1 if lumped else n_controlled
    configured_areas = spec.get("zone_areas", spec.get("area", 25.0))
    if isinstance(configured_areas, (list, tuple, np.ndarray)):
        if len(configured_areas) < n_controlled:
            raise ValueError("zone_areas does not cover every controlled zone")
        controlled_areas = [float(v) for v in configured_areas[:n_controlled]]
    else:
        controlled_areas = [float(configured_areas)] * n_controlled
    area_arg = sum(controlled_areas) if lumped else controlled_areas
    p0, plant = build_house(n_model, spec.get("floor", False), spec.get("emitter"),
                            area_arg, spec.get("year", 1995),
                            extra_zones=(spec.get("uncontrolled_zones") if not lumped else None),
                            # A genuine one-zone lumped model must retain the
                            # actual FMU zone ID, not the default synthetic z0.
                            zone_ids=controlled_zone_ids(spec))
    if spec.get("constant_flow"):
        plant["constant_flow"] = True
    if spec.get("fan_only"):
        # BOPTEST classifies FCU heating as GasPower and cooling as ElectricPower.
        plant["heat_fuel"] = "gas"
    actuator_spec = spec["inputs"].get("actuator", {})
    if actuator_spec.get("heat_binary"):
        plant["actuator_heat_binary"] = True
    if actuator_spec.get("power_w") is not None:
        plant["actuator_power_w"] = float(actuator_spec["power_w"])
    if args.cooling_probe and (args.no_fit or args.testcase != "bestest_air"):
        ap.error("--cooling-probe requires bestest_air and identification (not --no-fit)")
    cooling_data = None
    cooling_cop_data = None
    tau_est, gate_info = None, None
    if args.no_fit:
        p_fit, sc = p0, {"rmse_all": None, "unc": {}, "note": "prior model (no fit)"}
        print("no-fit mode: MPC runs on the prior model")
    else:
        print("identification (excitation + fit_building) ...")
        env = BoptestEnv(args.testcase, step_s=900, price_profile=prof, integration_step_s=args.integration_step)
        plant = _apply_fan_dynamics(plant, env)
        plant = _apply_valve_dynamics(plant, env)
        d = run_identification(env, weather, start_ident, args.ident_days, 900.0, n_zones, (20.0, 18.0),
                               lumped=lumped, n_controlled=n_controlled)
        if spec.get("pump_pi"):
            # The pump zone is inferred from the whole identification dataset,
            # not from a single (possibly degenerate) pre-reset observation.
            plant = _pump_plant_from_data(plant, d, n_controlled)
        causal_validation_data = None
        if not diagnostic_fit:
            _causal_train, _ident_val = _identification_split(d, 0.75)
            if not len(_closed_loop_segments(_ident_val, 48, 6)):
                # Identification excitation can leave every held-out transition
                # marked as oracle data.  Record a separate FMU-baseline
                # trajectory on the identical weather grid; never relabel the
                # excited rows as deployable validation data.
                print("no clean held-out transitions; recording causal FMU baseline reference ...")
                causal_env = BoptestEnv(
                    args.testcase, step_s=900, price_profile=prof,
                    integration_step_s=args.integration_step)
                causal_validation_data = run_identification(
                    causal_env, weather, start_ident, args.ident_days, 900.0,
                    n_zones, (20.0, 18.0), lumped=lumped,
                    n_controlled=n_controlled, causal=True)
        # Keep the excited identification trajectory for training.  When the
        # excited validation tail contains only oracle transitions, fit_with_gate
        # receives the separate causal trajectory solely as held-out validation
        # data.  The two datasets remain disjoint within each train/validation
        # split; replacing the training data would discard useful excitation.
        fit_data = d
        if args.cooling_probe:
            print("active-cooling PI identification probe (separate from building fit) ...")
            cooling_data = run_cooling_identification(
                args.testcase, start_ident, integration_step_s=args.integration_step)
            _cop_main_train, _cop_main_val = _identification_split(d, 0.75)
            _main_cop, _main_cop_n = _cooling_cop_estimate(_cop_main_train)
            if _main_cop_n >= 5:
                print(f"main training already has {_main_cop_n} eligible COP rows; "
                      "skipping separate COP probe")
            else:
                print("active-cooling COP-only identification probe ...")
                cooling_cop_data = run_cooling_cop_identification(
                    args.testcase, start_ident, integration_step_s=args.integration_step)
        # The mass anchor is a fitted parameter, so estimate it on the same
        # training prefix as fit_with_gate—not on the held-out validation tail.
        tau_est = _estimate_identification_tau(fit_data)
        try:
            # Strict policy validation: when require_deployment=True, both the
            # compatible reference pair and the selected candidate must pass a
            # free-run candidate_policy_rollout on identical starts/forecasts/
            # targets.  Replay scores are diagnostics only; there is no replay
            # fallback.  The forecast bundle uses the full weather scan, the
            # baseline schedule for the identification period, and the real
            # price profile — never constant dummy schedules or zero prices.
            policy_validation = None
            forecast_context = None
            if not diagnostic_fit:
                n_h_pv, tail_n_pv, control_sub_pv = _mpc_grid_sizes(
                    args.step, args.horizon_h, args.tail_h)
                # Scan the baseline schedule for the identification period plus
                # the forecast tail, so the validation slice is fully covered.
                # This is an FMU operation required for a real forecast bundle.
                pv_tail_s = (args.horizon_h + min(args.tail_h, args.horizon_h)) * 3600.0
                env_pv = BoptestEnv(args.testcase, step_s=900, price_profile=prof,
                                    integration_step_s=900.0)
                env_pv.reset(start_time=start_ident,
                             period_s=args.ident_days * DAY + pv_tail_s)
                obs0 = env_pv._obs()
                schedule_pv = [list(obs0["t_set"])]
                while True:
                    obs, _, terminated, _, _ = env_pv.step(None)
                    schedule_pv.append(list(obs["t_set"]))
                    if terminated:
                        break
                env_pv.close()
                schedule_pv = np.array(schedule_pv)
                sp_model_pv = (schedule_pv.mean(axis=1, keepdims=True)
                               if lumped else schedule_pv)
                # Mirror run_mpc's actuator/supply deployment rules in the
                # validation forecast context.  These are local to main(); do
                # not reference run_mpc's local variables here.
                pv_actuator_spec = spec["inputs"].get("actuator")
                if spec.get("valve_dynamics") or spec.get("internal_fcu_control"):
                    pv_actuator_spec = None
                elif pv_actuator_spec and not pv_actuator_spec.get("override", True):
                    pv_actuator_spec = None
                pv_explicit_actuator = bool(pv_actuator_spec)
                pv_supply_limits = (env_pv.supply_limits()
                                    if hasattr(env_pv, "supply_limits") else None) or (20.0, 50.0)
                if not spec["inputs"].get("supply"):
                    source_sup = float(np.mean(obs0.get("t_sup", 38.0)))
                    pv_supply_limits = (source_sup, source_sup)
                pv_off_supply = (20.0 if spec["inputs"].get("supply")
                                 and not spec.get("valve_dynamics")
                                 and not plant.get("pump_pi") else None)
                pv_optimise_options = _mpc_optimiser_options(spec)
                # Use a fresh env for price_average (the identification env may
                # have been closed).
                env_price = BoptestEnv(args.testcase, step_s=900,
                                       price_profile=prof, integration_step_s=900.0)
                forecast_context = {
                    "weather": weather,
                    "schedule": schedule_pv,
                    "env": env_price,
                    "start_ident": start_ident,
                    "official_comfort": True,
                    "official_year_start": math.floor(start_ident / DEFAULT_YEAR_S) * DEFAULT_YEAR_S,
                    "n_h": n_h_pv,
                    "tail_n": tail_n_pv,
                    "control_substeps": control_sub_pv,
                    "supply_limits": pv_supply_limits,
                    "sp_model": sp_model_pv,
                    "apply_all": lumped,
                    "actuator_spec": pv_actuator_spec,
                    "off_supply": pv_off_supply,
                    "explicit_actuator": pv_explicit_actuator,
                    "thermal_plan": _thermal_plan(spec),
                    "fan_only": bool(spec.get("fan_only")),
                    "valve_mode": bool(spec.get("valve_dynamics")),
                    "no_supply": not bool(spec["inputs"].get("supply")),
                    "thermal_price": getattr(env_price, "thermal_price", None),
                    "thermal_factor": getattr(env_price, "thermal_factor", 1.0),
                    "optimise_options": pv_optimise_options,
                    "plant": plant,
                    # Bound optimizer cost without using validation scores to
                    # choose segments; first/last (and middle for three) are
                    # retained deterministically.
                    "max_policy_segments": 2,
                    # Two complete control intervals per scoring segment;
                    # the optimizer horizon remains the full horizon+tail.
                    "policy_segment_len": 2 * control_sub_pv,
                }
                policy_validation = make_policy_validation_callback(
                    forecast_context,
                    block_h=max(2, int(math.ceil(control_sub_pv / 4.0))))
            p_fit, plant, gate_info = fit_with_gate(
                fit_data, p0, plant, tau_s=(tau_est or {}).get("tau_s"),
                iters=20, force=args.fit_candidate,
                cooling_data=cooling_data, cooling_cop_data=cooling_cop_data,
                allow_source=bool(actuator_spec and actuator_spec.get("direct_source")),
                allow_coil=bool(spec.get("fan_only")),
                require_source=bool(actuator_spec and actuator_spec.get("direct_source")),
                require_deployment=not diagnostic_fit,
                require_actuator_provenance=True,
                causal_validation_data=causal_validation_data,
                identify_heat_carrier=_thermal_plan(spec),
                policy_validation=policy_validation,
                forecast_context=forecast_context)
        except RefitRequired as err:
            error_out = {"testcase": args.testcase, "ok": False, "error": str(err),
                         "fit": {"gate": _json_safe(err.info)}}
            with open(args.out, "w") as f:
                json.dump(_json_safe(error_out), f, allow_nan=False)
            print(f"REFIT REQUIRED: {err}; diagnostic gate written to {args.out}", file=sys.stderr)
            sys.exit(1)
        if diagnostic_fit:
            print(f"  fit-candidate forced: {args.fit_candidate} (diagnostic only; not deployment-valid)")
        if tau_est:
            # report the anchor target the fit actually used (tau * H of the fitted stage-1 model,
            # the two-stage anchor in fit_with_gate); the prior-H variant is only a reference
            cm_used = (gate_info or {}).get("cm_target_used")
            cm_ref = tau_est["tau_s"] * mc.model_h(p0)
            used = (f"cm_target used {cm_used / 1e6:.1f}e6 J/K" if cm_used
                    else "cm_target n/a (anchor candidate did not run)")
            print(f"  cooldown tau: {tau_est['tau_h']:.1f} h over {tau_est['n']} steps "
                  f"-> {used} (prior-H reference {cm_ref / 1e6:.1f}e6)")
        accepted = gate_info["accepted"]
        if accepted == "prior":
            acc = dict(gate_info.get("prior", {}))
            acc["rmse_val"] = acc.get("rmse_all")
            acc["cl_val"] = acc.get("cl")
        else:
            acc = gate_info.get(accepted, {})
        sc = {"rmse_all": acc.get("rmse_val", acc.get("rmse_train", acc.get("rmse_all"))),
              "unc": acc.get("unc") or {}, "gate": gate_info}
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
    # Only t_set is needed here; a 900 s scan avoids repeating the fine KPI integration.
    env = BoptestEnv(args.testcase, step_s=900, price_profile=prof, integration_step_s=900.0)
    env.reset(start_time=start_eval, period_s=args.eval_days * DAY + forecast_tail)
    obs0 = env._obs()
    schedule = [list(obs0["t_set"])]  # interval-start row, including the forecast tail
    while True:
        obs, _, terminated, _, _ = env.step(None)
        schedule.append(list(obs["t_set"]))
        if terminated:
            break
    env.close()
    schedule = np.array(schedule)

    print(f"baseline controller, {args.eval_days:.0f} days ...")
    env = BoptestEnv(args.testcase, step_s=args.step, price_profile=prof, integration_step_s=args.integration_step)
    kpi_base, log_base = run_baseline(env, start_eval, args.eval_days, args.step, schedule)
    print(f"  energy={kpi_base['energy_kwh']:.1f} kWh cost={kpi_base['cost_eur']:.2f} EUR "
          f"kh_under={kpi_base['kh_under']:.2f} kh_over={kpi_base['kh_over']:.2f}")
    print(f"  official BOPTEST Kh under={kpi_base['kh_under_boptest']:.2f} "
          f"over={kpi_base['kh_over_boptest']:.2f}; tdis_tot={kpi_base['tdis_tot']:.2f}")

    print(f"moprecont MPC (receding horizon, step {args.step:.0f}s) ...")
    env = BoptestEnv(args.testcase, step_s=args.step, price_profile=prof, integration_step_s=args.integration_step)
    kpi_mpc, log_mpc, _ = run_mpc(env, weather, schedule, p_fit, plant,
                                  start_eval, args.eval_days, args.step, weather_start=start_ident,
                                  horizon_h=args.horizon_h, tail_h=args.tail_h, apply_all=lumped,
                                  official_comfort=True)
    print(f"  energy={kpi_mpc['energy_kwh']:.1f} kWh cost={kpi_mpc['cost_eur']:.2f} EUR "
          f"kh_under={kpi_mpc['kh_under']:.2f} kh_over={kpi_mpc['kh_over']:.2f}")
    print(f"  official BOPTEST Kh under={kpi_mpc['kh_under_boptest']:.2f} "
          f"over={kpi_mpc['kh_over_boptest']:.2f}; tdis_tot={kpi_mpc['tdis_tot']:.2f}")

    runtime = runtime_manifest(args.testcase)
    runtime["interval_convention"] = {
        "price": "exact hourly-grid average over each interval",
        "continuous_power": "trapezoidal integration on FMU substeps; fine samples aggregated to the estimator grid",
        "integration_step_s": args.integration_step,
        "estimator_step_s": 900.0,
        "weather_scan_step_s": 900.0,
        "comfort_schedule": "legacy reward/schedule diagnostic: interval endpoint",
        "comfort_official_gate": "kpis.json signals + LowerSetp/UpperSetp; right endpoints; unnormalised Kh",
        "comfort_official_diagnostic": "fine FMU grid trapezoid; normalized by official source count",
    }
    out = {"testcase": args.testcase, "scenario": {"name": args.scenario, "tags": sc.get("tags", [])},
           # start_day = identification start; eval_start_day = actual evaluation
           # start (equals start_day + ident_days unless --eval-start-day decoupled it).
           **_window_metadata(args.start_day, start_eval),
           "runtime": runtime,
           "ident_days": args.ident_days, "eval_days": args.eval_days, "step_s": args.step,
           "fit": fit_block(sc, p_fit, gate_info, tau_est, tau_mass_h_fit, args.fit_candidate),
           "baseline": kpi_base, "mpc": kpi_mpc, "ok": not diagnostic_fit,
           "diagnostic_only": diagnostic_fit,
           "deployment_valid": bool(gate_info and gate_info.get("deployment_valid", False)),
           "policy_validated": bool(gate_info and gate_info.get("policy_validated", False)),
           "validation_mode": ("strict_policy_rollout" if (gate_info and gate_info.get("policy_validated"))
                                else "replay_diagnostic_only"),
           "delta_energy_pct": 100 * (kpi_mpc["energy_kwh"] - kpi_base["energy_kwh"]) / kpi_base["energy_kwh"],
           "delta_cost_pct": 100 * (kpi_mpc["cost_eur"] - kpi_base["cost_eur"]) / kpi_base["cost_eur"],
           "comfort_metric_version": kpi_base.get("comfort_metric_version"),
           "logs": {"baseline": log_base, "mpc": log_mpc}}
    gate_result = None
    if args.gate:
        gate_base = _gate_kpi_view(kpi_base)
        gate_mpc = _gate_kpi_view(kpi_mpc)
        if gate_base["comfort_metric_version"] != gate_mpc["comfort_metric_version"]:
            raise ValueError("baseline and MPC use different comfort metric versions")
        gate_result = benchmark_gate(args.testcase, out["delta_cost_pct"], out["delta_energy_pct"],
                                     gate_base, gate_mpc)
        gate_result["comfort_metric_version"] = gate_base["comfort_metric_version"]
        out["gate"] = gate_result
        out["ok"] = not diagnostic_fit and gate_result["passed"] is not False
    with open(args.out, "w") as f:
        json.dump(_json_safe(out), f, allow_nan=False)
    print(f"\nenergy {kpi_base['energy_kwh']:.1f} -> {kpi_mpc['energy_kwh']:.1f} kWh "
          f"({out['delta_energy_pct']:+.1f} %), cost {kpi_base['cost_eur']:.2f} -> "
          f"{kpi_mpc['cost_eur']:.2f} EUR ({out['delta_cost_pct']:+.1f} %)")
    print(f"comfort Kh under: {kpi_base['kh_under']:.2f} -> {kpi_mpc['kh_under']:.2f}, "
          f"over: {kpi_base['kh_over']:.2f} -> {kpi_mpc['kh_over']:.2f}")
    print(f"official BOPTEST Kh under: {kpi_base['kh_under_boptest']:.2f} -> "
          f"{kpi_mpc['kh_under_boptest']:.2f}, over: {kpi_base['kh_over_boptest']:.2f} -> "
          f"{kpi_mpc['kh_over_boptest']:.2f}")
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
            if diagnostic_fit or not gate_result["passed"]:
                sys.exit(1)


if __name__ == "__main__":
    main()
