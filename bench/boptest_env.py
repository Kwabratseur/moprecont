"""Gymnasium-style environment around a BOPTEST test-case FMU (no Docker needed).

The BOPTEST test cases (ibpsa/project1-boptest) ship as FMI 2.0 co-simulation FMUs that are
committed in the git tags up to v0.6.0. This module downloads the FMU from the tag, extracts
it and drives it with fmpy's co-simulation API, exposing the standard gym interface:

    obs, info = env.reset(start_time=..., period_s=...)
    obs, reward, terminated, truncated, info = env.step(action)

action = {"setpoints": [day_C, night_C], "supply": supply_C} overrides the test case's own
baseline controller (BOPTEST "ove" inputs, temperatures in degC, converted to K for the FMU).
action=None keeps the baseline controller. observations carry the BOPTEST measurements
(room temperatures, floor-heating power, heat-pump electric power, weather) plus env KPIs.

Requires the optional extra: pip install "moprecont[bench]" (fmpy). The JModelica-built FMUs
link against libgfortran.so.4: point MOPRECONT_BOPTEST_LIBDIR (or lib_dir=) at a directory
containing it; it is preloaded with RTLD_GLOBAL before the FMU library is loaded.

Known exclusions: singlezone_commercial_hydronic and multizone_office_simple_air are NOT in
TESTCASES — their JModelica FMUs fail fmi2DoStep with status 3 in plain passive scans (any tag
v0.6.0–v0.9.0, any step size, any start day). The v0.9.0 office cases multizone_office_simple_
hydronic / multizone_office_complex_air are EnergyPlus-spawn hybrids: they need the `spawn`
executable on PATH, which is not available here. The classic testcase1/2/3 BESTEST FMUs expose
neither weather outputs nor setpoint overrides (actuator-only control), so the identification
harness (weather scan + setpoint excitation) cannot drive them.
"""
import ctypes
import hashlib
import math
import os
import platform
import shutil
import sys
import urllib.request
import zipfile

import numpy as np

from .boptest_kpi import load_official_case
from .boptest_kpi_accumulator import OfficialComfortAccumulator

BOPTEST_TAG = "v0.6.0"
FMU_URL = ("https://raw.githubusercontent.com/ibpsa/project1-boptest/"
           + BOPTEST_TAG + "/testcases/{testcase}/models/wrapped.fmu")


def _radiator_water_group(prefix, zone=True):
    """Five physical water volumes belonging to one radiator/room."""
    return {
        "temp": [f"{prefix}.vol[{i}].T" for i in range(1, 6)],
        "mass": [f"{prefix}.vol[{i}].dynBal.m" for i in range(1, 6)],
        "zone": zone,
    }


def _twozone_valve_dynamics():
    """FMI variable map for the twozone equal-percentage valve/pump model.

    The values are read from the FMU by :class:`BoptestEnv`; this map only
    names the physical signals.  In particular, the latch and filter states
    are measured states, not parameters tuned for an evaluation case.
    """
    zones = []
    for zone, valve, thermostat, overwrite in (
            ("dayZon", "Day", "DayZon", "MDayZ"),
            ("nigZon", "Nig", "NigZon", "MNigZ")):
        valve_base = f"mod.hydronicSystem.val{valve}Zon"
        thermostat_base = f"mod.thermostat{thermostat}"
        zones.append({
            "id": zone,
            "command": valve_base + ".y",
            "overwrite_command": f"hydronicSystem_ove{overwrite}_y",
            "state": [valve_base + ".filter.x[1]", valve_base + ".filter.x[2]"],
            "actual": valve_base + ".y_actual",
            "phi": valve_base + ".phi",
            "flow": f"{zone}_reaMFloHea_y",
            "nominal_flow": valve_base + ".m_flow_nominal",
            # gainVal* is mflow_n/2 in the Modelica source and is the
            # design flow of one emitter branch, not the total pump flow.
            "nominal_zone_flow": f"mod.hydronicSystem.gainVal{valve}Zon.k",
            "pump_gain": f"mod.hydronicSystem.gainVal{valve}Zon.k",
            "rise_time": valve_base + ".riseTime",
            "filter_order": valve_base + ".filter.order",
            "filter_normalized": valve_base + ".filter.normalized",
            "R": valve_base + ".R",
            "leakage": valve_base + ".l",
            "delta0": valve_base + ".delta0",
            "bandwidth": thermostat_base + ".onOffCon.bandwidth",
            "latch": thermostat_base + ".onOffCon.y",
            "pump_threshold": f"mod.hydronicSystem.greaterThresholdVal{valve}Z.threshold",
        })
    pump_base = "mod.hydronicSystem.pump"
    return {
        "zones": zones,
        "pump": {
            # add.y is the internal request before the optional overwrite;
            # pump.m_flow_in is the request actually delivered to the pump.
            "request": "mod.hydronicSystem.add.y",
            "input": pump_base + ".m_flow_in",
            "overwrite_request": "hydronicSystem_oveMpumCon_y",
            "nominal": pump_base + ".m_flow_nominal",
            "actual": pump_base + ".m_flow_actual",
            "flow": pump_base + ".m_flow",
            "state": [pump_base + ".filter.x[1]", pump_base + ".filter.x[2]"],
            "filter_output": pump_base + ".filter.y",
            "rise_time": pump_base + ".riseTime",
            "filter_order": pump_base + ".filter.order",
            "filter_normalized": pump_base + ".filter.normalized",
        },
    }


# Continuous valve/pump channels are averaged on the FMU integration grid.
# Start/end state channels are kept separately by the identification recorder;
# an interval average must never be reused as a future measured forecast.
_VALVE_INTERVAL_KEYS = (
    "valve_command", "valve_overwrite_command", "valve_filter_state",
    "valve_actual", "valve_phi", "valve_flow", "valve_flow_normalized",
    "valve_flow_valve_nominal", "valve_latch", "pump_request",
    "pump_request_normalized", "pump_input", "pump_filter_state",
    "pump_filter_output", "pump_flow", "pump_flow_normalized",
)
_VALVE_SAMPLE_KEYS = _VALVE_INTERVAL_KEYS + (
    "valve_nominal_flow", "valve_nominal_zone_flow", "valve_bandwidth",
    "valve_rise_time", "valve_filter_order", "valve_filter_normalized",
    "valve_R", "valve_leakage", "valve_delta0", "valve_pump_threshold",
    "valve_pump_gain", "pump_nominal_flow", "pump_rise_time",
    "pump_filter_order", "pump_filter_normalized",
)


# Multizone emission-pump PI channels.  New observation names use the
# ``pump_pi_`` prefix so they can never collide with the twozone valve/pump
# channels above; the five legacy names are kept for backwards compatibility.
_PUMP_PI_OBS = {
    "error": "pump_error", "setpoint": "pump_setpoint", "actual": "pump_flow_actual",
    "nominal": "pump_nominal", "power": "pump_power",
}
_PUMP_PI_KELVIN = {"setpoint", "measurement"}
_PUMP_PI_LEGACY_OBS = tuple(_PUMP_PI_OBS.values())


def _pump_pi_obs_keys(mapping):
    """Observation keys of the multizone pump-PI channels present in ``mapping``."""
    return [k for k in mapping
            if k.startswith("pump_pi_") or k in _PUMP_PI_LEGACY_OBS]


TESTCASES = {
    "twozone_apartment_hydronic": {
        "year": 2010,
        "floor": True,
        # FMU mod.dayZon.Afloor and mod.nigZon.Afloor (22 m² each).
        "zone_areas": [22.0, 22.0],
        "zones": ["dayZon", "nigZon"],
        "valve_dynamics": _twozone_valve_dynamics(),
        "inputs": {"setpoints": ["thermostatDayZon_oveTsetZon", "thermostatNigZon_oveTsetZon"],
                   "supply": "hydronicSystem_oveTHea",
                   # Normalized circulation-pump/flow decision.  The scale is
                   # read from the two radiant-slab nominal flows, not tuned on
                   # the evaluation cases.
                   "actuator": {"key": "pump", "base": "hydronicSystem_oveMpumCon",
                                "kind": "continuous", "output": "hydronicSystem_oveMpumCon_y",
                                "override": False,
                                "scale_variables": ["mod.dayZon.radiantSlab.m_flow_nominal",
                                                    "mod.nigZon.radiantSlab.m_flow_nominal"]}},
        "temp": ["dayZon_reaTRooAir_y", "nigZon_reaTRooAir_y"],
        "qrad": ["dayZon_reaPowFlooHea_y", "nigZon_reaPowFlooHea_y"],
        "p_hp": "hydronicSystem_reaPeleHeaPum_y",
        "p_pump": "hydronicSystem_reaPPum_y",
        "t_sup": "dayZon_reaTsupFloHea_y",
        "t_out": "weatherStation_reaWeaTDryBul_y",
        "solar": "weatherStation_reaWeaHGloHor_y",
        "internal": ["dayZon_reaPPlu_y", "dayZon_reaPLig_y", "dayZon_reaPowQint_y",
                     "nigZon_reaPPlu_y", "nigZon_reaPLig_y", "nigZon_reaPowQint_y"],
        "t_set": ["thermostatDayZon_oveTsetZon_y", "thermostatNigZon_oveTsetZon_y"],
    },
    "bestest_hydronic_heat_pump": {
        "year": 2018,
        "floor": True,
        "zone_areas": [192.0],             # mod.case900Template.AZone
        "constant_flow": True,
        "zones": ["zon"],
        "inputs": {"setpoints": ["oveTSet"], "supply": None,
                   # The heat pump has a direct compressor-speed input.  The
                   # circulation pump stays on; the compressor modulates the
                   # heat delivered to the floor-heating water.
                   "actuator": {"key": "source", "base": "oveHeaPumY", "kind": "continuous",
                                "output": "oveHeaPumY_y", "excite": True, "direct_source": True,
                                "levels": [0.0, 0.25, 0.5, 0.75, 1.0]},
                   "aux_on": [{"base": "ovePum", "value": 1.0}]},
        "temp": ["reaTZon_y"],
        "qrad": ["reaQFloHea_y"],
        "p_hp": "reaPHeaPum_y",
        # Official ElectricPower also includes the fan and emitter pump.
        "p_pump": ["reaPFan_y", "reaPPumEmi_y"],
        "t_sup": "reaTSup_y",
        # The FMU exposes the floor-heating water volume as a real FMI state.
        # Its measured mass gives the storage heat capacity physically.
        "water_temp": ["mod.floHea.vol[1].T"],
        "water_mass": ["mod.floHea.vol[1].dynBal.m"],
        "t_out": "weaSta_reaWeaTDryBul_y",
        "solar": "weaSta_reaWeaHGloHor_y",
        "internal": [],
        "t_set": ["reaTSetHea_y"],
    },
    "bestest_hydronic": {
        "year": 1995,
        "floor": False,
        "zone_areas": [48.0],              # mod.case900Template.AZone
        # Constant-flow radiator circuit: heat emission follows water and room
        # temperature whenever the pump runs; the thermostat does not switch
        # the emitter heat off instantaneously.
        "constant_flow": True,
        "zones": ["zon"],
        "inputs": {"setpoints": ["oveTSetHea"], "supply": "oveTSetSup",
                   "actuator": {"key": "pump", "base": "ovePum", "kind": "binary",
                                "output": "ovePum_y"}},
        "temp": ["reaTRoo_y"],
        # reaQHea_y is gas input (hea.Q_flow / eta), not emitter heat.
        # The radiator heat port has the opposite sign to heat delivered to
        # the room; source_heat is the heat entering the water circuit.
        "qrad": "mod.rad.Q_flow",
        "qrad_scale": -1.0,
        "source_heat": "mod.hea.Q_flow",
        "p_hp": None,
        "p_pump": "reaPPum_y",
        "q_energy": "reaQHea_y",          # gas-boiler case: thermal kWh count as energy
        "t_sup": "oveTSetSup_y",
        # The BESTEST hydronic FMU exposes five radiator water volumes as
        # local FMI states.  T is in K and dynBal.m in kg; together they give
        # both the measured storage temperature and its physical heat capacity.
        "water_temp": [f"mod.rad.vol[{i}].T" for i in range(1, 6)],
        "water_mass": [f"mod.rad.vol[{i}].dynBal.m" for i in range(1, 6)],
        "t_out": "weaSta_reaWeaTDryBul_y",
        "solar": "weaSta_reaWeaHGloHor_y",
        "internal": [],
        "t_set": ["oveTSetHea_y"],
    },
    "multizone_residential_hydronic": {
        "year": 2005,
        "floor": False,
        "zones": ["bth", "liv", "ro1", "ro2", "ro3", "hal"],
        # FMU room areas; controlled order matches the five setpoints above.
        "zone_areas": [6.46, 30.32, 11.16, 9.85, 14.28],
        # Hal has a measured room temperature and radiator but no heating
        # setpoint: model it as a passive, uncontrolled room, not as a sixth
        # MPC decision.
        "uncontrolled_zones": [{"id": "hal", "controlled": False, "measured": True,
                                "floor": 0, "envelope": 12.0, "emitter": 50.0,
                                "oppervlak_m2": 7.05,  # mod.hal.AFlo
                                "emitter_types": ["radiator"], "internal": 0.0, "solar": 0.0}],
        "inputs": {"setpoints": ["conHeaBth_oveTSetHea", "conHeaLiv_oveTSetHea", "conHeaRo1_oveTSetHea",
                                 "conHeaRo2_oveTSetHea", "conHeaRo3_oveTSetHea"],
                   "supply": "oveTSetSup",
                   "actuator": {"key": "pump", "base": "oveEmiPum", "kind": "continuous",
                                "output": "oveEmiPum_y", "override": False}},
        "temp": ["conHeaBth_reaTZon_y", "conHeaLiv_reaTZon_y", "conHeaRo1_reaTZon_y",
                 "conHeaRo2_reaTZon_y", "conHeaRo3_reaTZon_y", "reaTHal_y"],
        # The FMU exposes heating delivered to every thermal zone, including
        # passive Hal.  Keep these as emitter heat; boiler gas input remains
        # q_energy below and the heater-to-water heat is source_heat.
        "qrad": ["reaHeaBth_y", "reaHeaLiv_y", "reaHeaRo1_y",
                 "reaHeaRo2_y", "reaHeaRo3_y", "reaHeaHal_y"],
        "source_heat": "mod.boi.chaudiere.QWat_flow",
        "p_hp": None,
        "p_pump": "boi_reaPpum_y",
        # The residential FMU has five room cooling units in addition to the
        # boiler pump; official BOPTEST ElectricPower includes all of them.
        "p_ele": [f"conCoo{room}_reaPCoo_y" for room in ("Bth", "Hal", "Liv", "Ro1", "Ro2", "Ro3")],
        "q_energy": "boi_reaGasBoi_y",     # boiler gas use, already thermal W
        "thermal_plan": True,              # MPC plans on the gas price per delivered kWh
        # The emission pump is FMU-owned: a LimPID controller watches the living
        # room against a fixed 19 C setpoint and drives the circulation flow.
        # ``pump_pi`` exposes the controller state, its measured parameters and
        # the resulting mass flow so the bench can replicate the causal pump
        # model instead of inventing a binary supply threshold or replaying a
        # future measured pump trajectory.  Absolute temperatures are converted
        # to degC in _obs; ``error`` is a difference and stays in K.
        "pump_pi": {
            "error": "mod.conPumHea.conHea.P.u",
            "setpoint": "mod.conPumHea.TSet",
            "measurement": "mod.conPumHea.conHea.u_m",
            "integral": "mod.conPumHea.conHea.I.y",
            "output": "mod.conPumHea.conHea.y",
            "input": "mod.pumEmiSystem.inputSwitch.u",
            "actual": "mod.pumEmiSystem.m_flow_actual",
            "nominal": "mod.pumEmiSystem.m_flow_nominal",
            "gain": "mod.conPumHea.Khea",
            "k": "mod.conPumHea.conHea.P.k",
            "ti": "mod.conPumHea.conHea.Ti",
            "ni": "mod.conPumHea.conHea.Ni",
            "ymin": "mod.conPumHea.conHea.yMin",
            "ymax": "mod.conPumHea.conHea.yMax",
            "rise_time": "mod.pumEmiSystem.riseTime",
            "power": "boi_reaPpum_y",
            "emission_power": "mod.pumEmiSystem.P",
        },
        "t_sup": "reaTSup_y",
        # Physical water states: six room radiator groups followed by the
        # boiler.  Group temperatures are mass-weighted in BoptestEnv._obs;
        # the total storage state uses all groups, including the boiler.
        "water_groups": [
            _radiator_water_group("mod.radBth"),
            _radiator_water_group("mod.rad_Salon"),
            _radiator_water_group("mod.radRo1"),
            _radiator_water_group("mod.radRo2"),
            _radiator_water_group("mod.radRo3"),
            _radiator_water_group("mod.radHal"),
            {"temp": ["mod.boi.chaudiere.vol.preTem.T"],
             "mass": ["mod.boi.chaudiere.vol.dynBal.m"], "zone": False},
        ],
        "t_out": "weatherStation_reaWeaTDryBul_y",
        "solar": "weatherStation_reaWeaHGloHor_y",
        "internal": [],
        "t_set": ["conHeaBth_oveTSetHea_y", "conHeaLiv_oveTSetHea_y", "conHeaRo1_oveTSetHea_y",
                  "conHeaRo2_oveTSetHea_y", "conHeaRo3_oveTSetHea_y"],
    },
    "bestest_air": {
        "year": 1995,
        # Case600FF/Case900FF uses AFlo=48 m² (6 m × 8 m).
        "area": 48.0,
        "zone_areas": [48.0],              # mod.zon.roo.AFlo
        "floor": False,
        "constant_flow": True,             # fan-coil emits whenever its fan is on
        # fan-coil air heating: emitter heat straight into the air
        "zones": ["zon"],
        # setpoint-only actuation: the FCU coil tracks the zone setpoint; overriding the
        # hot-water supply temperature (fcu_oveTSup) makes the coil dump heat uncontrolled
        "inputs": {"setpoints": ["con_oveTSetHea"], "supply": None,
                   "actuator": {"key": "fan", "base": "fcu_oveFan", "kind": "continuous",
                                "output": "fcu_oveFan_y", "heat_binary": False,
                                "power_w": 173.0, "excite": True,
                                "levels": [0.0, 0.5, 1.0]}},
        "temp": ["zon_reaTRooAir_y"],
        # The FCU has separate thermal and input-power signals.  ``reaPHea`` is
        # the heating gas/input power (the FMU's heating COP is 0.9), while
        # ``powHeaThe``/``powCooThe`` are the signed thermal heat to the room.
        # Cooling is not optional here: a fan blowing 21 C supply air into a
        # warmer room extracts heat even when the heating output is zero.
        "qrad": ["mod.fcu.powHeaThe.y"],
        "q_cool": ["mod.fcu.powCooThe.y"],
        "p_heat": "fcu_reaPHea_y",
        "p_cool": "fcu_reaPCoo_y",
        "p_hp": None,
        "p_pump": "fcu_reaPFan_y",
        "p_ele": ["fcu_reaPCoo_y"],
        "q_energy": "fcu_reaPHea_y",       # official BOPTEST GasPower input
        "thermal_plan": True,
        # The FCU coil tracks the zone setpoint internally.  Let the MPC use the
        # fan as the heat on/off decision and keep the baseline setpoint, rather
        # than asking for uncontrolled heat through setpoint shifts.
        "fan_only": True,
        # The internal heating/cooling PI loops own fan and coil supply.  MPC
        # may move the zone setpoint, but must not overwrite fan independently:
        # doing so can force cooling while the heating PI output is zero.
        "internal_fcu_control": True,
        # FlowControlled_m_flow uses a normalized, second-order
        # CriticalDamping input filter.  Record its states and actual flow;
        # the command alone is not the heat-transfer or fan-power flow.
        "fan_dynamics": {
            "nominal": "mod.fcu.fan.m_flow_nominal",
            "rise_time": "mod.fcu.fan.riseTime",
            "order": "mod.fcu.fan.filter.order",
            "normalized": "mod.fcu.fan.filter.normalized",
            "state": ["mod.fcu.fan.filter.x[1]", "mod.fcu.fan.filter.x[2]"],
            "actual": "mod.fcu.fan.m_flow",
            "power": "mod.fcu.fan.P"},
        "t_sup": "fcu_oveTSup_y",
        # The FCU coil supply temperature is the state that determines heat
        # release; expose it through the same water-state channel (no water
        # mass is available for this air case).
        "water_temp": ["fcu_oveTSup_y"],
        # Internal heating PI controller of the FCU.  The bench model replicates
        # this controller instead of fitting an opaque coil-setpoint curve.
        "pi": {"integral": "mod.con.heaPI.I.y", "output": "mod.con.heaPI.y",
               "setpoint": "mod.con.heaPI.u_s", "measurement": "mod.con.heaPI.u_m",
               "k": "mod.con.heaPI.k", "ti": "mod.con.heaPI.Ti", "ni": "mod.con.heaPI.Ni",
               "ymin": "mod.con.heaPI.yMin", "ymax": "mod.con.heaPI.yMax",
               # heaTem maps the PI fan command to coil supply temperature:
               # TSup = clip(offset + gain*yFan, low, high).  These FMU values
               # are in K and are converted to degC when recorded.
               "offset": "mod.con.heaTem.const.k", "gain": "mod.con.heaTem.gain.k",
               "t_min": "mod.con.heaTem.TLow", "t_max": "mod.con.heaTem.THig"},
        # The four-pipe controller has a second, non-reverse-acting PI and a
        # hysteretic heating/cooling supply switch.  Record both rather than
        # treating every 21 C supply as heating-only operation.
        "pi_cool": {"integral": "mod.con.cooPI.I.y", "output": "mod.con.cooPI.y",
                    "setpoint": "mod.con.cooPI.u_s", "measurement": "mod.con.cooPI.u_m",
                    "k": "mod.con.cooPI.k", "ti": "mod.con.cooPI.Ti", "ni": "mod.con.cooPI.Ni",
                    "ymin": "mod.con.cooPI.yMin", "ymax": "mod.con.cooPI.yMax",
                    "offset": "mod.con.cooTem.const.k", "gain": "mod.con.cooTem.gain.k",
                    "t_min": "mod.con.cooTem.TLow", "t_max": "mod.con.cooTem.THig",
                    "switch": "mod.con.hysCoo.y", "fan_output": "mod.con.yFan",
                    "supply_output": "mod.con.TSup", "reverse": "mod.con.cooTem.reverseAction"},
        "t_set_cool": "con_oveTSetCoo_y",
        # Thermostat_T uses the original CombiTimeTable output for the
        # hysteresis switch, while cooPI uses the overwrite output above.
        "t_set_cool_raw": "mod.con.TSetCoo.y[1]",
        # The room has one outdoor-air source and one sink at 0.5 ACH.
        # Convert the measured source mass flow to equivalent m3/h; do not
        # count both ports as if they were two independent ventilation flows.
        "ventilation": {"flow": "mod.zon.roo.air.ports[2].m_flow",
                        "density": "mod.zon.roo.air.vol.dynBal.medium.d"},
        "t_out": "zon_weaSta_reaWeaTDryBul_y",
        # Transmitted window solar power in W (direct + diffuse), not global
        # horizontal irradiance in W/m².  The room model applies the window
        # optics internally; these two channels are the measured heat input.
        "solar": ["mod.zon.roo.conExtWinRad[1].QTraDir_flow",
                  "mod.zon.roo.conExtWinRad[1].QTraDif_flow"],
        # MixedAir.qGai_flow is in W/m², split into radiant, convective and
        # latent components.  Use the sensible (radiant + convective) components
        # for the dry-bulb heat input and convert them with the FMU's floor area.
        # Unlike lighting+plugload alone, this also includes occupancy gains.
        "internal": ["mod.zon.roo.qGai_flow[1]", "mod.zon.roo.qGai_flow[2]"],
        "internal_scale": "mod.zon.roo.AFlo",
        # Keep the FMU's physical radiant/convective/latent split as separate
        # channels.  The reduced-order model must not send radiant gains
        # directly to the air node (or through an emitter's fs split).
        "internal_rad": ["mod.zon.roo.qGai_flow[1]"],
        "internal_con": ["mod.zon.roo.qGai_flow[2]"],
        "internal_lat": ["mod.zon.roo.qGai_flow[3]"],
        "solar_rad": ["mod.zon.roo.conExtWinRad[1].QTraDir_flow",
                      "mod.zon.roo.conExtWinRad[1].QTraDif_flow"],
        "solar_con": [],
        "t_set": ["con_oveTSetHea_y"],
    },
}


def zone_bindings(spec):
    """Return the declared FMU-channel to zone binding for a bench case.

    The arrays in ``TESTCASES`` describe channels, not official KPI source
    order.  Keep the mapping explicit and validate it once: temperature
    channels map to zone IDs by their declared channel name, while controlled
    setpoint channels map to the controlled zone IDs in declaration order.
    Passive zones have no setpoint and are never used for actuation.

    ``zone_ids`` is the canonical model order: controlled zones first, then
    passive rooms in the order used by ``build_house``.  FMU channel order may
    be different (including an interleaved passive room).  The raw channel
    indices needed to canonicalize an observation are returned explicitly as
    ``temp_model_indices``; no downstream code has to infer that order from a
    prefix or from the official KPI source order.
    """
    declared_zones = [str(z) for z in spec.get("zones", [])]
    temps = [str(s) for s in spec.get("temp", [])]
    passive = [str(z["id"]) for z in spec.get("uncontrolled_zones", [])]
    explicit_temp_zone = spec.get("temp_zone_by_signal")
    if explicit_temp_zone is not None:
        if not isinstance(explicit_temp_zone, dict):
            raise ValueError("temp_zone_by_signal must be a signal-to-zone mapping")
        explicit_temp_zone = {str(s): str(z) for s, z in explicit_temp_zone.items()}
    if (len(set(declared_zones)) != len(declared_zones)
            or len(set(temps)) != len(temps) or len(set(passive)) != len(passive)):
        raise ValueError("zone IDs and temperature channels must be unique")
    # Some custom specs keep passive zones out of ``zones`` but still expose
    # their temperature channels.  Append those IDs in declaration order.
    zones = list(declared_zones)
    for zone in passive:
        if zone not in zones:
            zones.append(zone)
    if len(zones) != len(temps):
        raise ValueError("passive zones must have declared temperature channels")
    omitted_passive = [zone for zone in passive if zone not in declared_zones]
    if omitted_passive and explicit_temp_zone is None:
        raise ValueError(
            "passive-omitted/interleaved temperature declarations require an explicit "
            "temp_zone_by_signal mapping; channel order cannot be inferred safely"
        )
    if explicit_temp_zone is not None:
        if set(explicit_temp_zone) != set(temps) or set(explicit_temp_zone.values()) != set(zones):
            raise ValueError("temp_zone_by_signal must map every temperature to every zone exactly once")
        if len(set(explicit_temp_zone.values())) != len(zones):
            raise ValueError("temp_zone_by_signal contains duplicate zone assignments")
    passive_set = set(passive)
    controlled = [zone for zone in zones if zone not in passive_set]
    # build_house appends extra_zones in uncontrolled_zones declaration order.
    # Use that same order for the canonical model vector, even when the FMU
    # temperature declaration interleaves the passive room.
    model_zones = controlled + [zone for zone in passive if zone in zones]
    if len(model_zones) != len(zones) or set(model_zones) != set(zones):
        raise ValueError("zone binding does not cover every declared zone exactly once")
    setpoints = [str(s) for s in spec.get("inputs", {}).get("setpoints", [])]
    if len(controlled) != len(setpoints):
        raise ValueError("controlled zones and setpoint channels must have the same length")
    if len(set(controlled)) != len(controlled) or len(set(setpoints)) != len(setpoints):
        raise ValueError("controlled zone IDs and setpoint channels must be unique")
    t_set = [str(s) for s in spec.get("t_set", [])]
    if t_set and len(t_set) != len(setpoints):
        raise ValueError("t_set and setpoint channels must have the same length")
    if len(set(t_set)) != len(t_set):
        raise ValueError("setpoint output channels must be unique")
    temp_zone = (explicit_temp_zone if explicit_temp_zone is not None
                 else dict(zip(temps, zones)))
    signal_by_zone = {zone: signal for signal, zone in temp_zone.items()}
    model_index_by_zone = {zone: index for index, zone in enumerate(model_zones)}
    temp_model_index_by_signal = {
        signal: model_index_by_zone[temp_zone[signal]] for signal in temps
    }
    temp_model_indices = tuple(
        temps.index(signal_by_zone[zone]) for zone in model_zones
    )
    setpoint_zone = dict(zip(t_set, controlled)) if t_set else {}
    setpoint_base = dict(zip(controlled, setpoints))
    return {
        "zone_ids": tuple(model_zones),
        "declared_zone_ids": tuple(zones),
        "explicit_temp_mapping": explicit_temp_zone is not None,
        "controlled_zone_ids": tuple(controlled),
        "passive_zone_ids": tuple(passive),
        "model_index_by_zone": model_index_by_zone,
        "controlled_temp_indices": tuple(model_index_by_zone[zone] for zone in controlled),
        "temp_zone_by_signal": temp_zone,
        "temp_model_index_by_signal": temp_model_index_by_signal,
        "temp_model_indices": temp_model_indices,
        "setpoint_zone_by_signal": setpoint_zone,
        "setpoint_signal_by_zone": {zone: signal for signal, zone in setpoint_zone.items()},
        "setpoint_base_by_zone": setpoint_base,
    }


def controlled_zone_ids(spec):
    """Controlled zone IDs in model/action order (passive rooms excluded)."""
    return list(zone_bindings(spec)["controlled_zone_ids"])


DEFAULT_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "moprecont-boptest")


def _preload_libs(lib_dir):
    """Preload shared libraries (e.g. libgfortran.so.4) with RTLD_GLOBAL so the FMU finds them."""
    if not lib_dir or not os.path.isdir(lib_dir):
        return
    for f in sorted(os.listdir(lib_dir)):
        if f.endswith(".so") or ".so." in f:
            try:
                ctypes.CDLL(os.path.join(lib_dir, f), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def ensure_fmu(testcase, cache_dir=None):
    """Download (once) and extract the test-case FMU; returns the unzip directory."""
    cache_dir = cache_dir or os.environ.get("MOPRECONT_BOPTEST_CACHE", DEFAULT_CACHE)
    unzipdir = os.path.join(cache_dir, testcase)
    if os.path.isdir(os.path.join(unzipdir, "binaries")):
        return unzipdir
    os.makedirs(cache_dir, exist_ok=True)
    fmu_path = os.path.join(cache_dir, testcase + ".fmu")
    if not os.path.exists(fmu_path):
        urllib.request.urlretrieve(FMU_URL.format(testcase=testcase), fmu_path)
    with zipfile.ZipFile(fmu_path) as z:
        z.extractall(unzipdir)
    return unzipdir


BOPTEST_PYTHON = (3, 12)


def validate_boptest_runtime():
    """Keep FMU benchmarks on the runtime used by the BOPTEST CI gate.

    The override is intentionally explicit and is recorded in the result manifest;
    it is not a silent fallback for an unsupported Python version.
    """
    if sys.version_info[:2] != BOPTEST_PYTHON and os.environ.get("MOPRECONT_BOPTEST_ALLOW_UNSUPPORTED") != "1":
        raise RuntimeError(
            f"BOPTEST requires CPython {BOPTEST_PYTHON[0]}.{BOPTEST_PYTHON[1]} for reproducible FMU results; "
            f"running {platform.python_version()}. Use the pinned bench environment or set "
            "MOPRECONT_BOPTEST_ALLOW_UNSUPPORTED=1 for a diagnostic run.")


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _package_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        try:
            module = __import__(name)
            return getattr(module, "__version__", "unknown")
        except Exception:
            return "unknown"


def runtime_manifest(testcase, cache_dir=None, lib_dir=None):
    """Reproducibility manifest for one FMU benchmark run."""
    cache_dir = cache_dir or os.environ.get("MOPRECONT_BOPTEST_CACHE", DEFAULT_CACHE)
    fmu_path = os.path.join(cache_dir, testcase + ".fmu")
    unzipdir = os.path.join(cache_dir, testcase)
    # A result manifest must never trigger a network download after the run.
    # Normal bench runs already have both files; with a cold/offline cache we
    # report the missing FMU hash instead of failing after all computation.
    if os.path.exists(fmu_path) or os.path.isdir(os.path.join(unzipdir, "binaries")):
        unzipdir = ensure_fmu(testcase, cache_dir)
    binaries = {}
    binary_root = os.path.join(unzipdir, "binaries")
    for root, _, files in os.walk(binary_root):
        for name in sorted(files):
            path = os.path.join(root, name)
            binaries[os.path.relpath(path, unzipdir)] = _file_sha256(path)
    lib_dir = lib_dir or os.environ.get("MOPRECONT_BOPTEST_LIBDIR")
    libraries = {}
    if lib_dir and os.path.isdir(lib_dir):
        for name in sorted(os.listdir(lib_dir)):
            path = os.path.join(lib_dir, name)
            if os.path.isfile(path) and (name.endswith(".so") or ".so." in name):
                libraries[name] = _file_sha256(path)
    return {
        "python": platform.python_version(),
        "python_full": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "numpy": _package_version("numpy"),
        "scipy": _package_version("scipy"),
        "fmpy": _package_version("fmpy"),
        "fmu_tag": BOPTEST_TAG,
        "fmu_sha256": _file_sha256(fmu_path) if os.path.exists(fmu_path) else None,
        "fmu_binaries_sha256": binaries,
        "libdir": os.path.abspath(lib_dir) if lib_dir else None,
        "native_libraries_sha256": libraries,
        "unsupported_runtime_override": os.environ.get("MOPRECONT_BOPTEST_ALLOW_UNSUPPORTED") == "1",
    }


class BoptestEnv:
    """Gymnasium-style step interface over one BOPTEST test case.

    action: None (baseline controller) or {"setpoints": [...], "supply": float} in degC.
    reward: -(energy cost + legacy schedule/active comfort penalty) of the step, in EUR with
    weights from the price profile.  The separately versioned official BOPTEST gate KPIs are
    exposed as ``kh_*_boptest`` and do not change this reward's meaning.
    """

    def __init__(self, testcase="twozone_apartment_hydronic", step_s=900, comfort=(20.0, 24.0),
                 price_day=0.30, price_night=0.15, price_peak=0.60, peak_hours=(17, 20),
                 thermal_price=None, thermal_factor=0.5, cache_dir=None, lib_dir=None,
                 price_profile=None, integration_step_s=60.0):
        validate_boptest_runtime()
        fmpy = __import__("fmpy")  # optional dependency (extra "bench")
        self.spec = TESTCASES[testcase]
        self._zone_bindings = zone_bindings(self.spec)
        self.testcase = testcase
        self.step_s = float(step_s)
        self.integration_step_s = min(float(integration_step_s), self.step_s)
        if self.step_s <= 0 or self.integration_step_s <= 0:
            raise ValueError("step_s and integration_step_s must be positive")
        self.comfort = comfort
        self.price_day, self.price_night, self.price_peak = price_day, price_night, price_peak
        self.peak_hours = peak_hours
        # optional 24 h price profile (EUR/kWh) from bench/scenarios.py; overrides the rule above
        self.price_profile = None if price_profile is None else np.asarray(price_profile, float)
        # thermal energy (gas/boiler, q_energy) follows the same time-varying price signal as
        # electricity, scaled by thermal_factor (gas is cheaper per kWh than electricity)
        self.thermal_price = thermal_price   # None -> price_at(t) * thermal_factor
        self.thermal_factor = float(thermal_factor)
        self.comfort_schedule = None          # optional (n_steps, NZ) schedule setpoints for the
                                              # BOPTEST-convention comfort KPIs (vs schedule)
        lib_dir = lib_dir or os.environ.get("MOPRECONT_BOPTEST_LIBDIR")
        _preload_libs(lib_dir)
        unzipdir = ensure_fmu(testcase, cache_dir)
        # Keep the exact FMU directory used for the model description.  A reset
        # must not silently re-resolve a custom cache_dir to the default cache.
        self._unzipdir = unzipdir
        self._init_official_kpi(unzipdir)
        self.md = fmpy.read_model_description(os.path.join(unzipdir, "modelDescription.xml"), validate=False)
        self.vr = {v.name: v.valueReference for v in self.md.modelVariables}
        self.fmu = fmpy.instantiate_fmu(unzipdir, self.md, fmi_type="CoSimulation")
        self.actuator_scale = 1.0
        actuator = self.spec["inputs"].get("actuator")
        if actuator and actuator.get("scale_variables"):
            values = [float(self._get(name)) for name in actuator["scale_variables"]
                      if name in self.vr]
            if not values or sum(values) <= 0.0:
                raise ValueError(f"cannot determine nominal flow scale for {testcase}")
            self.actuator_scale = float(sum(values))
        self.t = None
        self.n_steps = 0
        self._kpi = None
        self.last_samples = []

    def _init_official_kpi(self, unzipdir):
        """Bind the official KPI resources to exact FMU temperature channels.

        The legacy schedule/active reward remains separate.  This binding is
        fail-closed: a missing official signal or an ambiguous active-zone
        mapping is an error, never a reason to silently drop a zone (notably
        the multizone Hal measurement).
        """
        self._official_case = load_official_case(
            os.path.join(unzipdir, "resources"), testcase=self.testcase
        )
        bindings = getattr(self, "_zone_bindings", None) or zone_bindings(self.spec)
        self._zone_bindings = bindings
        temp_names = list(self.spec["temp"])
        missing = [signal for signal in self._official_case.signals if signal not in temp_names]
        if missing:
            raise ValueError(
                f"official BOPTEST temperature signals are not exposed by {self.testcase}: {missing}"
            )
        # Observations are canonicalized to the model zone order.  Keep the
        # official signal -> canonical index mapping explicit rather than
        # assuming that FMU channel order equals model order.
        self._official_temp_indices = {
            signal: bindings["temp_model_index_by_signal"][signal]
            for signal in self._official_case.signals
        }
        controlled = list(bindings["controlled_zone_ids"])
        temp_zone = bindings["temp_zone_by_signal"]
        covered_zones = {
            temp_zone[signal] for signal in self._official_case.signals
            if signal in temp_zone
        }
        missing_controlled = [zone for zone in controlled if zone not in covered_zones]
        if missing_controlled:
            raise ValueError(
                f"official KPI sources do not cover controlled zones: {missing_controlled}"
            )
        t_set = list(self.spec.get("t_set", []))
        active_zones = {}
        active_setpoint_indices = {}
        for source in self._official_case.sources:
            model_zones = {temp_zone[signal] for signal in source.signals}
            controlled_zones = [zone for zone in model_zones if zone in controlled]
            if not controlled_zones:
                # Passive rooms such as Hal have an official comfort band but
                # no active thermostat setpoint; they remain in the official
                # gate KPI and are deliberately absent only from this diagnostic.
                continue
            if len(controlled_zones) != 1 or len(model_zones) != 1:
                raise ValueError(
                    f"ambiguous active setpoint mapping for official source {source.name}"
                )
            model_zone = controlled_zones[0]
            zone = source.zone_id
            index = controlled.index(model_zone)
            if zone in active_zones and active_zones[zone] != index:
                raise ValueError(f"conflicting active setpoint mapping for zone {zone}")
            active_zones[zone] = index
            if t_set:
                signal = bindings["setpoint_signal_by_zone"].get(model_zone)
                if signal is None:
                    raise ValueError(f"no declared setpoint channel for controlled zone {model_zone}")
                active_setpoint_indices[zone] = t_set.index(signal)
            else:
                # Lightweight synthetic specs may omit t_set; their observation
                # array follows the declared controlled-zone order.
                active_setpoint_indices[zone] = index
        self._official_active_zone_indices = active_zones
        self._official_active_setpoint_indices = active_setpoint_indices
        self._official_accumulator = OfficialComfortAccumulator(
            self._official_case,
            signal_unit="degC",
            active_unit="degC",
            wrap_year=True,
        )

    # -- gym API ---------------------------------------------------------
    def reset(self, start_time=0.0, period_s=7 * 86400.0):
        if self.fmu is not None:
            try:
                self.fmu.terminate()
                self.fmu.freeInstance()
            except Exception:
                pass
        fmpy = __import__("fmpy")
        self.fmu = fmpy.instantiate_fmu(self._unzipdir, self.md, fmi_type="CoSimulation")
        self.fmu.setupExperiment(tolerance=0.0, startTime=float(start_time), stopTime=float(start_time + period_s))
        self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()
        self.start_time = float(start_time)
        self.t = float(start_time)
        self.end = float(start_time + period_s)
        self.n_steps = 0
        self.last_samples = []
        self._kpi = {"energy_kwh": 0.0, "cost_eur": 0.0, "kh_under": 0.0, "kh_over": 0.0, "kwh": 0.0,
                     "kh_under_active": 0.0, "kh_over_active": 0.0}
        self._official_accumulator.reset()
        obs = self._obs()
        self._record_official_sample(obs, control_endpoint=True)
        return obs, {}

    def step(self, action=None):
        if self.t >= self.end:
            return self._obs(), 0.0, True, False, {"kpi": self.kpis()}
        control_start = self.t
        control_end = min(self.end, control_start + self.step_s)
        if action is not None:
            bindings = getattr(self, "_zone_bindings", None) or zone_bindings(self.spec)
            controlled = list(bindings["controlled_zone_ids"])
            values = action["setpoints"]
            if not isinstance(values, dict) and len(values) != len(controlled):
                raise ValueError("action setpoints must cover every controlled zone exactly once")
            for index, zone in enumerate(controlled):
                base = bindings["setpoint_base_by_zone"][zone]
                sp = values[zone] if isinstance(values, dict) else values[index]
                self.fmu.setReal([self.vr[base + "_activate"]], [1.0])
                self.fmu.setReal([self.vr[base + "_u"]], [float(sp) + 273.15])
            if self.spec["inputs"]["supply"] and action.get("supply") is not None:
                self.fmu.setReal([self.vr[self.spec["inputs"]["supply"] + "_activate"]], [1.0])
                self.fmu.setReal([self.vr[self.spec["inputs"]["supply"] + "_u"]], [float(action["supply"]) + 273.15])
            actuator = self.spec["inputs"].get("actuator")
            if actuator and actuator.get("override", True) and action.get(actuator["key"]) is not None:
                self._set_actuator(float(action[actuator["key"]]))
                # Auxiliary actuators that must remain enabled while the main
                # actuator is overridden (the heat-pump circulation pump).
                for aux in self.spec["inputs"].get("aux_on", []):
                    self.fmu.setReal([self.vr[aux["base"] + "_activate"]], [1.0])
                    self.fmu.setReal([self.vr[aux["base"] + "_u"]], [float(aux.get("value", 1.0))])
            self._apply_overwrites(action.get("overwrites") or {})

        # Keep the control action constant, but integrate continuous FMU outputs on the
        # fine measurement grid (60 s by default).  A single endpoint sample must not
        # become a whole hour of energy (BOPTEST boilers can emit a pulse between
        # communication points).  The bench aggregates these samples to its 900 s
        # estimator grid separately.
        self.last_samples = []
        obs_before = self._obs()
        totals = {}
        total_dt = 0.0
        reward = 0.0
        while self.t < control_end - 1e-9:
            dt = min(self.integration_step_s, control_end - self.t)
            sub_start = self.t
            self.fmu.doStep(currentCommunicationPoint=sub_start, communicationStepSize=dt)
            self.t = sub_start + dt
            obs_after = self._obs()
            self._record_official_sample(
                obs_after, control_endpoint=(self.t >= control_end - 1e-9)
            )
            interval = self._interval_observation(obs_before, obs_after, dt)
            schedule_index = (sub_start - self.start_time) / 900.0
            reward -= self._step_cost(obs_after, interval=interval, dt_s=dt,
                                      interval_start=sub_start, schedule_index=schedule_index,
                                      count_comfort=False)
            self.last_samples.append({"start": self._sample_obs(obs_before),
                                      "end": self._sample_obs(obs_after),
                                      "interval": interval})
            for key in ("temp", "p_hp", "p_pump", "p_ele", "p_heat", "p_cool",
                        "q_energy", "source_heat", "q_heat", "q_cool", "qrad", "Qv", "fan_flow", "fan_power",
                        "t_out", "solar", "internal", "internal_rad", "internal_con", "internal_lat",
                        "solar_rad", "solar_con", "water", "water_mass", "water_zone", "actuator") \
                    + _VALVE_INTERVAL_KEYS + tuple(_pump_pi_obs_keys(obs_before)):
                if key not in interval:
                    continue
                totals[key] = totals.get(key, 0.0) + interval[key] * dt
            total_dt += dt
            obs_before = obs_after

        obs = obs_before
        if total_dt <= 0:
            raise RuntimeError("BoptestEnv.step received an empty control interval")
        obs["interval"] = {key: value / total_dt for key, value in totals.items()}
        obs["interval"]["dt_s"] = total_dt
        obs["interval"]["start_time"] = control_start
        obs["interval"]["end_time"] = control_end
        obs["interval"]["price"] = self.price_average(control_start, total_dt)
        for key in ("p_hp", "p_pump", "p_ele", "p_heat", "p_cool", "q_energy", "source_heat", "q_heat", "q_cool",
                    "fan_power", "fan_flow"):
            if key in obs:
                obs[key + "_end"] = obs[key]
        # Comfort is accounted once per control interval, at its endpoint;
        # energy was already accumulated on the fine measurement grid.
        reward -= self._step_cost(obs_before, dt_s=total_dt, interval_start=control_start,
                                  schedule_index=(control_end - self.start_time) / 900.0,
                                  count_energy=False)
        self.n_steps += 1
        terminated = self.t >= self.end
        truncated = total_dt < self.step_s - 1e-9
        return obs, reward, terminated, truncated, {"kpi": self.kpis()}

    def close(self):
        if self.fmu is not None:
            try:
                self.fmu.terminate()
                self.fmu.freeInstance()
            except Exception:
                pass
            self.fmu = None

    # -- internals -------------------------------------------------------
    def _get(self, names):
        if isinstance(names, str):
            return self.fmu.getReal([self.vr[names]])[0]
        return np.array(self.fmu.getReal([self.vr[n] for n in names]), float)

    def _get_boolean(self, name):
        return bool(self.fmu.getBoolean([self.vr[name]])[0])

    def input_limits(self, base):
        """Physical input limits in degC for a temperature input, or native units."""
        for variable in self.md.modelVariables:
            if variable.name == base + "_u":
                lo, hi = float(variable.min), float(variable.max)
                if variable.unit == "K":
                    lo, hi = lo - 273.15, hi - 273.15
                return lo, hi
        return None

    def supply_limits(self):
        base = self.spec["inputs"].get("supply")
        if not base:
            return None
        return self.input_limits(base) or (20.0, 50.0)

    def _apply_overwrites(self, overwrites):
        """Apply native-unit identification overwrites (``None`` releases)."""
        for base, value in (overwrites or {}).items():
            self.fmu.setReal([self.vr[base + "_activate"]], [0.0 if value is None else 1.0])
            if value is not None:
                self.fmu.setReal([self.vr[base + "_u"]], [float(value)])

    def _set_actuator(self, value):
        actuator = self.spec["inputs"]["actuator"]
        if actuator["kind"] == "binary":
            value = float(value >= 0.5)
        else:
            value = float(np.clip(value, 0.0, 1.0))
        raw = value * self.actuator_scale
        self.fmu.setReal([self.vr[actuator["base"] + "_activate"]], [1.0])
        self.fmu.setReal([self.vr[actuator["base"] + "_u"]], [raw])

    def _actuator_obs(self):
        actuator = self.spec["inputs"].get("actuator")
        if not actuator:
            return None
        value = float(self._get(actuator["output"]))
        if actuator.get("scale_variables"):
            value /= self.actuator_scale
        return value

    def _internal_gains(self, n_zones, key="internal"):
        """Return internal heat gains in W per zone for one channel group.

        Some FMUs expose internal loads per floor area rather than as electrical
        power.  The optional scale is read from the FMU itself (for example
        ``MixedAir.AFlo``), never from an evaluation-case calibration constant.
        ``None`` means that the FMU spec does not expose this split; an empty
        channel list is an explicit zero.
        """
        channels = self.spec.get(key)
        if channels is None:
            return None
        if not channels:
            return np.zeros(n_zones)
        values = self._get(channels).reshape(n_zones, -1).sum(axis=1)
        scale = self.spec.get("internal_scale")
        if scale is not None:
            if isinstance(scale, str):
                scale = self._get(scale)
            values = values * float(scale)
        return values

    def _solar_gain(self, key="solar"):
        """Return a solar channel group in W, or None when not specified."""
        channels = self.spec.get(key)
        if channels is None:
            return None
        if not channels:
            return 0.0
        return float(np.sum(self._get(channels)))

    def _water_topology(self):
        """Describe whether the exposed water channels are one physical state.

        A collection of radiator/boiler volumes is not automatically one tank.
        Keep that distinction explicit so fitting and storage initialization can
        fail closed instead of averaging independent temperatures.
        """
        groups = self.spec.get("water_groups")
        if groups:
            single_state = len(groups) == 1 or bool(self.spec.get("water_single_state", False))
            return {
                "kind": "single_group" if single_state else "mixed",
                "group_count": len(groups),
                "supported_single_tank": single_state,
                "common_supply": bool(self.spec.get("water_common_supply", False)
                                      or self.spec.get("t_sup")),
                "reason": (None if single_state else
                           "multiple independent water groups; per-tank dynamics are required"),
            }
        if self.spec.get("water_temp"):
            # Several volumes of one radiator circuit are a single lumped
            # circuit state, not independent tanks.
            return {"kind": "single_circuit", "group_count": 1,
                    "supported_single_tank": True, "common_supply": True,
                    "reason": None}
        return {"kind": "none", "group_count": 0, "supported_single_tank": True,
                "common_supply": bool(self.spec.get("t_sup")), "reason": None}

    def _water_observation(self):
        """Return zone water temperatures and the total mixed water state.

        Each group contains the physical volumes of one radiator (or the
        boiler).  Mass weighting avoids treating a large buffer and a small
        radiator volume as equal temperatures.  Zone groups may carry an
        explicit ``zone_id``; without one, only the legacy declaration order
        is accepted when it is unambiguous.  The boiler remains part of the
        total storage state but is not a room-zone vector entry.
        """
        zone_records, all_temps, all_masses = [], [], []

        def mean_temp(temp, mass):
            temp = np.atleast_1d(np.asarray(temp, float))
            mass = np.atleast_1d(np.asarray(mass, float))
            if temp.size == mass.size:
                valid = np.isfinite(temp) & np.isfinite(mass) & (mass > 0.0)
                if valid.any():
                    return float(np.sum(temp[valid] * mass[valid]) / np.sum(mass[valid]))
            finite = temp[np.isfinite(temp)]
            return float(np.mean(finite)) if finite.size else float("nan")

        for group in self.spec.get("water_groups", []):
            temp_names = group.get("temp", [])
            mass_names = group.get("mass", [])
            temp = (np.asarray(self._get(temp_names), float) - 273.15
                    if temp_names else np.array([]))
            mass = np.asarray(self._get(mass_names), float) if mass_names else np.array([])
            temp = np.atleast_1d(temp)
            mass = np.atleast_1d(mass)
            value = mean_temp(temp, mass)
            group_mass = float(np.sum(mass[np.isfinite(mass) & (mass > 0.0)])) if mass.size else 0.0
            if group.get("zone", True):
                zone_records.append((group.get("zone_id"), value))
            if np.isfinite(value):
                all_temps.append(value)
                all_masses.append(group_mass)

        bindings = getattr(self, "_zone_bindings", None)
        supplied_ids = [zone_id for zone_id, _value in zone_records
                        if zone_id is not None]
        if supplied_ids:
            if len(supplied_ids) != len(zone_records) or len(set(supplied_ids)) != len(supplied_ids):
                raise ValueError("every water zone group needs a unique zone_id")
            if bindings is None:
                raise ValueError("water zone_id mapping requires an initialized zone binding")
            known = set(bindings["zone_ids"])
            unknown = set(supplied_ids) - known
            if unknown:
                raise ValueError(f"water zone_id mapping contains unknown zones: {sorted(unknown)}")
            by_id = {zone_id: value for zone_id, value in zone_records}
            # Missing optional room measurements stay NaN; never shift the
            # remaining temperatures into another zone's column.
            zone_temps = [by_id.get(zone, np.nan) for zone in bindings["zone_ids"]]
        else:
            ambiguous = bindings is not None and (
                bindings.get("explicit_temp_mapping")
                or tuple(bindings["zone_ids"]) != tuple(bindings["declared_zone_ids"])
            )
            if len(zone_records) > 1 and ambiguous:
                raise ValueError(
                    "interleaved water_groups require an explicit zone_id on every zone group"
                )
            zone_temps = [value for _zone_id, value in zone_records]

        total_mass = float(np.sum(all_masses)) if all_masses else 0.0
        if all_temps and total_mass > 0.0:
            weights = np.asarray(all_masses, float)
            total_temp = float(np.sum(np.asarray(all_temps) * weights) / total_mass)
        elif all_temps:
            total_temp = float(np.mean(all_temps))
        else:
            total_temp = float("nan")
        return (np.asarray(zone_temps, float), np.asarray([total_temp]),
                np.asarray([total_mass]))

    def _valve_observation(self):
        """Read the FMU's valve/latch/filter/pump states and their parameters.

        Missing optional channels stay NaN instead of being replaced by a
        synthetic measured trajectory.  The twozone FMU exposes all of them;
        the optional handling keeps older/custom FMUs readable.
        """
        spec = self.spec.get("valve_dynamics")
        if not spec:
            return {}

        def real(name):
            return float(self._get(name)) if name in self.vr else float("nan")

        def first_real(names):
            for name in names:
                if name in self.vr:
                    return real(name)
            return float("nan")

        def boolean(name, default=False):
            if name not in self.vr:
                return bool(default)
            try:
                return bool(self._get_boolean(name))
            except Exception:
                return bool(float(self._get(name)) >= 0.5)

        commands, overwrite_commands, states, actual, phi, flows = [], [], [], [], [], []
        nominal, nominal_zone, bandwidth, rise, order, normalized = [], [], [], [], [], []
        rangeability, leakage, delta0, thresholds, pump_gains, latches = [], [], [], [], [], []
        for zone in spec["zones"]:
            commands.append(real(zone["command"]))
            overwrite_commands.append(real(zone["overwrite_command"]))
            states.append([real(name) for name in zone["state"]])
            actual.append(real(zone["actual"]))
            phi.append(real(zone["phi"]))
            flows.append(real(zone["flow"]))
            nominal.append(real(zone["nominal_flow"]))
            nominal_zone.append(real(zone.get("nominal_zone_flow", zone["pump_gain"])))
            bandwidth.append(real(zone["bandwidth"]))
            rise.append(real(zone["rise_time"]))
            order.append(real(zone["filter_order"]))
            normalized.append(boolean(zone["filter_normalized"], True))
            rangeability.append(real(zone["R"]))
            leakage.append(real(zone["leakage"]))
            delta0.append(real(zone["delta0"]))
            thresholds.append(real(zone["pump_threshold"]))
            pump_gains.append(real(zone["pump_gain"]))
            latches.append(boolean(zone["latch"]))

        commands = np.asarray(commands, float)
        states = np.asarray(states, float)
        actual = np.asarray(actual, float)
        phi = np.asarray(phi, float)
        flows = np.asarray(flows, float)
        nominal = np.asarray(nominal, float)
        nominal_zone = np.asarray(nominal_zone, float)
        with np.errstate(invalid="ignore", divide="ignore"):
            flow_normalized = np.divide(flows, nominal_zone, out=np.full_like(flows, np.nan),
                                        where=nominal_zone > 0.0)
            flow_valve_nominal = np.divide(flows, nominal, out=np.full_like(flows, np.nan),
                                           where=nominal > 0.0)

        pump = spec["pump"]
        pump_nominal = real(pump["nominal"])
        pump_request = first_real([pump["request"], pump["input"]])
        pump_input = first_real([pump["input"], pump["request"]])
        pump_state = np.asarray([real(name) for name in pump["state"]], float)
        pump_filter_output = first_real([pump["filter_output"], pump["flow"]])
        pump_flow = first_real([pump["actual"], pump["flow"], pump["filter_output"]])
        with np.errstate(invalid="ignore", divide="ignore"):
            pump_request_normalized = (pump_request / pump_nominal
                                       if pump_nominal > 0.0 else float("nan"))
            pump_flow_normalized = (pump_flow / pump_nominal
                                    if pump_nominal > 0.0 else float("nan"))
        return {
            "valve_command": commands,
            "valve_overwrite_command": np.asarray(overwrite_commands, float),
            "valve_filter_state": states,
            "valve_actual": actual,
            "valve_phi": phi,
            "valve_flow": flows,
            "valve_flow_normalized": flow_normalized,
            "valve_flow_valve_nominal": flow_valve_nominal,
            "valve_latch": np.asarray(latches, bool),
            "valve_nominal_flow": nominal,
            "valve_nominal_zone_flow": nominal_zone,
            "valve_bandwidth": np.asarray(bandwidth, float),
            "valve_rise_time": np.asarray(rise, float),
            "valve_filter_order": np.asarray(order, float),
            "valve_filter_normalized": np.asarray(normalized, bool),
            "valve_R": np.asarray(rangeability, float),
            "valve_leakage": np.asarray(leakage, float),
            "valve_delta0": np.asarray(delta0, float),
            "valve_pump_threshold": np.asarray(thresholds, float),
            "valve_pump_gain": np.asarray(pump_gains, float),
            "pump_request": pump_request,
            "pump_request_normalized": pump_request_normalized,
            "pump_input": pump_input,
            "pump_nominal_flow": pump_nominal,
            "pump_filter_state": pump_state,
            "pump_filter_output": pump_filter_output,
            "pump_flow": pump_flow,
            "pump_flow_normalized": pump_flow_normalized,
            "pump_rise_time": real(pump["rise_time"]),
            "pump_filter_order": real(pump["filter_order"]),
            "pump_filter_normalized": boolean(pump["filter_normalized"], True),
        }

    def _record_official_sample(self, obs, *, control_endpoint):
        """Feed one observed FMU sample to the separate official KPI accumulator."""
        accumulator = getattr(self, "_official_accumulator", None)
        if accumulator is None:
            # Lightweight FMU-free test doubles predate the official KPI
            # binding.  Real BoptestEnv instances always initialize it.
            return
        bindings = getattr(self, "_zone_bindings", None) or zone_bindings(self.spec)
        temperatures = np.asarray(obs["temp"], float).reshape(-1)
        if temperatures.size != len(bindings["zone_ids"]):
            raise ValueError("temperature channel does not match the canonical bench zone binding")
        official_temperatures = {
            signal: float(temperatures[index])
            for signal, index in self._official_temp_indices.items()
        }
        # Do not evaluate the fallback attribute eagerly: lightweight legacy
        # doubles may provide only one of the two mapping attributes.
        if hasattr(self, "_official_active_setpoint_indices"):
            active_indices = self._official_active_setpoint_indices
        else:
            active_indices = getattr(self, "_official_active_zone_indices", {})
        active_setpoints = np.asarray(obs.get("t_set", []), float).reshape(-1)
        if active_setpoints.size <= max(active_indices.values(), default=-1):
            raise ValueError("active setpoint channel does not match the bench specification")
        selected = [active_setpoints[index] for index in active_indices.values()]
        if selected and not np.all(np.isfinite(selected)):
            raise ValueError("active official setpoint measurement is missing or non-finite")
        active = {
            zone: float(active_setpoints[index])
            for zone, index in active_indices.items()
        }
        sample_time = obs["time"] if "time" in obs else self.t
        accumulator.sample(
            float(sample_time),
            official_temperatures,
            active_setpoints=active,
            control_endpoint=bool(control_endpoint),
        )

    def _obs(self):
        bindings = getattr(self, "_zone_bindings", None)
        raw_temps = np.asarray(self._get(self.spec["temp"]), float).reshape(-1) - 273.15
        if bindings is None:
            # Observation-only legacy doubles may omit setpoint metadata.  Real
            # BoptestEnv instances initialize _zone_bindings before _obs(); keep
            # this compatibility path positional rather than inventing a new
            # validation requirement for unrelated KPI unit tests.
            order = np.arange(raw_temps.size, dtype=int)
            controlled_count = len(self.spec.get(
                "t_set", self.spec.get("inputs", {}).get("setpoints", [])
            ))
            bindings = {"controlled_zone_ids": tuple(range(controlled_count))}
        else:
            order = np.asarray(bindings["temp_model_indices"], int)
        if raw_temps.size != order.size:
            raise ValueError("temperature channel does not match the bench zone binding")
        # Canonical model order: controlled zones first, passive rooms last.
        # All per-zone vectors below use this same explicit raw->model order.
        temps = raw_temps[order]

        def canonical_zone_vector(values):
            array = np.asarray(values, float)
            if array.ndim == 1 and array.size == order.size:
                return array[order]
            return values

        def power(name):
            """Read one power signal or sum a list of official KPI signals."""
            if not name:
                return 0.0
            value = self._get(name)
            return float(np.sum(value)) if isinstance(value, np.ndarray) else float(value)

        p_hp = power(self.spec.get("p_hp"))
        p_pump = power(self.spec.get("p_pump"))
        p_cool = power(self.spec.get("p_cool"))
        p_ele = power(self.spec.get("p_ele"))
        if not self.spec.get("p_ele"):
            # Keep the channel useful for older/custom specs that expose only
            # a dedicated cooling signal.
            p_ele += p_cool
        q_energy = power(self.spec.get("q_energy"))
        if self.spec.get("gas_kwh_per_m3"):     # gas flow in m3/s -> W thermal
            q_energy = q_energy * self.spec["gas_kwh_per_m3"] * 3.6e6
        p_heat = power(self.spec.get("p_heat")) if self.spec.get("p_heat") else q_energy
        # source_heat is heat entering the water/source circuit.  It defaults
        # to the legacy KPI input for cases without a dedicated channel;
        # bestest_hydronic exposes the physical heater output separately.
        source_heat = (power(self.spec["source_heat"]) if self.spec.get("source_heat")
                       else q_energy)

        q_heat = (np.asarray(self._get(self.spec["qrad"]), float)
                  if self.spec.get("qrad") else np.zeros(len(temps), float))
        q_heat = np.atleast_1d(q_heat * float(self.spec.get("qrad_scale", 1.0)))
        q_heat = np.asarray(canonical_zone_vector(q_heat), float)
        q_cool = (np.asarray(self._get(self.spec["q_cool"]), float)
                  if self.spec.get("q_cool") else np.zeros_like(q_heat, dtype=float))
        q_cool = np.asarray(canonical_zone_vector(q_cool), float)
        if q_cool.size:
            if q_heat.size == q_cool.size:
                qrad = q_heat - q_cool
            elif q_heat.size == len(temps) and q_cool.size == 1:
                qrad = q_heat - q_cool[0]
            else:
                raise ValueError("cooling heat channels must match the zone heat channels")
        else:
            qrad = q_heat.copy()
        internal = self._internal_gains(len(temps))
        if internal is not None:
            internal = canonical_zone_vector(internal)
        solar = self._solar_gain("solar")
        internal_rad = self._internal_gains(len(temps), "internal_rad")
        internal_con = self._internal_gains(len(temps), "internal_con")
        internal_lat = self._internal_gains(len(temps), "internal_lat")
        internal_rad = None if internal_rad is None else canonical_zone_vector(internal_rad)
        internal_con = None if internal_con is None else canonical_zone_vector(internal_con)
        internal_lat = None if internal_lat is None else canonical_zone_vector(internal_lat)
        solar_rad = self._solar_gain("solar_rad")
        solar_con = self._solar_gain("solar_con")
        split_obs = {}
        if internal_rad is not None or internal_con is not None or internal_lat is not None:
            if internal_rad is None and internal_con is not None:
                internal_rad = internal - internal_con
            elif internal_con is None and internal_rad is not None:
                internal_con = internal - internal_rad
            elif internal_rad is None and internal_con is None:
                internal_rad = np.zeros(len(temps))
                internal_con = internal
            if internal_lat is None:
                internal_lat = np.zeros(len(temps))
            split_obs.update(internal_rad=internal_rad, internal_con=internal_con,
                             internal_lat=internal_lat)
        if solar_rad is not None or solar_con is not None:
            if solar_rad is None:
                solar_rad = solar - solar_con
            if solar_con is None:
                solar_con = solar - solar_rad
            split_obs.update(solar_rad=solar_rad, solar_con=solar_con)
        cool_pi = self.spec.get("pi_cool")
        ventilation = self.spec.get("ventilation")
        if ventilation:
            mass_flow = abs(float(self._get(ventilation["flow"])))
            density = float(self._get(ventilation["density"]))
            qv = mass_flow / density * 3600.0 if density > 0.0 else 0.0
        else:
            qv = 120.0
        water_zone = np.array([])
        water = water_mass = None
        water_topology = self._water_topology()
        if self.spec.get("water_groups"):
            water_zone, water, water_mass = self._water_observation()
            if not water_topology["supported_single_tank"]:
                # Do not expose an average of independent tanks as though it
                # were a storage state.  Raw group diagnostics remain available
                # through _water_observation(), but downstream fitting must not
                # consume this mixed vector.
                water_zone = np.array([])
                water = np.array([])
                water_mass = np.array([])
        obs = {"time": self.t, "temp": temps, "t_out": self._get(self.spec["t_out"]) - 273.15,
                "Qv": qv,
                "solar": solar, "p_hp": p_hp, "p_pump": p_pump, "p_ele": p_ele,
                "p_heat": p_heat, "p_cool": p_cool, "q_energy": q_energy,
                "source_heat": source_heat,
                "q_heat": q_heat, "q_cool": q_cool, "qrad": qrad,
                "internal": internal,
                "t_set": (np.asarray(self._get(self.spec["t_set"]), float).reshape(-1) - 273.15
                          if self.spec.get("t_set")
                          else np.full(len(bindings["controlled_zone_ids"]), np.nan)),
                "t_set_cool": (self._get(self.spec["t_set_cool"]) - 273.15
                               if self.spec.get("t_set_cool") else np.zeros(len(temps))),
                "t_set_cool_raw": (self._get(self.spec["t_set_cool_raw"]) - 273.15
                                   if self.spec.get("t_set_cool_raw") else np.zeros(len(temps))),
                "cooling_mode": (self._get_boolean(cool_pi["switch"]) if cool_pi else False),
                "fan_control": (self._get(cool_pi["fan_output"]) if cool_pi else 0.0),
                "supply_control": (self._get(cool_pi["supply_output"]) - 273.15 if cool_pi else 0.0),
                "t_sup": self._get(self.spec["t_sup"]) - 273.15,
                "water": (water if water is not None else
                          (self._get(self.spec["water_temp"]) - 273.15
                           if self.spec.get("water_temp") else np.array([]))),
                "water_mass": (water_mass if water_mass is not None else
                               (self._get(self.spec["water_mass"])
                                if self.spec.get("water_mass") else np.array([]))),
                "water_zone": water_zone, "water_topology": water_topology}
        obs.update(split_obs)
        if self.spec["inputs"].get("actuator"):
            obs["actuator"] = self._actuator_obs()
        pump_pi = self.spec.get("pump_pi")
        if pump_pi:
            for suffix, path in pump_pi.items():
                value = float(self._get(path))
                if suffix in _PUMP_PI_KELVIN:
                    value -= 273.15
                obs[_PUMP_PI_OBS.get(suffix, "pump_pi_" + suffix)] = value
        fan_dynamics = self.spec.get("fan_dynamics")
        if fan_dynamics:
            nominal = float(self._get(fan_dynamics["nominal"]))
            actual = float(self._get(fan_dynamics["actual"]))
            obs.update({
                "fan_nominal_flow": nominal,
                "fan_rise_time": float(self._get(fan_dynamics["rise_time"])),
                "fan_filter_order": float(self._get(fan_dynamics["order"])),
                "fan_filter_normalized": bool(float(self._get(fan_dynamics["normalized"]))),
                "fan_filter_state": np.asarray(self._get(fan_dynamics["state"]), float),
                "fan_flow": actual / nominal if nominal > 0.0 else 0.0,
                "fan_power": float(self._get(fan_dynamics["power"])),
            })
        obs.update(self._valve_observation())
        return obs

    @staticmethod
    def _sample_obs(obs):
        """Copy the raw FMU sample used by the estimator and diagnostics."""
        keys = ("time", "temp", "Qv", "t_out", "solar", "p_hp", "p_pump", "p_ele", "p_heat", "p_cool",
                "q_energy", "source_heat", "q_heat", "q_cool", "qrad", "internal", "t_set", "t_set_cool", "t_set_cool_raw",
                "cooling_mode", "fan_control", "supply_control", "t_sup", "water", "water_mass", "water_zone", "water_topology", "actuator",
                "internal_rad", "internal_con", "internal_lat", "solar_rad", "solar_con",
                "fan_nominal_flow", "fan_rise_time", "fan_filter_order", "fan_filter_normalized",
                "fan_filter_state", "fan_flow", "fan_power",
                "pump_error", "pump_setpoint", "pump_nominal", "pump_flow_actual", "pump_power") + _VALVE_SAMPLE_KEYS
        keys = tuple(keys) + tuple(k for k in _pump_pi_obs_keys(obs) if k not in keys)
        return {k: (np.array(obs[k], copy=True) if isinstance(obs.get(k), np.ndarray) else obs.get(k))
                for k in keys if k in obs}

    def _interval_observation(self, before, after, dt_s):
        """Trapezoidal interval averages for continuous FMU outputs."""
        out = {"start_time": float(before["time"]), "end_time": float(after["time"]),
               "dt_s": float(dt_s)}
        for key in ("p_hp", "p_pump", "p_ele", "p_heat", "p_cool", "q_energy", "source_heat", "fan_power") \
                + tuple(_pump_pi_obs_keys(before)):
            out[key] = 0.5 * (float(before.get(key, 0.0)) + float(after.get(key, 0.0)))
        for key in ("temp", "qrad", "q_heat", "q_cool"):
            if key in before or key in after:
                out[key] = 0.5 * (np.asarray(before.get(key, 0.0), float)
                                  + np.asarray(after.get(key, 0.0), float))
        # Weather is needed by the estimator as an interval input too.  Keep
        # scalar outputs scalar and vector outputs (internal gains) vector.
        for key in ("Qv", "t_out", "solar", "internal", "internal_rad", "internal_con", "internal_lat",
                    "solar_rad", "solar_con", "t_set_cool_raw", "water", "water_mass", "water_zone", "actuator", "fan_flow") + _VALVE_INTERVAL_KEYS:
            if key in ("water", "water_mass", "water_zone", "actuator") and key not in before and key not in after:
                continue
            b, a = before.get(key, 0.0), after.get(key, 0.0)
            if isinstance(b, np.ndarray) or isinstance(a, np.ndarray):
                out[key] = 0.5 * (np.asarray(b, float) + np.asarray(a, float))
            else:
                out[key] = 0.5 * (float(b) + float(a))
        out["price"] = self.price_average(before["time"], dt_s)
        return out

    def price_at(self, t):
        hour = (t / 3600.0) % 24.0
        prof = getattr(self, "price_profile", None)   # tests bouwen de env via object.__new__
        if prof is not None and len(prof):
            return float(prof[int(hour) % len(prof)])
        if self.peak_hours[0] <= hour < self.peak_hours[1]:
            return self.price_peak
        return self.price_day if 7.0 <= hour < 23.0 else self.price_night

    def price_average(self, t, dt_s):
        """Exact mean price over [t, t+dt_s] on the hourly price grid.

        Both the optimizer and the KPI use this function.  In particular, an
        interval crossing an hour boundary is not assigned the price of its end.
        """
        t, dt_s = float(t), float(dt_s)
        if dt_s <= 0:
            return self.price_at(t)
        remaining = dt_s
        cursor = t
        weighted = 0.0
        while remaining > 1e-9:
            hour_end = (math.floor(cursor / 3600.0) + 1.0) * 3600.0
            part = min(remaining, max(hour_end - cursor, 1e-9))
            weighted += self.price_at(cursor) * part
            cursor += part
            remaining -= part
        return weighted / dt_s

    def _step_cost(self, obs, interval=None, dt_s=None, interval_start=None, schedule_index=None,
                   count_energy=True, count_comfort=True):
        values = obs if interval is None else interval
        dt_s = self.step_s if dt_s is None else float(dt_s)
        dt_h = dt_s / 3600.0
        start = self.t if interval_start is None else float(interval_start)
        cost = 0.0
        if count_energy:
            p = values["p_hp"] + values["p_pump"] + values.get("p_ele", 0.0)
            if interval is None and interval_start is None:
                # Backward-compatible direct calls historically priced at the
                # observation's endpoint.  Real steps use the exact interval average.
                price = self.price_at(start)
            else:
                price = self.price_average(start, dt_s)
            kwh = p * dt_h / 1000.0
            kwh_th = values.get("q_energy", 0.0) * dt_h / 1000.0
            th_price = self.thermal_price if self.thermal_price is not None else price * self.thermal_factor
            cost = kwh * price + kwh_th * th_price
            self._kpi["energy_kwh"] += kwh + kwh_th
            self._kpi["kwh"] += kwh
            self._kpi["cost_eur"] += cost
        kh_under = kh_over = 0.0
        if count_comfort:
            # BOPTEST comfort KPI convention: endpoint temperature over the
            # control interval.  Fine energy substeps must not smooth this KPI.
            t_set = np.asarray(obs["t_set"], float).reshape(-1)
            temp = np.asarray(
                obs["temp"] if interval is None else values.get("temp", obs["temp"]), float
            ).reshape(-1)
            # Uncontrolled rooms have measurements but no thermostat setpoint.
            # Use the explicit canonical controlled-zone indices, never a raw
            # FMU prefix that can select an interleaved passive room.
            bindings = getattr(self, "_zone_bindings", None)
            controlled_indices = (tuple(bindings["controlled_temp_indices"])
                                  if bindings is not None else tuple(range(t_set.size)))
            if len(controlled_indices) != t_set.size:
                raise ValueError("controlled temperature/setpoint binding dimensions differ")
            if controlled_indices and max(controlled_indices) >= temp.size:
                raise ValueError("comfort temperature channel is shorter than the setpoint channel")
            temp_active = temp[list(controlled_indices)]
            if self.comfort_schedule is not None:
                raw_index = (self.n_steps * self.step_s / 900.0 if schedule_index is None
                             else float(schedule_index))
                if schedule_index is not None:
                    if (not np.isfinite(raw_index) or raw_index < 0.0
                            or raw_index > len(self.comfort_schedule) - 1 + 1e-9
                            or abs(raw_index - round(raw_index)) > 1e-6):
                        raise ValueError(f"comfort schedule index {raw_index:g} is outside the recorded grid")
                    i = int(round(raw_index))
                else:
                    # Legacy direct _step_cost calls predate explicit interval
                    # timestamps; keep their established row convention.
                    i = min(int(raw_index), len(self.comfort_schedule) - 1)
                t_sched = np.asarray(self.comfort_schedule[i], float).reshape(-1)
                if t_sched.size == temp_active.size:
                    temp_sched = temp_active
                else:
                    # Legacy full-model schedules use the canonical model
                    # prefix; controlled-only schedules use the explicit
                    # controlled indices above.
                    if temp.size < t_sched.size:
                        raise ValueError("comfort schedule is longer than the temperature channel")
                    temp_sched = temp[:t_sched.size]
            else:
                t_sched = t_set
                temp_sched = temp_active
            under = np.maximum(t_sched - 1.0 - temp_sched, 0.0)
            over = np.maximum(temp_sched - (t_sched + 3.0), 0.0)
            under_a = np.maximum(t_set - 1.0 - temp_active, 0.0)
            over_a = np.maximum(temp_active - (t_set + 3.0), 0.0)
            kh_under, kh_over = under.sum() * dt_h, over.sum() * dt_h
            self._kpi["kh_under"] += kh_under
            self._kpi["kh_over"] += kh_over
            self._kpi["kh_under_active"] += under_a.sum() * dt_h
            self._kpi["kh_over_active"] += over_a.sum() * dt_h
        w_comfort = 0.05  # EUR per Kh, same scale as the price terms for the reward signal
        return cost + w_comfort * (kh_under + kh_over)

    def kpis(self):
        """Return legacy reward KPIs plus separately versioned official KPIs.

        ``kh_under``/``kh_over`` and ``kh_*_active`` retain their historical
        schedule/active meaning and reward weight.  The gate uses the explicit
        ``kh_*_boptest`` fields below; no key silently changes meaning.
        """
        result = dict(self._kpi or {})
        accumulator = getattr(self, "_official_accumulator", None)
        if accumulator is None:
            return result
        official = accumulator.kpis()
        result.update({
            "kh_under_boptest": official["kh_under"],
            "kh_over_boptest": official["kh_over"],
            "kh_under_boptest_trapezoid": official["kh_under_trapezoid"],
            "kh_over_boptest_trapezoid": official["kh_over_trapezoid"],
            "tdis_under": official["tdis_under"],
            "tdis_over": official["tdis_over"],
            "tdis_tot": official["tdis_tot"],
            "kh_under_active_boptest": official["kh_under_active"],
            "kh_over_active_boptest": official["kh_over_active"],
            "kh_under_active_boptest_trapezoid": official["kh_under_active_trapezoid"],
            "kh_over_active_boptest_trapezoid": official["kh_over_active_trapezoid"],
            "comfort_metric_version": "boptest-official-endpoint-v1",
            "comfort_metric": {
                "gate": "official_bands_all_sources_right_endpoint_unnormalised",
                "diagnostic": "fine_grid_trapezoid_source_normalized",
                "sources": official["sources"],
                "signals": official["signals"],
                "source_count": official["source_count"],
                "active_sources": official["active_sources"],
                "setpoints": list(self._official_case.setpoints_paths),
                "kpis_json": self._official_case.kpis_path,
                "setpoint_unit": self._official_case.setpoint_unit,
                "signal_unit": "degC",
                "wrap_year": True,
                "allow_extrapolate": official["allow_extrapolate"],
                "year_start_s": official["year_start_s"],
                "sample_count": official["sample_count"],
            },
            "boptest_contributions": official["contributions"],
            "boptest_active_contributions": official["active_contributions"],
        })
        return result


def record_weather(testcase, start_time, period_s, step_s=900, cache_dir=None, lib_dir=None,
                   integration_step_s=900.0):
    """Record boundary conditions at interval starts, including both endpoints.

    Row ``k`` belongs to the interval starting at ``start_time + k*step_s``.
    The initial row is essential: the old implementation only recorded after a
    step, which shifted every forecast by one model step.
    """
    env = BoptestEnv(testcase, step_s=step_s, cache_dir=cache_dir, lib_dir=lib_dir,
                     integration_step_s=integration_step_s)
    try:
        env.reset(start_time=start_time, period_s=period_s)
        def row(obs):
            # Use the same raw schema for the initial row and every later row;
            # step() adds endpoint/interval diagnostics that are not weather rows.
            return {k: (v.tolist() if hasattr(v, "tolist") else v)
                    for k, v in env._sample_obs(obs).items()}
        rows = [row(env._obs())]
        while True:
            obs, _, terminated, _, _ = env.step(None)
            rows.append(row(obs))
            if terminated:
                break
        return rows
    finally:
        env.close()
