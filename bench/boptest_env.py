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
import os
import shutil
import urllib.request
import zipfile

import numpy as np

BOPTEST_TAG = "v0.6.0"
FMU_URL = ("https://raw.githubusercontent.com/ibpsa/project1-boptest/"
           + BOPTEST_TAG + "/testcases/{testcase}/models/wrapped.fmu")

TESTCASES = {
    "twozone_apartment_hydronic": {
        "year": 2010,
        "floor": True,
        "zones": ["dayZon", "nigZon"],
        "inputs": {"setpoints": ["thermostatDayZon_oveTsetZon", "thermostatNigZon_oveTsetZon"],
                   "supply": "hydronicSystem_oveTHea"},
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
        "zones": ["zon"],
        "inputs": {"setpoints": ["oveTSet"], "supply": None},
        "temp": ["reaTZon_y"],
        "qrad": [],
        "p_hp": "reaPHeaPum_y",
        "p_pump": None,
        "t_sup": "reaTSup_y",
        "t_out": "weaSta_reaWeaTDryBul_y",
        "solar": "weaSta_reaWeaHGloHor_y",
        "internal": [],
        "t_set": ["reaTSetHea_y"],
    },
    "bestest_hydronic": {
        "year": 1995,
        "floor": False,
        "zones": ["zon"],
        "inputs": {"setpoints": ["oveTSetHea"], "supply": "oveTSetSup"},
        "temp": ["reaTRoo_y"],
        "qrad": ["reaQHea_y"],
        "p_hp": None,
        "p_pump": "reaPPum_y",
        "q_energy": "reaQHea_y",          # gas-boiler case: thermal kWh count as energy
        "thermal_plan": True,             # MPC plans on the gas price per delivered kWh
        # issue #55: light building — the gas-price terminal value over-values stored heat
        # (it leaks away before use), so scale it by the measured cooldown tau below this
        # threshold. Without the scale the plan preheats and delta_cost goes negative.
        "term_scale_tau_h": 24.0,
        "t_sup": "oveTSetSup_y",
        "t_out": "weaSta_reaWeaTDryBul_y",
        "solar": "weaSta_reaWeaHGloHor_y",
        "internal": [],
        "t_set": ["oveTSetHea_y"],
    },
    "multizone_residential_hydronic": {
        "year": 2005,
        "floor": False,
        "zones": ["bth", "liv", "ro1", "ro2", "ro3"],
        "inputs": {"setpoints": ["conHeaBth_oveTSetHea", "conHeaLiv_oveTSetHea", "conHeaRo1_oveTSetHea",
                                 "conHeaRo2_oveTSetHea", "conHeaRo3_oveTSetHea"],
                   "supply": "oveTSetSup"},
        "temp": ["conHeaBth_reaTZon_y", "conHeaLiv_reaTZon_y", "conHeaRo1_reaTZon_y",
                 "conHeaRo2_reaTZon_y", "conHeaRo3_reaTZon_y"],
        "qrad": [],                        # no per-zone heat output: fit not possible, use priors
        "p_hp": None,
        "p_pump": "boi_reaPpum_y",
        "q_energy": "boi_reaGasBoi_y",     # boiler gas use, already thermal W
        "thermal_plan": True,              # MPC plans on the gas price per delivered kWh
        "t_sup": "reaTSup_y",
        "t_out": "weatherStation_reaWeaTDryBul_y",
        "solar": "weatherStation_reaWeaHGloHor_y",
        "internal": [],
        "t_set": ["conHeaBth_oveTSetHea_y", "conHeaLiv_oveTSetHea_y", "conHeaRo1_oveTSetHea_y",
                  "conHeaRo2_oveTSetHea_y", "conHeaRo3_oveTSetHea_y"],
    },
    "bestest_air": {
        "year": 1995,
        "floor": False,                    # fan-coil air heating: emitter heat straight into the air
        "zones": ["zon"],
        # setpoint-only actuation: the FCU coil tracks the zone setpoint; overriding the
        # hot-water supply temperature (fcu_oveTSup) makes the coil dump heat uncontrolled
        "inputs": {"setpoints": ["con_oveTSetHea"], "supply": None},
        "temp": ["zon_reaTRooAir_y"],
        "qrad": ["fcu_reaPHea_y"],
        "p_hp": None,
        "p_pump": "fcu_reaPFan_y",
        "q_energy": "fcu_reaPHea_y",       # thermal W delivered by the coil
        "thermal_plan": True,
        "t_sup": "fcu_oveTSup_y",
        "t_out": "zon_weaSta_reaWeaTDryBul_y",
        "solar": "zon_weaSta_reaWeaHGloHor_y",
        "internal": ["zon_reaPLig_y", "zon_reaPPlu_y"],
        "t_set": ["con_oveTSetHea_y"],
    },
}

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


class BoptestEnv:
    """Gymnasium-style step interface over one BOPTEST test case.

    action: None (baseline controller) or {"setpoints": [...], "supply": float} in degC.
    reward: -(energy cost + comfort penalty) of the step, in EUR with weights from the price
    profile and comfort band (lower/upper in degC, default 20/24 like the BOPTEST KPIs).
    """

    def __init__(self, testcase="twozone_apartment_hydronic", step_s=900, comfort=(20.0, 24.0),
                 price_day=0.30, price_night=0.15, price_peak=0.60, peak_hours=(17, 20),
                 thermal_price=None, thermal_factor=0.5, cache_dir=None, lib_dir=None,
                 price_profile=None):
        fmpy = __import__("fmpy")  # optional dependency (extra "bench")
        self.spec = TESTCASES[testcase]
        self.testcase = testcase
        self.step_s = float(step_s)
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
        self.md = fmpy.read_model_description(os.path.join(unzipdir, "modelDescription.xml"), validate=False)
        self.vr = {v.name: v.valueReference for v in self.md.modelVariables}
        self.fmu = fmpy.instantiate_fmu(unzipdir, self.md, fmi_type="CoSimulation")
        self.t = None
        self.n_steps = 0
        self._kpi = None

    # -- gym API ---------------------------------------------------------
    def reset(self, start_time=0.0, period_s=7 * 86400.0):
        if self.fmu is not None:
            try:
                self.fmu.terminate()
                self.fmu.freeInstance()
            except Exception:
                pass
        fmpy = __import__("fmpy")
        unzipdir = ensure_fmu(self.testcase)
        self.fmu = fmpy.instantiate_fmu(unzipdir, self.md, fmi_type="CoSimulation")
        self.fmu.setupExperiment(tolerance=0.0, startTime=float(start_time), stopTime=float(start_time + period_s))
        self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()
        self.t = float(start_time)
        self.end = float(start_time + period_s)
        self.n_steps = 0
        self._kpi = {"energy_kwh": 0.0, "cost_eur": 0.0, "kh_under": 0.0, "kh_over": 0.0, "kwh": 0.0,
                     "kh_under_active": 0.0, "kh_over_active": 0.0}
        return self._obs(), {}

    def step(self, action=None):
        if self.t >= self.end:
            return self._obs(), 0.0, True, False, {"kpi": dict(self._kpi)}
        if action is not None:
            for key, base in zip(self.spec["zones"], self.spec["inputs"]["setpoints"]):
                sp = action["setpoints"][self.spec["zones"].index(key)]
                self.fmu.setReal([self.vr[base + "_activate"]], [1.0])
                self.fmu.setReal([self.vr[base + "_u"]], [float(sp) + 273.15])
            if self.spec["inputs"]["supply"] and action.get("supply") is not None:
                self.fmu.setReal([self.vr[self.spec["inputs"]["supply"] + "_activate"]], [1.0])
                self.fmu.setReal([self.vr[self.spec["inputs"]["supply"] + "_u"]], [float(action["supply"]) + 273.15])
        self.fmu.doStep(currentCommunicationPoint=self.t, communicationStepSize=self.step_s)
        self.t += self.step_s
        self.n_steps += 1
        obs = self._obs()
        reward = -self._step_cost(obs)
        terminated = self.t >= self.end
        return obs, reward, terminated, False, {"kpi": dict(self._kpi)}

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

    def _obs(self):
        temps = self._get(self.spec["temp"]) - 273.15
        p_hp = self._get(self.spec["p_hp"]) if self.spec["p_hp"] else 0.0
        p_pump = self._get(self.spec["p_pump"]) if self.spec["p_pump"] else 0.0
        p_ele = self._get(self.spec["p_ele"]) if self.spec.get("p_ele") else 0.0
        q_energy = self._get(self.spec["q_energy"]) if self.spec.get("q_energy") else 0.0
        if self.spec.get("gas_kwh_per_m3"):     # gas flow in m3/s -> W thermal
            q_energy = q_energy * self.spec["gas_kwh_per_m3"] * 3.6e6
        return {"time": self.t, "temp": temps, "t_out": self._get(self.spec["t_out"]) - 273.15,
                "solar": self._get(self.spec["solar"]), "p_hp": p_hp, "p_pump": p_pump, "p_ele": p_ele,
                "q_energy": q_energy,
                "qrad": (self._get(self.spec["qrad"]) if self.spec["qrad"] else np.zeros(len(temps))),
                "internal": (self._get(self.spec["internal"]).reshape(len(temps), -1).sum(axis=1)
                             if self.spec["internal"] else np.zeros(len(temps))),
                "t_set": self._get(self.spec["t_set"]) - 273.15,
                "t_sup": self._get(self.spec["t_sup"]) - 273.15}

    def price_at(self, t):
        hour = (t / 3600.0) % 24.0
        prof = getattr(self, "price_profile", None)   # tests bouwen de env via object.__new__
        if prof is not None and len(prof):
            return float(prof[int(hour) % len(prof)])
        if self.peak_hours[0] <= hour < self.peak_hours[1]:
            return self.price_peak
        return self.price_day if 7.0 <= hour < 23.0 else self.price_night

    def _step_cost(self, obs):
        dt_h = self.step_s / 3600.0
        p = obs["p_hp"] + obs["p_pump"] + obs.get("p_ele", 0.0)
        price = self.price_at(self.t)
        kwh = p * dt_h / 1000.0
        kwh_th = obs.get("q_energy", 0.0) * dt_h / 1000.0
        th_price = self.thermal_price if self.thermal_price is not None else price * self.thermal_factor
        cost = kwh * price + kwh_th * th_price
        # comfort vs the baseline SCHEDULE setpoint (BOPTEST KPI convention) when a schedule is
        # attached, else vs the active setpoint; the active-setpoint variant is kept as secondary
        t_set = np.asarray(obs["t_set"], float)
        if self.comfort_schedule is not None:
            i = min(int(self.n_steps * self.step_s / 900.0), len(self.comfort_schedule) - 1)
            t_sched = np.asarray(self.comfort_schedule[i], float)
        else:
            t_sched = t_set
        under = np.maximum(t_sched - 1.0 - obs["temp"], 0.0)
        over = np.maximum(obs["temp"] - (t_sched + 3.0), 0.0)
        under_a = np.maximum(t_set - 1.0 - obs["temp"], 0.0)
        over_a = np.maximum(obs["temp"] - (t_set + 3.0), 0.0)
        kh_under, kh_over = under.sum() * dt_h, over.sum() * dt_h
        w_comfort = 0.05  # EUR per Kh, same scale as the price terms for the reward signal
        self._kpi["energy_kwh"] += kwh + kwh_th
        self._kpi["kwh"] += kwh
        self._kpi["cost_eur"] += cost
        self._kpi["kh_under"] += kh_under
        self._kpi["kh_over"] += kh_over
        self._kpi["kh_under_active"] += under_a.sum() * dt_h
        self._kpi["kh_over_active"] += over_a.sum() * dt_h
        return cost + w_comfort * (kh_under + kh_over)

    def kpis(self):
        return dict(self._kpi)


def record_weather(testcase, start_time, period_s, step_s=900, cache_dir=None, lib_dir=None):
    """Run a passive instance and record the boundary conditions (perfect-forecast stand-in)."""
    env = BoptestEnv(testcase, step_s=step_s, cache_dir=cache_dir, lib_dir=lib_dir)
    try:
        env.reset(start_time=start_time, period_s=period_s)
        rows = []
        while True:
            obs, _, terminated, _, _ = env.step(None)
            rows.append({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in obs.items()})
            if terminated:
                break
        return rows
    finally:
        env.close()
