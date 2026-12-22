"""Gymnasium-style environment around a BOPTEST test-case FMU (no Docker needed).

The BOPTEST test cases (ibpsa/project1-boptest) ship as FMI 2.0 co-simulation FMUs that are
committed in the git tags up to v0.6.0. This module downloads the FMU from the tag, extracts
it and drives it with fmpy's co-simulation API, exposing the standard gym interface:

    obs, info = env.reset(start_time=..., period_s=...)
    obs, reward, terminated, truncated, info = env.step(action)

action = {"setpoints": [day_C, night_C], "supply": supply_C, "heat": True} overrides the test
case's own baseline controller (BOPTEST "ove" inputs, temperatures in degC, converted to K for the
FMU). action=None keeps the baseline controller. Weather, internal gains and comfort bands come from
the files bundled in the FMU (bench/boptest_data.py), so no passive scan of the FMU is needed.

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
import tempfile
import urllib.request
import zipfile

import numpy as np

from bench.boptest_data import K0, Resources

BOPTEST_TAG = "v0.6.0"
FMU_URL = ("https://raw.githubusercontent.com/ibpsa/project1-boptest/"
           + BOPTEST_TAG + "/testcases/{testcase}/models/wrapped.fmu")

BOILER_BAND, BOILER_MIN_LOAD = 10.0, 0.11       # K below the requested supply for full load; share of full load
BOILER_STEP = 0.05                              # smallest change of the burner load that is passed on

TESTCASES = {
    # zones      controlled zones; temp/qrad list these first, then the passive rooms
    # comfort    comfort source in kpis.json of every entry of temp
    # qrad       heat from the emitter into the room (W), for identification and the estimator
    # heat_input heat entering the water circuit (W) when that differs from the purchased energy
    # heat_gate  a master thermostat of its own that starts the heat distribution: it follows the
    #            setpoint of the named zone, or drops to ``off`` (degC) when the plan needs no heat.
    #            Without one the room thermostats start the heating themselves
    # boiler     burner signal (part load 0..1) and the pump signal that shows a call for heat: under MPC
    #            the burner modulates on the requested supply temperature, like any modulating boiler
    # Electricity and purchased heat are not listed here: they come from kpis.json.
    "twozone_apartment_hydronic": {
        "year": 2010,
        "floor": True,
        "zones": ["dayZon", "nigZon"],
        "zone_areas": [22.0, 22.0],
        "comfort": ["Day", "Night"],
        "inputs": {"setpoints": ["thermostatDayZon_oveTsetZon", "thermostatNigZon_oveTsetZon"],
                   "supply": "hydronicSystem_oveTHea",
                   # on/off thermostats that start this far below their setpoint and stop as far above it
                   "band": 1.0},
        "temp": ["dayZon_reaTRooAir_y", "nigZon_reaTRooAir_y"],
        "qrad": ["dayZon_reaPowFlooHea_y", "nigZon_reaPowFlooHea_y"],
        "t_sup": "dayZon_reaTsupFloHea_y",
        "t_set": ["thermostatDayZon_oveTsetZon_y", "thermostatNigZon_oveTsetZon_y"],
    },
    "bestest_hydronic_heat_pump": {
        "year": 2018,
        "floor": True,
        "zones": ["zon"],
        "zone_areas": [192.0],
        "comfort": ["1"],
        "inputs": {"setpoints": ["oveTSet"], "supply": None},
        "temp": ["reaTZon_y"],
        "qrad": ["reaQFloHea_y"],
        "t_sup": "reaTSup_y",
        "t_set": ["reaTSetHea_y"],
    },
    "bestest_hydronic": {
        "year": 1995,
        "floor": False,
        "zones": ["zon"],
        "zone_areas": [48.0],
        "comfort": ["1"],
        # setpoint only: the room thermostat modulates the supply temperature; overwriting that
        # (oveTSetSup) switches the thermostat off and the radiator keeps emitting in a warm room
        "inputs": {"setpoints": ["oveTSetHea"], "supply": None},
        "temp": ["reaTRoo_y"],
        "qrad": ["mod.rad.Q_flow"],        # heat port of the radiator: negative = into the room
        "qrad_scale": -1.0,                # (reaQHea_y is the gas input, not the emitter heat)
        "heat_input": "mod.hea.Q_flow",
        "t_sup": "oveTSetSup_y",
        "t_set": ["oveTSetHea_y"],
    },
    "multizone_residential_hydronic": {
        "year": 2005,
        "floor": False,
        "zones": ["bth", "liv", "ro1", "ro2", "ro3"],
        "zone_areas": [6.46, 30.32, 11.16, 9.85, 14.28],
        # the hall has a radiator and a comfort band, but no thermostat
        "passive": [{"id": "hal", "oppervlak_m2": 7.05}],
        "comfort": ["Bth", "Liv", "Ro1", "Ro2", "Ro3", "Hal"],
        "inputs": {"setpoints": ["conHeaBth_oveTSetHea", "conHeaLiv_oveTSetHea", "conHeaRo1_oveTSetHea",
                                 "conHeaRo2_oveTSetHea", "conHeaRo3_oveTSetHea"],
                   "supply": "oveTSetSup",
                   # the living-room thermostat that drives the circulation pump: the same role as the
                   # master thermostat in a HeatMind house. It follows the living-room setpoint.
                   "heat_gate": {"base": "oveTSetPum", "follows": "liv", "off": 5.0},
                   # left alone, the boiler only burns while its own clock schedule asks for heat, whatever
                   # the thermostats say
                   "boiler": {"base": "boi_oveBoi", "pump": "oveEmiPum_y"}},
        "temp": ["conHeaBth_reaTZon_y", "conHeaLiv_reaTZon_y", "conHeaRo1_reaTZon_y",
                 "conHeaRo2_reaTZon_y", "conHeaRo3_reaTZon_y", "reaTHal_y"],
        "qrad": ["reaHeaBth_y", "reaHeaLiv_y", "reaHeaRo1_y", "reaHeaRo2_y", "reaHeaRo3_y", "reaHeaHal_y"],
        "heat_input": "mod.boi.chaudiere.QWat_flow",
        "t_sup": "reaTSup_y",
        "t_set": ["conHeaBth_oveTSetHea_y", "conHeaLiv_oveTSetHea_y", "conHeaRo1_oveTSetHea_y",
                  "conHeaRo2_oveTSetHea_y", "conHeaRo3_oveTSetHea_y"],
    },
    "bestest_air": {
        "year": 1995,
        "floor": False,                    # fan-coil air heating: emitter heat straight into the air
        "zones": ["zon"],
        "zone_areas": [48.0],
        "comfort": ["1"],
        # setpoint-only actuation: the FCU coil tracks the zone setpoint; overriding the
        # hot-water supply temperature (fcu_oveTSup) makes the coil dump heat uncontrolled
        "inputs": {"setpoints": ["con_oveTSetHea"], "supply": None},
        "temp": ["zon_reaTRooAir_y"],
        "qrad": ["mod.fcu.powHeaThe.y"],
        "q_cool": ["mod.fcu.powCooThe.y"], # the fan also moves heat out of a warm room
        "t_sup": "fcu_oveTSup_y",
        "t_set": ["con_oveTSetHea_y"],
    },
}

# observation channels that are averaged over a control step
_MEAN_KEYS = ("temp", "qrad", "p_ele", "q_energy", "heat_input", "t_sup")

# K above its setpoint for the radiator valve in the room with the master thermostat: open, so that one of the two
# regulates that room. At the same setpoint the valve closes, and the pump runs at full speed against it.
VALVE_OPEN = 1.0
OFF_C = 5.0         # setpoint of an on/off thermostat that has to stay off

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
    """Download (once) and extract the test-case FMU; returns the unzip directory.

    Both happen under a temporary name, so that a process running at the same time, or the next one after
    an interrupted download, never finds half a test case."""
    cache_dir = cache_dir or os.environ.get("MOPRECONT_BOPTEST_CACHE", DEFAULT_CACHE)
    unzipdir = os.path.join(cache_dir, testcase)
    if os.path.isdir(os.path.join(unzipdir, "binaries")):
        return unzipdir
    os.makedirs(cache_dir, exist_ok=True)
    fmu_path = os.path.join(cache_dir, testcase + ".fmu")
    with tempfile.TemporaryDirectory(prefix=testcase + ".", dir=cache_dir) as tmp:
        if not os.path.exists(fmu_path):
            part = os.path.join(tmp, "download")
            urllib.request.urlretrieve(FMU_URL.format(testcase=testcase), part)
            os.replace(part, fmu_path)
        ready = os.path.join(tmp, "case")
        with zipfile.ZipFile(fmu_path) as z:
            z.extractall(ready)
        try:
            os.rename(ready, unzipdir)
        except OSError:                         # there is a folder already: another process was first, or
            if not os.path.isdir(os.path.join(unzipdir, "binaries")):       # an older version was interrupted
                os.rename(unzipdir, os.path.join(tmp, "incomplete"))
                os.rename(ready, unzipdir)
    return unzipdir


class BoptestEnv:
    """Gymnasium-style step interface over one BOPTEST test case.

    action: None (baseline controller) or {"setpoints": [...], "supply": degC, "heat": bool}; a setpoint of
    None leaves that thermostat to its own programme.
    ``heat`` drives the case's own on/off handle for heat distribution (heat_gate) when it has one.

    Measuring rules, equal for the baseline and the MPC:
      * powers and cost are integrated over the whole control step on a 60 s grid (a boiler pulse
        between two control steps counts), each part at the price of its own hour;
      * comfort follows BOPTEST: every comfort source in kpis.json, passive rooms included, against
        the occupancy band LowerSetp/UpperSetp of the case itself, at the end of each control step.

    reward: -(energy cost + 0.05 EUR per comfort Kh) of the step.
    """

    def __init__(self, testcase="twozone_apartment_hydronic", step_s=900,
                 price_day=0.30, price_night=0.15, price_peak=0.60, peak_hours=(17, 20),
                 thermal_price=None, thermal_factor=0.5, cache_dir=None, lib_dir=None,
                 price_profile=None, integration_s=60.0):
        self._fmpy = __import__("fmpy")  # optional dependency (extra "bench")
        self.spec = TESTCASES[testcase]
        self.testcase = testcase
        self.step_s = float(step_s)
        self.integration_s = float(integration_s)
        self.price_day, self.price_night, self.price_peak = price_day, price_night, price_peak
        self.peak_hours = peak_hours
        # optional 24 h price profile (EUR/kWh) from bench/scenarios.py; overrides the rule above
        self.price_profile = None if price_profile is None else np.asarray(price_profile, float)
        # thermal energy (gas/boiler) follows the same time-varying price signal as electricity,
        # scaled by thermal_factor (gas is cheaper per kWh than electricity)
        self.thermal_price = thermal_price   # None -> price * thermal_factor
        self.thermal_factor = float(thermal_factor)
        _preload_libs(lib_dir or os.environ.get("MOPRECONT_BOPTEST_LIBDIR"))
        self.unzipdir = ensure_fmu(testcase, cache_dir)
        self.res = Resources(self.unzipdir)
        self.comfort_index = {self.spec["temp"].index(sig): zone
                              for zone, sigs in self.res.comfort.items() for sig in sigs}
        self.md = self._fmpy.read_model_description(
            os.path.join(self.unzipdir, "modelDescription.xml"), validate=False)
        self.vr = {v.name: v.valueReference for v in self.md.modelVariables}
        self.fmu = None
        self.t = None
        self.n_steps = 0
        self._kpi = None

    # -- gym API ---------------------------------------------------------
    def reset(self, start_time=0.0, period_s=7 * 86400.0):
        self.close()
        self.fmu = self._fmpy.instantiate_fmu(self.unzipdir, self.md, fmi_type="CoSimulation")
        self.fmu.setupExperiment(tolerance=0.0, startTime=float(start_time), stopTime=float(start_time + period_s))
        self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()
        self.t = float(start_time)
        self.end = float(start_time + period_s)
        self._written = {}                  # overwrite -> last value
        self._supply = None                 # supply temperature the boiler has to make under MPC
        self.n_steps = 0
        self._kpi = dict.fromkeys(("energy_kwh", "cost_eur", "kh_under", "kh_over", "kwh"), 0.0)
        return self._obs(), {}

    def step(self, action=None):
        """Hold ``action`` for one control step. The observation carries the end-of-step values;
        ``obs["mean"]`` the averages over the step and ``obs["fine"]`` those per 15 minutes."""
        if self.t >= self.end:
            return self._obs(), 0.0, True, False, {"kpi": self.kpis()}
        if action is not None:
            self._apply(action)
        t0, t1 = self.t, min(self.t + self.step_s, self.end)
        before, fine, cost = self._obs(), [], 0.0
        while self.t < t1 - 1e-9:
            quarter, w = {}, 0.0
            q1 = min(self.t + 900.0, t1)
            while self.t < q1 - 1e-9:
                dt = min(self.integration_s, q1 - self.t)
                if self._supply is not None:
                    self._modulate(before["t_sup"])
                self.fmu.doStep(currentCommunicationPoint=self.t, communicationStepSize=dt)
                self.t += dt
                after = self._obs()
                part = {k: 0.5 * (np.asarray(before[k]) + np.asarray(after[k])) for k in _MEAN_KEYS}
                cost += self._add_energy(float(part["p_ele"]), float(part["q_energy"]), self.t - dt, dt)
                for k, v in part.items():
                    quarter[k] = quarter.get(k, 0.0) + v * dt
                w += dt
                before = after
            fine.append({**{k: v / w for k, v in quarter.items()}, "temp_end": before["temp"], "dt": w})
        obs = before
        total = sum(q["dt"] for q in fine)
        obs["fine"] = fine
        obs["mean"] = {k: sum(q[k] * q["dt"] for q in fine) / total for k in _MEAN_KEYS}
        obs["price"] = self.price_mean(t0, total)
        kh = self._add_comfort(obs["temp"], self.t, total)
        self.n_steps += 1
        return obs, -(cost + 0.05 * kh), self.t >= self.end, False, {"kpi": self.kpis()}

    def close(self):
        if self.fmu is not None:
            try:
                self.fmu.terminate()
                self.fmu.freeInstance()
            except Exception:
                pass
            self.fmu = None

    # -- internals -------------------------------------------------------
    def _overwrite(self, base, value):
        """Set one overwrite input. Every write restarts the solver of the simulator, so repeating the
        value it already has is skipped."""
        if self._written.get(base) != float(value):
            self.fmu.setReal([self.vr[base + "_activate"], self.vr[base + "_u"]], [1.0, float(value)])
            self._written[base] = float(value)

    def _release(self, base):
        """Give one overwrite input back to the test case's own control."""
        if self._written.pop(base, None) is not None:
            self.fmu.setReal([self.vr[base + "_activate"]], [0.0])

    def _modulate(self, t_sup):
        """Burner load for the next integration step: proportional to the supply temperature error, never
        below the minimum load of the boiler, and off without circulation."""
        boiler = self.spec["inputs"]["boiler"]
        load = min((self._supply - t_sup) / BOILER_BAND, 1.0)
        running = float(self._get([boiler["pump"]])[0]) > 0.01
        load = max(load, BOILER_MIN_LOAD) if running and load > 0.0 else 0.0
        # follow in small steps: a new value every minute makes the simulator twice as slow for nothing
        last = self._written.get(boiler["base"])
        if last is None or (load == 0.0) != (last == 0.0) or abs(load - last) >= BOILER_STEP:
            self._overwrite(boiler["base"], load)

    def _apply(self, action):
        inputs = self.spec["inputs"]
        if len(action["setpoints"]) != len(inputs["setpoints"]):
            raise ValueError("action needs one setpoint per controlled zone")
        gate, band = inputs.get("heat_gate"), inputs.get("band")
        temp = self._get(self.spec["temp"]) - K0 if band else None
        for z, (zone, base, sp) in enumerate(zip(self.spec["zones"], inputs["setpoints"], action["setpoints"])):
            if band and sp is not None:
                # the room heats while it is below the setpoint that was asked, and stops there: shifted by its
                # own band the thermostat does just that. Left alone it goes on for another kelvin or two,
                # with cool water all night, and heating cannot be switched off at all
                sp = OFF_C if action.get("heat") is False else sp + (band if temp[z] < sp else -band - 0.05)
            if gate and zone == gate["follows"] and action.get("heat"):
                sp = sp + VALVE_OPEN
            if sp is None:
                self._release(base)
            else:
                self._overwrite(base, sp + K0)
        if inputs["supply"] and action.get("supply") is not None:
            self._overwrite(inputs["supply"], action["supply"] + K0)
            if inputs.get("boiler"):
                self._supply = float(action["supply"])
        if gate and action.get("heat") is not None:
            on = action["setpoints"][self.spec["zones"].index(gate["follows"])]
            self._overwrite(gate["base"], (on if action["heat"] else gate["off"]) + K0)

    def _get(self, names):
        return np.array(self.fmu.getReal([self.vr[n] for n in names]), float)

    def _obs(self):
        spec = self.spec
        q_energy = float(self._get(self.res.heat).sum()) if self.res.heat else 0.0
        qrad = self._get(spec["qrad"]) * spec.get("qrad_scale", 1.0)
        if spec.get("q_cool"):
            qrad = qrad - self._get(spec["q_cool"])
        return {"time": self.t, "temp": self._get(spec["temp"]) - K0,
                "p_ele": float(self._get(self.res.electric).sum()), "q_energy": q_energy, "qrad": qrad,
                "heat_input": float(self._get([spec["heat_input"]])[0]) if spec.get("heat_input") else q_energy,
                "t_set": self._get(spec["t_set"]) - K0, "t_sup": float(self._get([spec["t_sup"]])[0]) - K0}

    def price_at(self, t):
        hour = (t / 3600.0) % 24.0
        prof = getattr(self, "price_profile", None)   # tests build the env via object.__new__
        if prof is not None and len(prof):
            return float(prof[int(hour) % len(prof)])
        if self.peak_hours[0] <= hour < self.peak_hours[1]:
            return self.price_peak
        return self.price_day if 7.0 <= hour < 23.0 else self.price_night

    def price_mean(self, t, dt):
        """Exact mean price over [t, t+dt]; prices change on the hour."""
        cuts = [t] + [h * 3600.0 for h in range(int(t // 3600.0) + 1, int(np.ceil((t + dt) / 3600.0)))] + [t + dt]
        return sum(self.price_at(a) * (b - a) for a, b in zip(cuts, cuts[1:])) / dt

    def heat_price(self, price):
        return self.thermal_price if self.thermal_price is not None else price * self.thermal_factor

    def _add_energy(self, p_ele, q_energy, t, dt):
        price = self.price_mean(t, dt)
        kwh, kwh_th = p_ele * dt / 3.6e6, q_energy * dt / 3.6e6
        cost = kwh * price + kwh_th * self.heat_price(price)
        self._kpi["energy_kwh"] += kwh + kwh_th
        self._kpi["kwh"] += kwh
        self._kpi["cost_eur"] += cost
        return cost

    def _add_comfort(self, temp, t, dt):
        under = sum(max(float(self.res.lower(z, t)) - temp[i], 0.0) for i, z in self.comfort_index.items())
        over = sum(max(temp[i] - float(self.res.upper(z, t)), 0.0) for i, z in self.comfort_index.items())
        self._kpi["kh_under"] += float(under) * dt / 3600.0
        self._kpi["kh_over"] += float(over) * dt / 3600.0
        return (under + over) * dt / 3600.0

    def kpis(self):
        return dict(self._kpi)
