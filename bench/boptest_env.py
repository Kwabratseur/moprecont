"""Gymnasium-style environment around a BOPTEST test-case FMU (no Docker needed).

The BOPTEST test cases (ibpsa/project1-boptest) ship as FMI 2.0 co-simulation FMUs that are
committed in its git tags. This module downloads the FMU from the tag, extracts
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

multizone_office_complex_air runs EnergyPlus inside the simulation and needs BOPTEST's ``spawn`` program:
ensure_spawn() downloads it once when it is not on PATH. Not in TESTCASES: the classic testcase1/2/3 have neither weather outputs nor setpoints to
overwrite, only actuators.
"""
import contextlib
import ctypes
import hashlib
import multiprocessing
import os
import platform
import shutil
import signal
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile

import numpy as np

from bench.boptest_data import K0, PRICES, Resources
from bench.fetch import patiently

BOPTEST_TAG = "v0.9.0"
FMU_URL = ("https://raw.githubusercontent.com/ibpsa/project1-boptest/"
           + BOPTEST_TAG + "/testcases/{testcase}/models/wrapped.fmu")

# What BOPTEST itself passes to the simulator. A tolerance of zero is not "as accurate as possible": the
# equation solver of multizone_office_simple_air then never converges and its first step fails.
TOLERANCE = 1e-4
AIR_J_M3K = 1.2 * 1006.0                        # heat capacity of air
WARMUP_S = 7 * 86400.0                          # own control before an official test period starts
# the program BOPTEST installs for EnergyPlus (service/worker/Dockerfile); its bin folder goes on PATH
SPAWN_NAME = "Spawn-light-0.4.3-7048a72798-Linux"
SPAWN_URL = f"https://spawn.s3.amazonaws.com/builds/{SPAWN_NAME}.tar.gz"
SPAWN_SHA256 = "d1ed7728ac9b0c832a82a9f95be72c3a1801b76adde609f0714cd464cac7ba5f"

_SIDES = ("Cor", "Sou", "Eas", "Nor", "Wes")

TESTCASES = {
    # zones      controlled zones; temp/qrad list these first, then the passive rooms
    # comfort    comfort source in kpis.json of every entry of temp
    # qrad       heat from the emitter into the room (W), for identification and the estimator
    # air        for heating with air, instead of qrad: supply flow (m3/s) and temperature per room
    # heat_input heat entering the water circuit (W) when that differs from the purchased energy
    # heat_gate  a master thermostat of its own that starts the heat distribution: it follows the
    #            setpoint of the named zone, or drops to ``off`` (degC) when the plan needs no heat.
    #            Without one the room thermostats start the heating themselves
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
                   # the living-room thermostat that starts the boiler and the pump: the same role as the
                   # master thermostat in a HeatMind house. It follows the living-room setpoint.
                   "heat_gate": {"base": "oveTSetPumBoi", "follows": "liv", "off": 5.0}},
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
    # the offices: ventilation, CO2 and cooling stay with the building's own controls, only the heating
    # setpoints (and the water temperature of the radiators) are planned
    "singlezone_commercial_hydronic": {
        "year": 2015,
        "floor": False,
        "zones": ["zon"],
        "zone_areas": [8500.0],
        "comfort": ["1"],
        "inputs": {"setpoints": ["oveTZonSet"], "supply": "dh_oveTSupSetHea"},
        "temp": ["reaTZon_y"],
        "qrad": ["mod.rad.Q_flow"],
        "qrad_scale": -1.0,
        "t_sup": "dh_reaTSupHyd_y",
        "t_set": ["oveTZonSet_y"],
    },
    "multizone_office_simple_hydronic": {
        "year": 2015,
        "floor": False,                    # fan coils
        "zones": ["nZ", "sZ"],
        "zone_areas": [2500.0, 2500.0],
        "comfort": ["nZ", "sZ"],
        "inputs": {"setpoints": ["bms_oveTZonSetMinNz", "bms_oveTZonSetMinSz"], "supply": None},
        "temp": ["structure_reaTZonNz_y", "structure_reaTZonSz_y"],
        "qrad": ["mod.heating_cooling.fanCoilUnit[1].QHea", "mod.heating_cooling.fanCoilUnit[2].QHea"],
        "q_cool": ["mod.heating_cooling.fanCoilUnit[1].QCoo", "mod.heating_cooling.fanCoilUnit[2].QCoo"],
        "t_sup": "heating_cooling_reaTSupEmiHeaNz_y",
        "t_set": ["bms_oveTZonSetMinNz_y", "bms_oveTZonSetMinSz_y"],
    },
    "multizone_office_simple_air": {
        "year": 2004,
        "floor": False,                    # heated and ventilated with air, reheat per zone
        "zones": ["cor", "sou", "eas", "nor", "wes"],
        "zone_areas": [984.672, 207.58, 131.416, 207.58, 131.416],
        "comfort": ["cor", "sou", "eas", "nor", "wes"],
        "inputs": {"setpoints": [f"hvac_oveZonSup{z}_TZonHeaSet" for z in ("Cor", "Sou", "Eas", "Nor", "Wes")],
                   "supply": None},
        "temp": [f"hvac_reaZon{z}_TZon_y" for z in ("Cor", "Sou", "Eas", "Nor", "Wes")],
        "air": [(f"hvac_reaZon{z}_V_flow_y", f"hvac_reaZon{z}_TSup_y") for z in ("Cor", "Sou", "Eas", "Nor", "Wes")],
        "t_sup": "heaPum_reaTSup_y",
        "t_set": [f"hvac_oveZonSup{z}_TZonHeaSet_y" for z in ("Cor", "Sou", "Eas", "Nor", "Wes")],
    },
    "multizone_office_complex_air": {
        "year": 2017,
        "floor": False,                    # heated and ventilated with air, reheat per zone
        "zones": [f"{f}_{z}" for f in ("bot", "mid", "top") for z in ("cor", "sou", "eas", "nor", "wes")],
        # one simulated floor stands for the ten in the middle; its air flows are those of all ten together
        "zone_areas": [n * a for n in (1.0, 10.0, 1.0) for a in (2532.32, 313.42, 201.98, 313.42, 201.98)],
        "comfort": [f"{f}_floor_{z}" for f in ("bot", "mid", "top") for z in ("cor", "sou", "eas", "nor", "wes")],
        "inputs": {"setpoints": [f"floor{f}_oveZon{z}_TZonHeaSet" for f in (1, 2, 3) for z in _SIDES], "supply": None},
        "temp": [f"floor{f}_reaZon{z}_TZon_y" for f in (1, 2, 3) for z in _SIDES],
        "air": [(f"floor{f}_reaZon{z}_V_flow_y", f"floor{f}_reaZon{z}_TSup_y") for f in (1, 2, 3) for z in _SIDES],
        "t_sup": "reaHotWatSys_THWSup_y",
        "t_set": [f"floor{f}_oveZon{z}_TZonHeaSet_y" for f in (1, 2, 3) for z in _SIDES],
        "spawn": True,                     # EnergyPlus inside
    },
}

# what is added up during a run; kpis() derives the official scores from it
KPIS = ("energy_kwh", "cost_eur", "kh_under", "kh_over", "kwh", "co2_ppmh", "peak_ele_w", "peak_heat_w",
        "solver_restarts")
# observation channels that are averaged over a control step
_MEAN_KEYS = ("temp", "qrad", "p_ele", "q_energy", "heat_input", "t_sup")

# K above its setpoint for the radiator valve in the room with the master thermostat: open, so that one of the two
# regulates that room. At the same setpoint the valve closes, and the pump runs at full speed against it.
VALVE_OPEN = 1.0
OFF_C = 5.0         # setpoint of an on/off thermostat that has to stay off

DEFAULT_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "moprecont-boptest")


LINUX_ONLY = "BOPTEST buildings are compiled for Linux on x86-64 only; everything else works on this computer"


def runs_here():
    return sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64")


def _preload_libs(lib_dir):
    """Preload shared libraries (e.g. libgfortran.so.4) with RTLD_GLOBAL so the FMU finds them."""
    if not lib_dir or not os.path.isdir(lib_dir):
        return
    left = [f for f in sorted(os.listdir(lib_dir)) if f.endswith(".so") or ".so." in f]
    for _ in range(2):                              # again for a library that needs a later one
        for f in list(left):
            try:
                ctypes.CDLL(os.path.join(lib_dir, f), mode=ctypes.RTLD_GLOBAL)
                left.remove(f)
            except OSError:
                pass


def _download(url, target, what):
    """Fetch one file; a failure says what could not be fetched, from where, and that the test can run again."""
    try:
        patiently(lambda: urllib.request.urlretrieve(url, target))
    except OSError as err:                                  # URLError, HTTPError, a time-out, a broken connection
        raise RuntimeError(f"could not download {what} from {urllib.parse.urlsplit(url).hostname}: "
                           f"{getattr(err, 'reason', None) or err}. It is needed once; check the connection and run "
                           "the test again.") from err


def ensure_spawn(testcase, cache_dir=None):
    """Put ``spawn`` on PATH for a building with EnergyPlus inside; downloads it (48 MB) once, checksum and all."""
    if not TESTCASES[testcase].get("spawn") or shutil.which("spawn"):
        return
    cache_dir = cache_dir or os.environ.get("MOPRECONT_BOPTEST_CACHE", DEFAULT_CACHE)
    folder = os.path.join(cache_dir, SPAWN_NAME)
    if not os.path.isdir(folder):
        os.makedirs(cache_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="spawn.", dir=cache_dir) as tmp:
            part = os.path.join(tmp, "download")
            print("downloading EnergyPlus for this building (once) ...", flush=True)
            _download(SPAWN_URL, part, "EnergyPlus")
            with open(part, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != SPAWN_SHA256:
                    raise RuntimeError(f"{SPAWN_URL} is not the file this version was tested with")
            with tarfile.open(part) as archive:
                archive.extractall(tmp, filter="data")
            try:
                os.rename(os.path.join(tmp, SPAWN_NAME), folder)
            except OSError:
                if not os.path.isdir(folder):               # else another process was first
                    raise
    os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + os.path.join(folder, "bin")


class Breakdown(RuntimeError):
    """The simulator of a test case gave up, or stood still."""


class Apart:
    """A simulator in a process of its own, so that it can be stopped when it stands still.

    At a switch its solver can also end up in steps of a microsecond: it does not fail, but half a minute in the building
    then takes half an hour. Nothing inside a process can interrupt it. A step normally takes a few milliseconds
    (EnergyPlus: seconds); one that takes longer than ``limit`` counts as a breakdown."""

    LIMIT_S = 90.0
    START_LIMIT_S = 1800.0        # starting runs the whole warm-up, with EnergyPlus in the building for minutes

    def __init__(self, make, error, limit=LIMIT_S):
        ctx = multiprocessing.get_context("fork")        # the building is already loaded here; Linux only, like the buildings
        self._pipe, there = ctx.Pipe()
        self._limit, self._child = limit, ctx.Process(target=self._serve, args=(make, error, there, self._pipe))
        self._child.start()
        there.close()
        self._answer("start")

    @staticmethod
    def _serve(make, error, pipe, other_end):
        other_end.close()
        os.setpgid(0, 0)                                  # EnergyPlus runs as a child of the simulator: they stop together
        ctypes.CDLL(None).prctl(1, int(signal.SIGKILL))   # PR_SET_PDEATHSIG: do not outlive the run
        sim, reply = None, None
        while True:
            try:
                reply = (True, None)
                if sim is None:
                    sim = make()
                else:
                    name, args, named = pipe.recv()
                    if name == "bye":
                        return
                    reply = (True, getattr(sim, name)(*args, **named))
            except EOFError:
                return
            except error as err:
                reply = (False, str(err))
            pipe.send(reply)

    def _answer(self, name):
        limit = max(self._limit, self.START_LIMIT_S) if name == "exitInitializationMode" else self._limit
        try:
            if self._pipe.poll(limit):
                ok, value = self._pipe.recv()
                if ok:
                    return value
                raise Breakdown(value)
        except (EOFError, ConnectionError):
            raise Breakdown(f"the simulator stopped during {name}") from None
        self._kill()
        raise Breakdown(f"{name} took longer than {limit:.0f} s")

    def _kill(self):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self._child.pid, signal.SIGKILL)
        self._child.kill()
        self._child.join()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args, **named):
            try:
                self._pipe.send((name, args, named))
            except (OSError, ValueError):
                raise Breakdown("the simulator is gone") from None
            return self._answer(name)
        return call

    def freeInstance(self):
        with contextlib.suppress(Breakdown, OSError, ValueError):
            if self._child.is_alive():
                self.__getattr__("freeInstance")()
                self._pipe.send(("bye", (), {}))
                self._child.join(5.0)
        self._kill()
        self._pipe.close()


class Simulator:
    """The simulator of a test case, which gets past a breakdown of its own solver.

    At every switch (a pump that starts, a valve that closes) the simulator searches for a new balance, and once in
    a few simulated weeks it finds none and gives up; the next step fails too, however small. It depends on
    where exactly the solver stood, so the same commands succeed with a stricter tolerance. After a breakdown
    everything that was written and simulated is therefore repeated ten times stricter, and the run goes on
    from there. ``restarts`` counts how often that was needed."""

    MAX_RESTARTS = 3

    def __init__(self, make, start, stop, error, own_folder=False):
        self._make, self._span, self._error, self._own_folder = make, (float(start), float(stop)), error, own_folder
        self._done, self.restarts = [], 0
        self._start()

    def _start(self):
        # EnergyPlus writes its files in the working directory: a new one for every simulator
        with contextlib.chdir(tempfile.mkdtemp(prefix="boptest_")) if self._own_folder else contextlib.nullcontext():
            self._fmu = self._make()
            self._fmu.setupExperiment(tolerance=TOLERANCE / 10.0 ** self.restarts, startTime=self._span[0],
                                      stopTime=self._span[1])
            self._fmu.enterInitializationMode()
            self._fmu.exitInitializationMode()

    def _do(self, name, *args):
        self._done.append((name, args))
        try:
            getattr(self._fmu, name)(*args)
            return
        except self._error as err:
            reason = str(err)
        while self.restarts < self.MAX_RESTARTS:
            self.restarts += 1
            self.close()
            try:
                self._start()
                for earlier, given in self._done:
                    getattr(self._fmu, earlier)(*given)
                return
            except self._error as err:
                reason = str(err)
        # plain text: fmpy's own exception cannot travel back from another process
        raise RuntimeError(f"the simulator broke down at {name} {args}, also {self.MAX_RESTARTS} times stricter: {reason}")

    def setReal(self, refs, values):
        self._do("setReal", list(refs), list(values))

    def setBoolean(self, refs, values):
        self._do("setBoolean", list(refs), list(values))

    def doStep(self, t, dt):
        self._do("doStep", t, dt)

    def getReal(self, refs):
        return self._fmu.getReal(refs)

    def close(self):
        if self._fmu is not None:
            try:
                self._fmu.terminate()
            except self._error:
                pass                        # it broke down; there is nothing left to end
            self._fmu.freeInstance()
            self._fmu = None


def ensure_fmu(testcase, cache_dir=None):
    """Download (once) and extract the test-case FMU; returns the unzip directory.

    Both happen under a temporary name, so that a process running at the same time, or the next one after
    an interrupted download, never finds half a test case."""
    # per BOPTEST version: a building of an older version is another building
    cache_dir = os.path.join(cache_dir or os.environ.get("MOPRECONT_BOPTEST_CACHE", DEFAULT_CACHE), BOPTEST_TAG)
    unzipdir = os.path.join(cache_dir, testcase)
    if os.path.isdir(os.path.join(unzipdir, "binaries")):
        return unzipdir
    os.makedirs(cache_dir, exist_ok=True)
    fmu_path = os.path.join(cache_dir, testcase + ".fmu")
    with tempfile.TemporaryDirectory(prefix=testcase + ".", dir=cache_dir) as tmp:
        if not os.path.exists(fmu_path):
            part = os.path.join(tmp, "download")
            _download(FMU_URL.format(testcase=testcase), part, f"the building {testcase}")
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
      * everything is integrated on the 30 s grid of BOPTEST, so a boiler pulse or a cold spell between
        two control steps counts;
      * comfort follows BOPTEST: every comfort source in kpis.json, passive rooms included, against
        the occupancy band LowerSetp/UpperSetp of the case itself.

    kpis() holds the figures for the whole building (energy_kwh, cost_eur, kh_under, kh_over) and the
    official BOPTEST scores (*_tot: per m2 of floor, comfort and air quality averaged over the zones).

    reward: -(energy cost + 0.05 EUR per comfort Kh) of the step.
    """

    def __init__(self, testcase="twozone_apartment_hydronic", step_s=900,
                 price_day=0.30, price_night=0.15, price_peak=0.60, peak_hours=(17, 20),
                 thermal_price=None, thermal_factor=0.5, cache_dir=None, lib_dir=None,
                 price_profile=None, integration_s=30.0, price_scenario=None):
        if not runs_here():
            raise RuntimeError(LINUX_ONLY)
        self._fmpy = __import__("fmpy")  # optional dependency (extra "bench")
        self.spec = TESTCASES[testcase]
        self.testcase = testcase
        self.step_s = float(step_s)
        self.integration_s = float(integration_s)
        self.price_day, self.price_night, self.price_peak = price_day, price_night, price_peak
        self.peak_hours = peak_hours
        # optional 24 h price profile (EUR/kWh) from bench/scenarios.py; overrides the rule above
        self.price_profile = None if price_profile is None else np.asarray(price_profile, float)
        # official BOPTEST prices ("constant", "dynamic", "highly_dynamic"): they replace every price above,
        # the one of gas or district heating included
        self.price_scenario = price_scenario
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
        # the range the case allows for each overwrite; BOPTEST cuts every command off at it
        self.bounds = {v.name[:-2]: (float(v.min) if v.min is not None else -np.inf,
                                     float(v.max) if v.max is not None else np.inf)
                       for v in self.md.modelVariables if v.causality == "input" and v.name.endswith("_u")}
        self.fmu = None
        self.t = None
        self.n_steps = 0
        self._kpi = None

    # -- gym API ---------------------------------------------------------
    def reset(self, start_time=0.0, period_s=7 * 86400.0, warmup_s=0.0):
        """Start at ``start_time``, after ``warmup_s`` seconds under the case's own control."""
        self.close()
        first = max(float(start_time) - warmup_s, 0.0)
        self.fmu = Simulator(lambda: Apart(lambda: self._fmpy.instantiate_fmu(self.unzipdir, self.md, fmi_type="CoSimulation"),
                                           self._fmpy.fmi1.FMICallException),
                             first, start_time + period_s, Breakdown, self.spec.get("spawn", False))
        for k in range(int(round((start_time - first) / self.integration_s))):
            self.fmu.doStep(first + k * self.integration_s, self.integration_s)
        self.t = float(start_time)
        self.end = float(start_time + period_s)
        self._written = {}                  # overwrite -> last value
        self.n_steps = 0
        self._kpi = dict.fromkeys(KPIS, 0.0)
        return self._obs(), {}

    def step(self, action=None):
        """Hold ``action`` for one control step. The observation carries the end-of-step values;
        ``obs["mean"]`` the averages over the step and ``obs["fine"]`` those per 15 minutes."""
        if self.t >= self.end:
            return self._obs(), 0.0, True, False, {"kpi": self.kpis()}
        if action is not None:
            self._apply(action)
        t0, t1 = self.t, min(self.t + self.step_s, self.end)
        before, fine, cost, kh = self._obs(), [], 0.0, 0.0
        while self.t < t1 - 1e-9:
            quarter, w = {}, 0.0
            q1 = min(self.t + 900.0, t1)
            while self.t < q1 - 1e-9:
                dt = min(self.integration_s, q1 - self.t)
                self.fmu.doStep(self.t, dt)
                self.t += dt
                after = self._obs()
                part = {k: 0.5 * (np.asarray(before[k]) + np.asarray(after[k])) for k in _MEAN_KEYS}
                cost += self._add_energy(float(part["p_ele"]), float(part["q_energy"]), self.t - dt, dt)
                kh += self._add_comfort(before, after, dt)
                for k, v in part.items():
                    quarter[k] = quarter.get(k, 0.0) + v * dt
                w += dt
                before = after
            fine.append({**{k: v / w for k, v in quarter.items()}, "temp_end": before["temp"], "dt": w})
            for peak, power in (("peak_ele_w", "p_ele"), ("peak_heat_w", "q_energy")):
                self._kpi[peak] = max(self._kpi[peak], float(fine[-1][power]))
        obs = before
        total = sum(q["dt"] for q in fine)
        obs["fine"] = fine
        obs["mean"] = {k: sum(q[k] * q["dt"] for q in fine) / total for k in _MEAN_KEYS}
        obs["price"] = self.price_mean(t0, total)
        self.n_steps += 1
        self._kpi["solver_restarts"] = self.fmu.restarts
        return obs, -(cost + 0.05 * kh), self.t >= self.end, False, {"kpi": self.kpis()}

    def close(self):
        if self.fmu is not None:
            self.fmu.close()
            self.fmu = None

    # -- internals -------------------------------------------------------
    def _overwrite(self, base, value):
        """Set one overwrite input. Every write restarts the solver of the simulator, so repeating the
        value it already has is skipped.

        The switch is a Boolean and has to be written as one: written as a number it reads back as set, but
        the simulator only looks at it when something else happens in the building, hours later or never."""
        value = float(np.clip(value, *self.bounds[base]))
        if base not in self._written:
            self.fmu.setBoolean([self.vr[base + "_activate"]], [True])
        if self._written.get(base) != value:
            self.fmu.setReal([self.vr[base + "_u"]], [value])
            self._written[base] = value

    def _release(self, base):
        """Give one overwrite input back to the test case's own control."""
        if self._written.pop(base, None) is not None:
            self.fmu.setBoolean([self.vr[base + "_activate"]], [False])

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
        if gate and action.get("heat") is not None:
            on = action["setpoints"][self.spec["zones"].index(gate["follows"])]
            self._overwrite(gate["base"], (on if action["heat"] else gate["off"]) + K0)

    def _get(self, names):
        return np.array(self.fmu.getReal([self.vr[n] for n in names]), float)

    def _obs(self):
        spec = self.spec
        q_energy = float(self._get(self.res.heat).sum()) if self.res.heat else 0.0
        if spec.get("air"):                     # what the supply air brings (or takes) in each room
            flow, t_air = (self._get([pair[i] for pair in spec["air"]]) for i in (0, 1))
            qrad = AIR_J_M3K * np.maximum(flow, 0.0) * (t_air - self._get(spec["temp"])[:len(flow)])
        else:
            qrad = self._get(spec["qrad"]) * spec.get("qrad_scale", 1.0)
        if spec.get("q_cool"):
            qrad = qrad - self._get(spec["q_cool"])
        return {"time": self.t, "temp": self._get(spec["temp"]) - K0, "co2": self._co2_excess(),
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
        """Exact mean price over [t, t+dt]; our own prices change on the hour."""
        if self.price_scenario:
            return self.res.held_mean("PriceElectricPower" + PRICES[self.price_scenario], t, dt)
        cuts = [t] + [h * 3600.0 for h in range(int(t // 3600.0) + 1, int(np.ceil((t + dt) / 3600.0)))] + [t + dt]
        return sum(self.price_at(a) * (b - a) for a, b in zip(cuts, cuts[1:])) / dt

    def heat_price(self, t, dt):
        """Mean price of purchased heat (gas, district heating) over [t, t+dt]."""
        if self.price_scenario:
            return self.res.held_mean("Price" + self.res.heat_carrier, t, dt) if self.res.heat_carrier else 0.0
        return self.thermal_price if self.thermal_price is not None else self.price_mean(t, dt) * self.thermal_factor

    def _add_energy(self, p_ele, q_energy, t, dt):
        kwh, kwh_th = p_ele * dt / 3.6e6, q_energy * dt / 3.6e6
        cost = kwh * self.price_mean(t, dt) + kwh_th * self.heat_price(t, dt)
        self._kpi["energy_kwh"] += kwh + kwh_th
        self._kpi["kwh"] += kwh
        self._kpi["cost_eur"] += cost
        return cost

    def _outside(self, temp, t):
        """K below and above the comfort band at time t, summed over the zones."""
        return (sum(max(float(self.res.lower(z, t)) - temp[i], 0.0) for i, z in self.comfort_index.items()),
                sum(max(temp[i] - float(self.res.upper(z, t)), 0.0) for i, z in self.comfort_index.items()))

    def _co2_excess(self):
        """ppm of CO2 above the limit of the case, summed over the zones."""
        return sum(max(v - float(self.res.held(f"UpperCO2[{z}]", self.t)), 0.0)
                   for z, sigs in self.res.co2.items() for v in self._get(sigs))

    def _add_comfort(self, before, after, dt):
        """Degree-hours outside the band between two observations (trapezoid, as BOPTEST integrates)."""
        a, b, h = self._outside(before["temp"], before["time"]), self._outside(after["temp"], after["time"]), dt / 3600.0
        under, over = 0.5 * (a[0] + b[0]) * h, 0.5 * (a[1] + b[1]) * h
        self._kpi["kh_under"] += under
        self._kpi["kh_over"] += over
        self._kpi["co2_ppmh"] += 0.5 * (before["co2"] + after["co2"]) * h
        return under + over

    def kpis(self):
        k, area = self._kpi, self.res.area
        return {**k, "cost_tot": k["cost_eur"] / area, "ener_tot": k["energy_kwh"] / area,
                "tdis_tot": (k["kh_under"] + k["kh_over"]) / len(self.res.comfort),
                "idis_tot": k["co2_ppmh"] / max(len(self.res.co2), 1),
                "pele_tot": k["peak_ele_w"] / area / 1000.0, "pheat_tot": k["peak_heat_w"] / area / 1000.0}
