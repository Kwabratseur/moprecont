"""FMU-free tests of the BOPTEST measurement: official resources (bench/boptest_data.py) and the KPI,
price and overwrite logic of the environment (bench/boptest_env.py).

Run: python3 -m pytest tests/test_boptest_kpi.py
"""
import json
import os
import pickle
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.boptest_data import K0, Resources  # noqa: E402
from bench import boptest_env  # noqa: E402
from bench.boptest_env import KPIS, BoptestEnv  # noqa: E402

H = 3600.0


@pytest.fixture
def folder(tmp_path):
    """A test case folder with two rooms: "Liv" 16/20 degC (20 from 08:00 to 22:00), "Hal" always 18."""
    root = tmp_path / "resources"
    root.mkdir()
    (root / "kpis.json").write_text(json.dumps({
        "ElectricPower": ["pump_y"], "GasPower": ["boiler_y"],
        "AirZoneTemperature[Liv]": ["TLiv_y"], "AirZoneTemperature[Hal]": ["THal_y"],
        "CO2Concentration[Liv]": ["CO2_y"]}))
    (root / "config.json").write_text('{"area": 50.0}')
    # official prices: electricity changes every 15 minutes, gas is flat
    rows = ["time,PriceElectricPowerConstant,PriceElectricPowerHighlyDynamic,PriceGasPower,UpperCO2[Liv]"]
    rows += [f"{q * 900.0},0.2,{0.1 if q % 2 else 0.3},0.05,900" for q in range(0, 97)]
    (root / "prices.csv").write_text("\n".join(rows) + "\n")
    rows = ["time,LowerSetp[Liv],UpperSetp[Liv],LowerSetp[Hal],UpperSetp[Hal]"]
    for h in range(0, 25):
        low = 20.0 if 8 <= h % 24 < 22 else 16.0
        rows.append(f"{h * H},{low + K0},{24.0 + K0},{18.0 + K0},{26.0 + K0}")
    (root / "setpoints.csv").write_text("\n".join(rows) + "\n")
    head = "time,TDryBul,HDirNor,HDifHor,HGloHor,solAlt,solDec,solHouAng,lat,InternalGainsCon[Liv]"
    lat, dec = np.radians(50.0), np.radians(-23.0)
    rows = [head]
    for h in np.arange(0, 24.5, 0.5):
        ha = np.radians(15.0 * (h - 12.0))
        alt = np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha))
        dn = 600.0 if alt > 0.02 else 0.0
        rows.append(f"{h * H},{K0 + 5.0},{dn},0,{dn * max(np.sin(alt), 0.0)},{alt},{dec},{ha},{lat},100")
    (root / "weather.csv").write_text("\n".join(rows) + "\n")
    (root / "days.json").write_text('{"peak_heat_day": 40}')
    return tmp_path


class FakeFmu:
    """Remembers what is written; every signal can be read back."""

    def __init__(self, **values):
        self.values, self.writes = values, []

    def getReal(self, refs):
        return [self.values.get(r, 0.0) for r in refs]

    def setReal(self, refs, values):
        assert not [r for r in refs if r.endswith("_activate")]        # a number does not reach the building
        self.writes.append(dict(zip(refs, values)))
        self.values.update(zip(refs, values))

    def setBoolean(self, refs, values):
        assert all(r.endswith("_activate") for r in refs) and all(isinstance(v, bool) for v in values)
        self.writes.append(dict(zip(refs, values)))
        self.values.update(zip(refs, values))


def _env(folder, spec=None, **kw):
    e = object.__new__(BoptestEnv)
    e.res = Resources(str(folder))
    e.price_day, e.price_night, e.price_peak, e.peak_hours = 0.30, 0.15, 0.60, (17, 20)
    e.price_profile = kw.get("price_profile")
    e.thermal_price, e.thermal_factor = kw.get("thermal_price"), 0.5
    e.comfort_index = {0: "Liv", 1: "Hal"}
    e.spec, e.fmu, e._written, e.price_scenario = spec, FakeFmu(), {}, kw.get("price_scenario")
    e.bounds = {b: (K0, K0 + 95.0) for b in ("room", "hall", "supply")} | {"master": (K0 + 10.0, K0 + 95.0)}
    e.vr = type("Names", (dict,), {"__missing__": lambda self, k: k})()
    e._kpi = dict.fromkeys(KPIS, 0.0)
    return e


def test_price_bands_and_profile(folder):
    e = _env(folder)
    assert [e.price_at(h * H) for h in (3, 12, 18, 21)] == [0.15, 0.30, 0.60, 0.30]
    assert abs(e.price_mean(16.5 * H, H) - 0.45) < 1e-12          # half an hour at 0.30, half at 0.60
    assert _env(folder, price_profile=np.arange(24.0)).price_at(26 * H) == 2.0


def test_gas_follows_the_price_signal_unless_a_flat_price_is_given(folder):
    e = _env(folder)
    e._add_energy(100.0, 1000.0, 18 * H, H)                        # peak: 0.1 kWh at 0.60, 1 kWh heat at 0.30
    assert abs(e.kpis()["cost_eur"] - 0.36) < 1e-9
    assert abs(e.kpis()["energy_kwh"] - 1.1) < 1e-9 and abs(e.kpis()["kwh"] - 0.1) < 1e-9
    e = _env(folder, thermal_price=0.08)
    e._add_energy(100.0, 1000.0, 18 * H, H)
    assert abs(e.kpis()["cost_eur"] - 0.14) < 1e-9


def _hold(e, temp, t, dt, co2=0.0):
    """The rooms stay at ``temp`` for ``dt`` seconds."""
    obs = {"temp": np.array(temp), "co2": co2}
    e._add_comfort({**obs, "time": t}, {**obs, "time": t + dt}, dt)


def test_comfort_uses_the_official_band_of_every_room(folder):
    e = _env(folder)
    _hold(e, [19.0, 17.5], 12 * H, 900.0)                          # 1 K and 0.5 K too cold for a quarter
    _hold(e, [19.0, 18.0], 3 * H, 900.0)                           # night: 16 degC is enough
    assert abs(e.kpis()["kh_under"] - 1.5 * 0.25) < 1e-9
    _hold(e, [25.0, 20.0], 12 * H, 900.0)
    assert abs(e.kpis()["kh_over"] - 0.25) < 1e-9
    assert abs(e.kpis()["tdis_tot"] - (1.5 * 0.25 + 0.25) / 2) < 1e-9        # BOPTEST: the mean over the zones


def test_official_prices_replace_ours_and_keep_gas_apart(folder):
    e = _env(folder, price_scenario="highly_dynamic")
    assert abs(e.price_mean(12 * H, H) - 0.2) < 1e-12 and abs(e.price_mean(12 * H + 450.0, 900.0) - 0.2) < 1e-12
    assert abs(e.price_mean(12 * H, 900.0) - 0.3) < 1e-12 and abs(e.heat_price(12 * H, H) - 0.05) < 1e-12
    assert abs(e.price_mean(365 * 24 * H - 900.0, 1800.0) - 0.5 * (e.res.held("PriceElectricPowerHighlyDynamic", 0.0) + 0.3)) < 1e-9
    e._add_energy(100.0, 1000.0, 12 * H, H)
    k = e.kpis()
    assert abs(k["cost_tot"] - (0.1 * 0.2 + 1.0 * 0.05) / 50.0) < 1e-12 and abs(k["ener_tot"] - 1.1 / 50.0) < 1e-12


def test_air_quality_counts_above_the_limit_of_the_case(folder):
    e = _env(folder)
    e.t = 12 * H
    e.fmu.values["CO2_y"] = 1000.0
    assert e._co2_excess() == 100.0
    _hold(e, [21.0, 20.0], 12 * H, 1800.0, co2=e._co2_excess())
    assert abs(e.kpis()["idis_tot"] - 50.0) < 1e-9


def test_band_belongs_to_the_interval_and_its_end(folder):
    res = Resources(str(folder))
    lo, up = res.band(["Liv", "Hal"], 7.5 * H, 4)                  # 07:30, 07:45, 08:00, 08:15
    assert lo[:, 0].tolist() == [16.0, 20.0, 20.0, 20.0] and set(lo[:, 1]) == {18.0} and set(up[:, 0]) == {24.0}
    assert res.band(["Liv"], 21.75 * H, 2)[0][:, 0].tolist() == [20.0, 16.0]


def test_window_sun_is_zero_at_night_and_strong_from_the_south_in_winter(folder):
    f = Resources(str(folder)).forecast(0.0, 96)
    assert f["S"][:16].max() == 0.0
    noon = 48
    horizontal = 600.0 * np.sin(np.radians(17.0))
    assert f["S"][noon] > 1.5 * horizontal
    assert abs(f["S"][noon - 8] - f["S"][noon + 7]) < 10.0         # the morning mirrors the afternoon
    assert np.allclose(f["T_o"], 5.0) and np.allclose(f["I"], 100.0)


def test_a_case_without_a_comfort_band_is_refused(folder):
    path = folder / "resources" / "setpoints.csv"
    path.write_text(path.read_text().replace("LowerSetp[Hal]", "Other"))
    with pytest.raises(ValueError, match="LowerSetp"):
        Resources(str(folder))


SPEC = {"zones": ["liv"], "inputs": {
    "setpoints": ["room"], "supply": "supply", "heat_gate": {"base": "master", "follows": "liv", "off": 5.0}}}


def test_a_setpoint_of_none_gives_the_thermostat_back(folder):
    e = _env(folder, {"zones": ["liv", "hal"], "inputs": {"setpoints": ["room", "hall"], "supply": None}})
    e._apply({"setpoints": [None, 18.0], "supply": 45.0, "heat": True})
    assert e.fmu.writes == [{"hall_activate": True}, {"hall_u": 18.0 + K0}]     # never taken over: nothing to give back
    e._apply({"setpoints": [20.0, None]})
    assert e.fmu.values["room_activate"] is True and e.fmu.values["hall_activate"] is False
    e._apply({"setpoints": [20.0, 18.0]})
    assert e.fmu.values["hall_activate"] is True                    # taken again, although the value did not change


def test_an_on_off_thermostat_stops_at_the_setpoint_and_can_be_switched_off(folder):
    e = _env(folder, {"zones": ["liv"], "temp": ["t"], "inputs": {"setpoints": ["room"], "supply": None, "band": 1.0}})

    def heats(temp, on, **action):                                  # a thermostat with a band of 1 K, as in the case
        e.fmu.values["t"] = temp + K0
        e._apply({"setpoints": [20.0], **action})
        sp = e.fmu.values["room_u"] - K0
        return True if temp < sp - 1.0 else False if temp > sp + 1.0 else on
    assert heats(19.8, on=False, heat=True) and heats(19.8, on=True, heat=True)
    assert not heats(20.0, on=True, heat=True) and not heats(20.4, on=True, heat=True)
    assert not heats(19.0, on=True, heat=False)


def _fetch(url, cache):
    """One process that needs the test case: what it finds the moment ensure_fmu() returns."""
    boptest_env.FMU_URL = url
    root = boptest_env.ensure_fmu("demo", cache)
    return len(os.listdir(os.path.join(root, "binaries"))), os.path.getsize(os.path.join(root, "resources", "last.csv"))


def test_processes_that_start_together_all_get_a_complete_case(tmp_path, monkeypatch):
    monkeypatch.setattr(boptest_env, "FMU_URL", boptest_env.FMU_URL)            # _fetch also runs in this process: put it back
    with zipfile.ZipFile(tmp_path / "wrapped.fmu", "w") as z:
        for i in range(300):
            z.writestr(f"binaries/{i}.so", b"x" * 2000)
        z.writestr("resources/last.csv", b"y" * 3_000_000)
    url, whole = (tmp_path / "wrapped.fmu").as_uri(), (300, 3_000_000)
    for attempt in range(3):
        cache = tmp_path / f"cache{attempt}"
        with ProcessPoolExecutor(max_workers=6) as pool:
            assert [f.result() for f in [pool.submit(_fetch, url, str(cache)) for _ in range(6)]] == [whole] * 6
        assert sorted(os.listdir(cache / boptest_env.BOPTEST_TAG)) == ["demo", "demo.fmu"]         # nothing temporary is left behind
    broken = tmp_path / "interrupted"
    (broken / boptest_env.BOPTEST_TAG / "demo" / "resources").mkdir(parents=True)                   # an older version stopped halfway
    assert _fetch(url, str(broken)) == whole


def test_an_unchanged_overwrite_is_not_written_again(folder):
    e = _env(folder, SPEC)
    action = {"setpoints": [20.0], "supply": 45.0, "heat": True}
    e._apply(action)
    n = len(e.fmu.writes)
    e._apply(action)
    assert len(e.fmu.writes) == n == 6                              # three switches and three values
    assert e.fmu.values["master_u"] == 20.0 + K0                    # the master follows the living room
    assert e.fmu.values["room_u"] == 21.0 + K0                      # whose own radiator valve stands open
    e._apply({**action, "heat": False})
    assert e.fmu.values["master_u"] == 10.0 + K0 and e.fmu.values["room_u"] == 20.0 + K0
    assert len(e.fmu.writes) == n + 2


class Fragile:
    """A simulator that breaks down in the third step, unless the tolerance is at most ``needs``."""

    class Broken(Exception):
        def __init__(self, function, status):
            super().__init__(f"{function} failed with status {status}")

    made = []

    def __init__(self, needs):
        self.needs, self.calls, self.steps, self.freed, self.broken = needs, [], 0, False, False
        Fragile.made.append(self)

    def setupExperiment(self, tolerance, startTime, stopTime):
        self.tolerance = tolerance

    def enterInitializationMode(self):
        pass

    exitInitializationMode = enterInitializationMode

    def setReal(self, refs, values):
        self.calls.append(("setReal", refs, values))

    def setBoolean(self, refs, values):
        self.calls.append(("setBoolean", refs, values))

    def doStep(self, t, dt):
        self.steps += 1
        if self.broken or (self.steps == 3 and self.tolerance > self.needs):
            self.broken = True
            raise self.Broken("fmi2DoStep", 3)
        self.calls.append(("doStep", t, dt))

    def terminate(self):
        if self.broken:
            raise self.Broken("fmi2Terminate", 3)

    def freeInstance(self):
        self.freed = True


def _drive(sim):
    sim.doStep(0.0, 30.0)
    sim.setBoolean(["a"], [True])
    sim.setReal(["u"], [294.15])
    for k in (1, 2, 3):
        sim.doStep(30.0 * k, 30.0)


def test_a_breakdown_of_the_simulator_is_repeated_stricter():
    Fragile.made.clear()
    calm = boptest_env.Simulator(lambda: Fragile(1.0), 0.0, 900.0, Fragile.Broken)
    _drive(calm)
    assert calm.restarts == 0 and len(Fragile.made) == 1
    sim = boptest_env.Simulator(lambda: Fragile(2e-6), 0.0, 900.0, Fragile.Broken)
    _drive(sim)
    assert sim.restarts == 2 and [round(f.tolerance, 9) for f in Fragile.made[1:]] == [1e-4, 1e-5, 1e-6]
    assert Fragile.made[-1].calls == Fragile.made[0].calls          # the same commands at the same moments
    assert [f.freed for f in Fragile.made[1:]] == [True, True, False]
    sim.close()
    assert Fragile.made[-1].freed


class Slow(Fragile):
    """Stands still at the third step for as long as the tolerance is not strict enough."""

    def doStep(self, t, dt):
        self.steps += 1
        if self.steps == 3 and self.tolerance > self.needs:
            time.sleep(60.0)

    def getReal(self, refs):
        return [self.tolerance, float(self.steps)]


@pytest.mark.skipif(not boptest_env.runs_here(), reason="the buildings run on Linux")
def test_a_simulator_that_stands_still_is_stopped_and_repeated_stricter():
    sim = boptest_env.Simulator(lambda: boptest_env.Apart(lambda: Slow(2e-6), Fragile.Broken, limit=0.5),
                                0.0, 900.0, boptest_env.Breakdown)
    child, began = sim._fmu._child, time.monotonic()
    _drive(sim)
    assert not child.is_alive() and time.monotonic() - began < 20.0
    assert sim.restarts == 2 and sim.getReal(["any"]) == [pytest.approx(1e-6), 4.0]
    child = sim._fmu._child
    sim.close()
    assert not child.is_alive()


class SlowStart(Fragile):
    """Needs longer to start than a step may take, like the building with EnergyPlus."""

    def exitInitializationMode(self):
        time.sleep(1.0)


@pytest.mark.skipif(not boptest_env.runs_here(), reason="the buildings run on Linux")
def test_a_simulator_may_take_longer_to_start_than_to_step():
    sim = boptest_env.Simulator(lambda: boptest_env.Apart(lambda: SlowStart(1.0), Fragile.Broken, limit=0.3),
                                0.0, 900.0, boptest_env.Breakdown)
    _drive(sim)
    assert sim.restarts == 0
    sim.close()


@pytest.mark.skipif(not boptest_env.runs_here(), reason="the buildings run on Linux")
def test_an_error_of_the_simulator_comes_back_from_its_own_process():
    sim = boptest_env.Simulator(lambda: boptest_env.Apart(lambda: Fragile(2e-6), Fragile.Broken), 0.0, 900.0, boptest_env.Breakdown)
    _drive(sim)
    assert sim.restarts == 2
    sim.close()


def test_a_simulator_that_keeps_breaking_down_says_so():
    sim = boptest_env.Simulator(lambda: Fragile(0.0), 0.0, 900.0, Fragile.Broken)
    with pytest.raises(RuntimeError, match="broke down at doStep.*60.0.*status 3") as err:
        _drive(sim)
    assert isinstance(pickle.loads(pickle.dumps(err.value)), RuntimeError)      # reaches the process that waits for it


def test_the_energyplus_program_is_fetched_once_and_checked(tmp_path, monkeypatch):
    import hashlib
    import tarfile
    from bench import boptest_env as be

    program = tmp_path / be.SPAWN_NAME / "bin" / "spawn"
    program.parent.mkdir(parents=True)
    program.write_text("#!/bin/sh\n")
    archive = tmp_path / "spawn.tar.gz"
    with tarfile.open(archive, "w:gz") as f:
        f.add(tmp_path / be.SPAWN_NAME, be.SPAWN_NAME)
    fetched = []
    monkeypatch.setattr(be.urllib.request, "urlretrieve",
                        lambda url, target: fetched.append(url) or shutil.copy(archive, target))
    monkeypatch.setattr(be.shutil, "which", lambda name: None)
    monkeypatch.setenv("PATH", "/usr/bin")
    cache = tmp_path / "cache"
    be.ensure_spawn("bestest_air", cache)                        # no EnergyPlus in this one
    assert not fetched
    with pytest.raises(RuntimeError, match="not the file"):
        be.ensure_spawn("multizone_office_complex_air", cache)
    assert not (cache / be.SPAWN_NAME).exists()
    monkeypatch.setattr(be, "SPAWN_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    for _ in range(2):
        be.ensure_spawn("multizone_office_complex_air", cache)
    assert fetched == [be.SPAWN_URL] * 2 and os.environ["PATH"].endswith(str(cache / be.SPAWN_NAME / "bin"))
