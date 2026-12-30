"""Measured house use per hour of the day (1.11).

Run:  python3 tests/test_houseload.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402

from moprecont import houseload as hl  # noqa: E402


def _day0():
    return time.mktime((2026, 12, 15, 0, 0, 0, 0, 0, -1))


def test_house_from_meters():
    assert hl.house_w(2956, battery_w=-1941) == 4897          # discharging battery covers part
    assert hl.house_w(500, battery_w=1500) == 0.0             # charging from the grid is not house use
    assert hl.house_w(-800, battery_w=0, pv_w=2000) == 1200
    assert hl.house_w(None) is None


def test_profile_learns_and_is_used_when_every_hour_has_samples():
    tr = {}
    t0 = _day0()
    grid = [t0 + 3600 * h for h in range(24)]
    assert np.allclose(hl.series(tr, grid, 400.0), 400.0)      # nothing learned yet: the fixed number
    for day in range(3):
        for q in range(96):
            t = t0 + day * 86400 + q * 900
            h = time.localtime(t).tm_hour
            house = 1800.0 if 17 <= h < 22 else 300.0
            hl.update(tr, house + 2500.0, hp_w=2500.0, ev_w=0.0, now=t)   # heat pump taken out
    s = hl.series(tr, grid, 400.0)
    assert hl.ready(tr) and abs(s[18] - 1800.0) < 1 and abs(s[3] - 300.0) < 1
    b = hl.block(tr)
    assert b["used"] and b["profile_w"][18] == 1800 and b["samples_min"] >= hl.READY_N


def test_base_never_negative():
    tr = {}
    assert hl.update(tr, 1000.0, hp_w=1500.0, now=_day0()) == 0.0



def test_engine_measures_house_and_base():
    import types
    from moprecont.engine import EngineCore
    st = {"sensor.p1_in": types.SimpleNamespace(state="2.956", attributes={"unit_of_measurement": "kW"}),
          "sensor.p1_out": types.SimpleNamespace(state="0.0", attributes={"unit_of_measurement": "kW"}),
          "sensor.bat": types.SimpleNamespace(state="1941", attributes={"unit_of_measurement": "W"}),
          "sensor.hp": types.SimpleNamespace(state="2200", attributes={"unit_of_measurement": "W"}),
          "sensor.ev": types.SimpleNamespace(state="0", attributes={"unit_of_measurement": "W"})}
    eng = types.SimpleNamespace(_track={}, _st=lambda e: st.get(e))
    eng._snum = lambda e: (st.get(e).state if st.get(e) else None)
    for name in ("_grid_w", "_battery_actual_w", "_house_now_w", "_house_load", "_base_series",
                 "_kw_aware", "_house_parts", "_read_source", "_get", "_energy_block", "_energy_flows_now", "energy_live"):
        setattr(eng, name, types.MethodType(getattr(EngineCore, name), eng))
    cfg = {"grid_power": "sensor.p1_in", "grid_export": "sensor.p1_out", "battery_actual": "sensor.bat",
           "hp_power": "sensor.hp", "extras": {"battery": {"charge_positive": False}, "ev": {"power": "sensor.ev"}}}
    b = eng._house_load(cfg)
    # Deye: +1941 = discharging -> -1941 charge-positive; house = 2956 + 1941; base = house - 2200
    assert b["house_w"] == 4897 and b["now_w"] == 2697 and not b["used"]
    # the energy view (1.12): same balance, split into links, with the battery plan beside it
    t = time.time()
    sched = {"t": [t - 60, t + 840], "dt": [900, 900], "p": [-2000, -2000], "soc": [35.0, 30.0], "floor": [10.0, 10.0]}
    bat = {"cap_kwh": 10.0, "soc_pct": 40.0, "cmd": {"power_w": -2000, "schedule": sched}}
    e = eng._energy_block(cfg, bat)
    assert e["hist"]["soc_plan"][-1] is None          # nothing kept yet to compare with
    e = eng._energy_block(cfg, bat)
    assert e["flows"]["rest"] == 2697 and e["flows"]["heat_pump"] == 2200
    assert abs(sum(e["now"].values()) - 4897) <= 3
    assert e["hist"]["plan_w"][-1] == -2000 and e["hist"]["soc"][-1] == 40.0
    assert abs(e["hist"]["soc_plan"][-1] - 40.0) < 1.0 and e["hist"]["floor"][-1] == 10.0
    # the live tick (1.12.2): the car starts between cycles, "now" follows at once
    st["sensor.ev"] = types.SimpleNamespace(state="11000", attributes={"unit_of_measurement": "W"})
    st["sensor.p1_in"] = types.SimpleNamespace(state="13.956", attributes={"unit_of_measurement": "kW"})
    lv = eng.energy_live(cfg)
    assert lv["flows"]["car"] == 11000 and lv["flows"]["rest"] == 2697
    assert lv["now"]["grid>car"] > 8000 and "date" in lv["today"]
    assert eng._track["energy"]["extra"]["plan_w"] == -2000      # the last cycle's plan carried along

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
