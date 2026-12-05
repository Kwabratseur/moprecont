"""Tests for the pure control decisions of the HACS integration (control.py):
master-thermostat gate with hysteresis, master setpoint, price-band boiler target.

Run:  python3 tests/test_hacs_control.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

from moprecont import control as ctl  # noqa: E402

BANDS = [[0.15, 60.0], [0.35, 55.0], [0.65, 50.0], [0.85, 47.0], [1.01, 45.0]]


def test_gate_hysteresis():
    assert ctl.gate_decision(500) == "on"
    assert ctl.gate_decision(50) == "off"
    assert ctl.gate_decision(200, prev="on") == "on", "tussen on/off -> behoud vorige"
    assert ctl.gate_decision(200, prev="off") == "off"
    assert ctl.gate_decision(200) is None


def test_master_setpoint_on_off():
    on = ctl.master_setpoint("on", master_temp=20.0, house_avg=21.5, offset=0.8)
    assert on == 22.3, "aan: boven max(master, huis) + offset"
    off = ctl.master_setpoint("off", master_temp=20.0, house_avg=21.5)
    assert off == 19.0, "uit: 1 K onder min(master, huis)"
    assert ctl.master_setpoint(None, 20.0, 21.5) is None


def test_boiler_bands():
    assert ctl.boiler_target(BANDS, price=0.05) == 60.0       # erg goedkoop -> hoogste band
    assert ctl.boiler_target(BANDS, price=0.17) == 55.0       # norm 0.30 -> band 0.35
    assert ctl.boiler_target(BANDS, price=0.50) == 45.0       # duur -> laagste band
    assert ctl.boiler_target(BANDS, price=0.05, min_c=45.0, max_c=60.0) <= 60.0


def test_boiler_comfort_floor():
    t = ctl.boiler_target(BANDS, price=0.50, tank_temp=42.0, comfort_floor_c=50.0)
    assert t == 50.0, "koude tank -> comfort floor trekt op"
    t2 = ctl.boiler_target(BANDS, price=0.50, tank_temp=55.0, comfort_floor_c=50.0)
    assert t2 == 45.0, "warme tank -> band-waarde"


def test_boiler_clamped():
    t = ctl.boiler_target([[0.5, 70.0], [1.01, 40.0]], price=0.05, min_c=45.0, max_c=60.0)
    assert t == 60.0
    t2 = ctl.boiler_target([[0.5, 70.0], [1.01, 40.0]], price=0.9, min_c=45.0, max_c=60.0)
    assert t2 == 45.0


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn()
        print(f"  ok {name}")
    print("test_hacs_control: alle tests geslaagd")
