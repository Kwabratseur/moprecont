"""Felt comfort (moprecont.felt): cold outer surfaces and humidity, weighted, as an air-setpoint shift."""
import os
import sys

from moprecont import felt

sys.path.insert(0, os.path.dirname(__file__))
from test_battery_engine import Host  # noqa: E402


def test_cold_surfaces_feel_colder_and_more_so_when_colder_outside():
    a = felt.correction(20.0, 10.0, u=0.95)
    b = felt.correction(20.0, -5.0, u=0.95)
    assert a < 0 and b < a and abs(b - (-0.5 * 0.35 * 0.95 / 7.7 * 25)) < 1e-9
    assert felt.correction(20.0, 25.0) == 0.0                    # warmer outside: no radiant penalty


def test_humidity_and_its_clip():
    assert abs(felt.correction(20, 20, rh=60) - 0.2) < 1e-9
    assert abs(felt.correction(20, 20, rh=95) - 0.6) < 1e-9     # clipped at 80 %
    assert abs(felt.rh_from_absolute(8.65, 20.0) - 50.0) < 0.5


def test_weight_shifts_the_air_setpoint_within_limits():
    assert felt.adjust(20.0, 20.0, 0.0, 0.0) == (20.0, 0.0)       # weight 0: nothing
    sp, d = felt.adjust(20.0, 20.0, 0.0, 1.0, rh=30, u=1.5)
    assert d < 0 and sp == round(20.0 - d, 2)
    sp_half, _ = felt.adjust(20.0, 20.0, 0.0, 0.5, rh=30, u=1.5)
    assert 20.0 < sp_half < sp
    assert felt.adjust(20.0, 20.0, -30.0, 1.0, rh=20, u=5.0)[0] == 21.5   # capped at 1.5 K


def test_u_from_label_values():
    assert abs(felt.u_ext({}) - (0.7 * 0.5 + 0.3 * 2.0)) < 1e-9
    assert felt.u_ext({"elements": {"wall_rc": 4.5, "window_u": 1.1}}) < 0.6


def test_engine_applies_the_slider_per_zone():
    h = Host({"number.mpc_heating_felt_weight": "1", "sensor.hum": "40"})
    h.house = {"zones": [{"id": "living", "name": "Living"}, {"id": "office", "name": "Office"}]}
    cfg = {"rooms": [{"name": "Living", "humidity": "sensor.hum"}]}
    out = h._felt_adjust([20.0, 20.0], [20.0, 20.0], 0.0, cfg)
    assert out[0] > out[1] > 20.0                                # dry living room feels colder still
    assert h._felt_info["zones"]["living"]["rh"] == 40
    assert Host({})._felt_adjust([20.0], [20.0], 0.0, {}) == [20.0]          # default: air only
