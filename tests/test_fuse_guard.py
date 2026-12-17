"""60-s fuse guard (engine.fuse_guard_now): the clamp fires when the battery's own charge power
exceeds the remaining headroom + margin — algebraically total import above 95 % of the fuse +
margin — not only when the *other* loads alone nearly fill the fuse (the pre-1.12.5 trigger,
which never caught a charging battery on top of a fast load like the EV). Also covers the
EV-coincident cap (extras.battery.ev_cap_w) and the no-meter fallback via act["bat_last"].

The December peak pattern: EV ~9.76 kW + battery ~9.86 kW = 19.62 kW import on a 3x25 A
(17.25 kW) service; 95 % = 16.39 kW.

Run: python3 tests/test_fuse_guard.py   (or: pytest -q tests/test_fuse_guard.py)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from moprecont import engine as eng  # noqa: E402


class _St:
    def __init__(self, s, attrs=None):
        self.state, self.attributes = str(s), dict(attrs or {})


class Host(eng.EngineCore):
    """EngineCore with a dict of states instead of Home Assistant."""

    def __init__(self, states, act=None):
        self.states_ = dict(states)
        self._act = dict(act or {})
        self._track = {}

    def _st(self, e):
        v = self.states_.get(e)
        if v is None:
            return None
        return v if isinstance(v, _St) else _St(v)


FUSE = {"main_fuse_a": 25, "main_phases": 3, "main_volt": 230}   # 17 250 W; 95 % = 16 387.5 W


def _cfg(**over):
    c = dict(FUSE, grid_power="sensor.grid", battery_actual="sensor.bat")
    c.update(over)
    return c


def _guard(states, cfg, act=None):
    return Host(states, act).fuse_guard_now(cfg)


def test_clamps_when_battery_exceeds_headroom():
    # EV 9.76 kW + battery 9.86 kW = 19.62 kW import: headroom 6 627.5 W, old trigger never fired
    g = _guard({"sensor.grid": _St(19620), "sensor.bat": _St(9860)}, _cfg())
    assert g and g["clamp_w"] is not None, g
    assert abs(g["headroom_w"] - 6627.5) < 0.01, g
    assert abs(g["clamp_w"] - 6627.5) < 0.01, g
    # after the clamp the import sits exactly at the 95 % limit
    assert abs(9760 + g["clamp_w"] - 0.95 * 17250) < 1.0


def test_no_clamp_within_limits():
    g = _guard({"sensor.grid": _St(7000), "sensor.bat": _St(5000)}, _cfg())
    assert g and g["clamp_w"] is None, g


def test_no_clamp_while_discharging():
    # discharging 3 kW with import 14 kW: headroom positive, nothing to clamp
    g = _guard({"sensor.grid": _St(14000), "sensor.bat": _St(-3000)}, _cfg())
    assert g and g["clamp_w"] is None, g
    # import over the limit while discharging: a charge cap would countermand the discharge
    g = _guard({"sensor.grid": _St(17000), "sensor.bat": _St(-3000)}, _cfg())
    assert g and g["clamp_w"] is None, g


def test_no_clamp_when_idle():
    g = _guard({"sensor.grid": _St(17000), "sensor.bat": _St(0)}, _cfg())
    assert g and g["clamp_w"] is None, g


def test_fallback_without_battery_meter():
    cfg = _cfg()
    del cfg["battery_actual"]
    # own share estimated from the last written setpoint
    g = _guard({"sensor.grid": _St(19620)}, cfg, act={"bat_last": {"p": 9860.0, "t": 0}})
    assert g and g["clamp_w"] is not None and abs(g["clamp_w"] - 6627.5) < 0.01, g
    # last setpoint was a discharge: no clamp
    g = _guard({"sensor.grid": _St(19620)}, cfg, act={"bat_last": {"p": -3000.0, "t": 0}})
    assert g and g["clamp_w"] is None, g
    # no meter and no estimate: nothing attributable, write nothing
    g = _guard({"sensor.grid": _St(19620)}, cfg)
    assert g and g["clamp_w"] is None, g


def test_ev_coincident_cap():
    cfg = _cfg(extras={"battery": {"ev_cap_w": 3000.0, "ev_coincide_w": 1000.0},
                       "ev": {"power": "sensor.ev"}})
    # EV charging at 9.76 kW, battery at 5 kW, import 15 kW: fuse is fine, the EV cap binds
    g = _guard({"sensor.grid": _St(15000), "sensor.bat": _St(5000), "sensor.ev": _St(9760)}, cfg)
    assert g and g["clamp_w"] == 3000.0 and g["ev_w"] == 9760, g
    # EV below the threshold: no cap
    g = _guard({"sensor.grid": _St(3000), "sensor.bat": _St(2000), "sensor.ev": _St(500)}, cfg)
    assert g and g["clamp_w"] is None, g
    # the cap never raises the charge power: battery at 2 kW, cap 3 kW -> no write
    g = _guard({"sensor.grid": _St(12000), "sensor.bat": _St(2000), "sensor.ev": _St(9760)}, cfg)
    assert g and g["clamp_w"] is None, g
    # cap disabled (default): no clamp in the same within-limits situation
    cfg_off = _cfg(extras={"ev": {"power": "sensor.ev"}})
    g = _guard({"sensor.grid": _St(15000), "sensor.bat": _St(5000), "sensor.ev": _St(9760)}, cfg_off)
    assert g and g["clamp_w"] is None, g
    # the fuse clamp wins when it is tighter than the EV cap
    cfg_wide = _cfg(extras={"battery": {"ev_cap_w": 9000.0}, "ev": {"power": "sensor.ev"}})
    g = _guard({"sensor.grid": _St(19620), "sensor.bat": _St(9860), "sensor.ev": _St(9760)}, cfg_wide)
    assert g and abs(g["clamp_w"] - 6627.5) < 0.01, g
    # and the EV cap wins when it is tighter
    g = _guard({"sensor.grid": _St(19620), "sensor.bat": _St(9860), "sensor.ev": _St(9760)}, cfg)
    assert g and g["clamp_w"] == 3000.0, g


def test_ev_sensor_kw_scaling():
    cfg = _cfg(extras={"battery": {"ev_cap_w": 3000.0}, "ev": {"power": "sensor.ev"}})
    g = _guard({"sensor.grid": _St(15000), "sensor.bat": _St(5000),
                "sensor.ev": _St(9.76, {"unit_of_measurement": "kW"})}, cfg)
    assert g and g["clamp_w"] == 3000.0 and g["ev_w"] == 9760, g


def test_no_fuse_or_meter_returns_none():
    assert _guard({"sensor.grid": _St(19620), "sensor.bat": _St(9860)},
                  {"grid_power": "sensor.grid", "battery_actual": "sensor.bat"}) is None
    assert _guard({"sensor.bat": _St(9860)}, _cfg()) is None      # grid meter reads nothing


def test_peak_replay_fourteen_intervals():
    """Replay of the 14 five-minute peak intervals (import > 17.25 kW, EV ~9.76 kW, battery
    ~9.86 kW): the old trigger (headroom < 300 W) clamped 0 of them; the new one clamps all."""
    peaks = [(19620, 9860, 9760), (18900, 9700, 9500), (17800, 9900, 7900), (20100, 9800, 10300),
             (18300, 9600, 8700), (19400, 9900, 9500), (17600, 9800, 7800), (18700, 9700, 9000),
             (19900, 9900, 10000), (18100, 9600, 8500), (19200, 9800, 9400), (17900, 9700, 8200),
             (18600, 9900, 8700), (19500, 9800, 9700)]
    old = new = 0
    for gw, bat, ev in peaks:
        g = _guard({"sensor.grid": _St(gw), "sensor.bat": _St(bat)}, _cfg())
        head = 0.95 * 17250 - (gw - max(bat, 0))
        if head < 300.0:                       # the pre-1.12.5 trigger
            old += 1
        if g and g["clamp_w"] is not None:
            new += 1
            assert max(bat, 0) > max(0.0, head) + 300.0     # trigger semantics
            assert gw - (bat - g["clamp_w"]) <= 0.95 * 17250 + 1.0   # import after clamp <= 95%
    assert old == 0, old
    assert new == len(peaks), new


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
