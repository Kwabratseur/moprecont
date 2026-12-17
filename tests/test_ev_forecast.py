"""Issue B: the EV forecast of the 7-day outlook and the measured-EV-power roles.

- without charge-plan points the outlook falls back to last week's measured EV power at the same
  time of the week (the week dataset's "ev" series) instead of zeros — before, ev_h was 0 for all
  168 h while the charger did charge (ev_outlook_series);
- a plan stays authoritative where it covers, and the existing 0 beyond its last point (+1 h) remains;
- the measured car power is read consistently as "power or entity or plan" in the ring sources, the
  house-load splitting, the live snapshot and the week dataset;
- health flags an EV that is configured but cannot deliver a charge plan to the outlook.

Run:  python3 tests/test_ev_forecast.py   (needs numpy)
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from moprecont import engine as eng
from moprecont import health
from moprecont import live as live_mod
from moprecont import series as hist
from moprecont import week as week_mod

DT = 900
DAY = 86400
CHARGE_W = 11000.0
BLOCK = (18 * 3600, 21 * 3600)          # daily charging block, in seconds within the day


def _week_with_daily_charging(t_end):
    """8-day week dataset whose "ev" series charges CHARGE_W every day in BLOCK (epoch-modulo)."""
    wgrid = hist.fit_grid(t_end, 8)
    ref = wgrid[0]
    ev = np.zeros(len(wgrid))
    for i, t in enumerate(wgrid):
        if BLOCK[0] <= (t - ref) % DAY < BLOCK[1]:
            ev[i] = CHARGE_W
    return {"grid": wgrid, "ev": ev}, ref


def _outlook_grid(t_end, days=7):
    return t_end + np.arange(days * 96) * DT


def test_outlook_falls_back_to_the_week_profile_without_a_plan():
    t_end = datetime(2026, 12, 17, 12, 0).timestamp()
    week, ref = _week_with_daily_charging(t_end)
    ogrid = _outlook_grid(t_end)
    ev = eng.ev_outlook_series({}, week, ogrid)
    assert len(ev) == len(ogrid)
    # outlook step k maps to the week step 7 days earlier; the block membership is preserved because
    # 7 days is a whole number of days: k in [72, 84) mod 96 lands in the daily charging block
    for k in range(72, 84):
        assert ev[k] == CHARGE_W, f"step {k} should carry last week's charging power"
        assert ev[96 + k] == CHARGE_W, f"step {96 + k} (day 2) should carry it too"
    for k in (0, 30, 50, 95, 100, 200):
        assert ev[k] == 0.0, f"step {k} is outside the charging block"
    # the issue-B symptom is gone: not all zeros
    assert ev.sum() > 0


def test_outlook_plan_wins_and_stays_zero_beyond_its_last_point():
    t_end = datetime(2026, 12, 17, 12, 0).timestamp()
    week, _ref = _week_with_daily_charging(t_end)
    ogrid = _outlook_grid(t_end)
    t0 = float(ogrid[0])
    evx = {"plan": [{"t": int(t0), "w": 7000.0}, {"t": int(t0) + 3600, "w": 7000.0}]}
    ev = eng.ev_outlook_series(evx, week, ogrid)
    assert ev[0] == 7000.0 and ev[7] == 7000.0          # covered by the plan (held per point)
    assert ev[8] == 0.0                                  # beyond the last point + 1 h: the existing 0
    assert ev[72] == 0.0                                 # ... even where the week profile has charging:
    # the historical pattern is NOT extended past a controlled plan (no double-count in the battery)
    # plan points without a value are ignored, so an all-None plan falls back to the week profile
    ev_none = eng.ev_outlook_series({"plan": [{"t": int(t0), "w": None}]}, week, ogrid)
    assert ev_none[72] == CHARGE_W


def test_outlook_without_plan_and_without_week_series_is_zero():
    t_end = datetime(2026, 12, 17, 12, 0).timestamp()
    ogrid = _outlook_grid(t_end)
    assert np.all(eng.ev_outlook_series({}, None, ogrid) == 0.0)
    assert np.all(eng.ev_outlook_series({"plan": []}, {"grid": ogrid - 7 * DAY}, ogrid) == 0.0)
    assert np.all(eng.ev_outlook_series(None, None, ogrid) == 0.0)   # evx may be missing entirely


class _St:
    def __init__(self, s, attrs=None):
        self.state, self.attributes = str(s), dict(attrs or {})


class Host(eng.EngineCore):
    """EngineCore with dict states and a fixed cfg (no Home Assistant, no fitted model)."""

    def __init__(self, states, cfg):
        self.states_ = dict(states)
        self.cfg = cfg
        self.house = {"zones": [], "rooms": [], "uncontrolled": []}

    def _st(self, e):
        v = self.states_.get(e)
        return None if v is None else (v if isinstance(v, _St) else _St(v))


def test_house_parts_reads_power_then_entity_then_plan():
    hp = _St("2000")
    # only 'entity' configured (the pre-1.35 AppDaemon import maps ev_power here): the car power must
    # be seen — before, _house_parts read only 'power' and the EV load leaked into the base load
    h = Host({"sensor.hp": hp, "sensor.ev": _St("11000")},
             {"hp_power": "sensor.hp", "extras": {"ev": {"entity": "sensor.ev"}}})
    assert h._house_parts(h.cfg) == (2000.0, 11000.0)
    # kW entities are scaled to W
    h = Host({"sensor.hp": hp, "sensor.ev": _St("11", {"unit_of_measurement": "kW"})},
             {"hp_power": "sensor.hp", "extras": {"ev": {"entity": "sensor.ev"}}})
    assert h._house_parts(h.cfg) == (2000.0, 11000.0)
    # only 'plan' configured
    h = Host({"sensor.hp": hp, "sensor.ev": _St("11000")},
             {"hp_power": "sensor.hp", "extras": {"ev": {"plan": "sensor.ev"}}})
    assert h._house_parts(h.cfg) == (2000.0, 11000.0)
    # 'power' wins over 'entity'
    h = Host({"sensor.hp": hp, "sensor.ev_p": _St("5000"), "sensor.ev_e": _St("11000")},
             {"hp_power": "sensor.hp",
              "extras": {"ev": {"power": "sensor.ev_p", "entity": "sensor.ev_e"}}})
    assert h._house_parts(h.cfg) == (2000.0, 5000.0)
    # nothing configured: 0, as before
    h = Host({"sensor.hp": hp}, {"hp_power": "sensor.hp", "extras": {"ev": {"soc": "sensor.soc"}}})
    assert h._house_parts(h.cfg) == (2000.0, 0.0)


def test_ring_sources_ev_from_power():
    h = Host({}, {"extras": {"ev": {"power": "sensor.ev"}}})
    assert h._ring_sources().get("ev") == ("sensor.ev", None)
    h = Host({}, {"extras": {"ev": {"entity": "sensor.ev"}}})       # regression: entity still works
    assert h._ring_sources().get("ev") == ("sensor.ev", None)
    h = Host({}, {"extras": {"ev": {"soc": "sensor.soc"}}})          # soc alone: no power source
    assert "ev" not in h._ring_sources()


def test_live_ev_w_from_power():
    states = {"sensor.ev": "11000", "sensor.soc": "55"}

    def get_state(e, attribute=None):
        return states.get(e)

    cfg = {"extras": {"ev": {"power": "sensor.ev", "soc": "sensor.soc"}}}
    live = live_mod.build_live(cfg, [], get_state, True, now=1700000000)
    assert live.get("ev_w") == 11000.0        # before: only entity/plan were read, power was ignored
    assert live.get("ev_soc") == 55.0
    cfg = {"extras": {"ev": {"entity": "sensor.ev"}}}               # regression: entity still works
    assert live_mod.build_live(cfg, [], get_state, True, now=1700000000).get("ev_w") == 11000.0


def test_week_spec_records_ev_from_power():
    house = {"zones": [], "rooms": [], "uncontrolled": []}
    cfg = {"rooms": [], "extras": {"ev": {"power": "sensor.ev"}}}
    spec = {k: e for k, e, _m in week_mod.week_spec(cfg, house)}
    assert spec.get("ev") == "sensor.ev"      # before: only entity/plan fed the week dataset
    cfg = {"rooms": [], "extras": {"ev": {"entity": "sensor.ev"}}}
    spec = {k: e for k, e, _m in week_mod.week_spec(cfg, house)}
    assert spec.get("ev") == "sensor.ev"


def _ev_check(out):
    return next((c for c in out if c["id"] == "ev_plan"), None)


def test_health_flags_an_ev_without_a_charge_plan():
    def get_state(e, attribute=None):
        return "0" if attribute is None else None     # exists, but no forecast attribute

    # plan sensor without a forecast attribute and no measured power source: the outlook stays blind
    out = []
    health.electric_checks(out, {"extras": {"ev": {"plan": "sensor.ev_charger_power"}}}, get_state, {}, {})
    c = _ev_check(out)
    assert c is not None and c["status"] == "warn", out
    # with a measured power sensor the week-profile fallback is active: info, not warn
    out = []
    health.electric_checks(out, {"extras": {"ev": {"plan": "sensor.x", "power": "sensor.ev"}}},
                            get_state, {}, {})
    c = _ev_check(out)
    assert c is not None and c["status"] == "info", out
    # HeatMind plans itself with a 'current' entity: no flag
    out = []
    health.electric_checks(out, {"extras": {"ev": {"current": "number.charger"}}}, get_state, {}, {})
    assert _ev_check(out) is None, out
    # a HAEO plan sensor with a forecast attribute: no flag
    def get_state_fc(e, attribute=None):
        return [{"time": "2026-12-18T02:00:00+01:00", "value": 11.0}] if attribute == "forecast" else "0"
    out = []
    health.electric_checks(out, {"extras": {"ev": {"plan": "sensor.haeo_ev"}}}, get_state_fc, {}, {})
    assert _ev_check(out) is None, out
    # no EV configured at all: no flag
    out = []
    health.electric_checks(out, {}, get_state, {}, {})
    assert _ev_check(out) is None, out


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn()
        print(f"  ok {name}")
