"""EV smart charging (moprecont.evcharge): done by the ready-by time, cheapest quarters, minimum
charge now, solar first, opportunistic cheap charging, learned speed."""
from datetime import datetime, timezone

import numpy as np

from moprecont import evcharge as ev

UTC = timezone.utc
MON_22 = datetime(2026, 12, 14, 22, 0, tzinfo=UTC).timestamp()      # Monday 22:00


def _s(**kw):
    base = {"ev_capacity_kwh": 75.0, "ev_eta": 0.9, "ev_max_a": 16, "ev_min_a": 6, "ev_phases": 3,
            "ev_volt": 230, "ev_target_pct": 90, "ev_min_pct": 30, "ev_opp_pct": 70, "ev_opp_price": 0.16,
            "ev_ready": "07:30", "ev_days": [True] * 5 + [False] * 2}
    base.update(kw)
    return ev.settings(base)


def _prices(t0, H=48, night=0.20, day=0.35, cheap_hours=(2, 3, 4)):
    out = []
    for h in range(H):
        hod = datetime.fromtimestamp(t0 + h * 3600, UTC).hour
        out.append(night if hod in cheap_hours else day)
    return np.array(out)


def _charged_kwh(p):
    return sum(st["w"] for st in p["steps"]) * 900 / 3600 / 1000


def test_done_by_ready_time_in_the_cheapest_quarters():
    s = _s()
    p = ev.plan(MON_22, 70, True, _prices(MON_22), MON_22, s, tz=UTC)
    ready = datetime.fromtimestamp(p["ready_t"], UTC)
    assert (ready.hour, ready.minute, ready.weekday()) == (7, 30, 1)       # Tuesday 07:30
    need = 20 * 75 / 100 / 0.9
    assert abs(p["need_kwh"] - need) < 0.01
    assert _charged_kwh(p) >= need - 1e-6
    deadline = p["ready_t"] - 1800
    on = [st for st in p["steps"] if st["a"] > 0]
    assert all(st["t"] + 900 <= deadline for st in on)
    hours = {datetime.fromtimestamp(st["t"], UTC).hour for st in on}
    assert hours <= {2, 3, 4} and p["amps_now"] == 0                       # waits for the cheap hours


def test_deadline_wins_over_price_when_time_is_short():
    s = _s()
    t = datetime(2026, 12, 15, 3, 0, tzinfo=UTC).timestamp()                 # Tuesday 03:00, ready 07:30
    p = ev.plan(t, 40, True, _prices(t, cheap_hours=()), t, s, tz=UTC)
    need = 50 * 75 / 100 / 0.9                                               # ~41.7 kWh, 11 kW -> ~3.8 h
    assert _charged_kwh(p) >= min(need, 11.04 * 4.0) - 0.5
    assert p["amps_now"] == 16


def test_below_minimum_charges_now_then_waits():
    s = _s()
    p = ev.plan(MON_22, 20, True, _prices(MON_22), MON_22, s, tz=UTC)
    assert p["amps_now"] == 16 and "minimum" in p["reason"]
    # 10 % at ~0.83 kWh/% = 8.3 kWh -> 4 quarters at 11 kW; then the rest in the cheap hours
    assert [st["a"] for st in p["steps"][:3]] == [16, 16, 16]


def test_not_connected_or_off_or_unknown():
    s = _s()
    for args, why in (((MON_22, 50, False), "not connected"), ((MON_22, None, True), "unknown")):
        p = ev.plan(*args, _prices(MON_22), MON_22, s, tz=UTC)
        assert p["amps_now"] == 0 and why in p["reason"]
    p = ev.plan(MON_22, 50, True, _prices(MON_22), MON_22, _s(ev_mode="off"), tz=UTC)
    assert p["amps_now"] == 0 and _charged_kwh(p) == 0


def test_mode_now_charges_to_target_at_once():
    p = ev.plan(MON_22, 80, True, _prices(MON_22), MON_22, _s(ev_mode="now"), tz=UTC)
    assert p["amps_now"] == 16 and abs(_charged_kwh(p) - 10 * 0.75 / 0.9) < 2.8


def test_solar_surplus_first_and_solar_mode_waits_for_the_latest_start():
    t = datetime(2026, 12, 15, 9, 0, tzinfo=UTC).timestamp()                 # Tuesday 09:00 -> Wed 07:30
    sur = np.zeros(48)
    sur[2:6] = 6000.0                                                        # 11:00-15:00, 6 kW spare
    s = _s(ev_mode="solar", ev_opp_pct=0)
    p = ev.plan(t, 60, True, _prices(t), t, s, surplus_w=sur, sell_h=np.full(48, 0.05), tz=UTC)
    solar = [st for st in p["steps"] if st["why"] == "solar surplus"]
    assert solar and all(abs(st["a"] - 6000 / 690) < 0.1 for st in solar)
    grid = [st for st in p["steps"] if st["a"] > 0 and st["why"] != "solar surplus"]
    assert grid and min(st["t"] for st in grid) >= p["start_t"] - 900       # grid only near the end
    assert _charged_kwh(p) >= p["need_kwh"] - 1e-6


def test_car_target_caps_the_target():
    p = ev.plan(MON_22, 80, True, _prices(MON_22), MON_22, _s(), car_target_pct=85, tz=UTC)
    assert abs(p["need_kwh"] - 5 * 0.75 / 0.9) < 0.01


def test_opportunistic_cheap_quarters_and_price_cap():
    t0 = MON_22
    pr = _prices(t0, night=0.10, cheap_hours=(2,))
    p = ev.plan(t0, 50, True, pr, t0, _s(ev_days=[False] * 7), tz=UTC)      # no ready-by at all
    on = {datetime.fromtimestamp(st["t"], UTC).hour for st in p["steps"] if st["a"] > 0}
    assert on == {2} and p["ready_t"] is None
    p2 = ev.plan(t0, 50, True, pr, t0, _s(ev_days=[False] * 7, ev_price_cap=0.05), tz=UTC)
    assert _charged_kwh(p2) == 0


def test_ready_days_skip_the_weekend():
    s = _s()
    fri_22 = datetime(2026, 12, 18, 22, 0, tzinfo=UTC).timestamp()
    r = datetime.fromtimestamp(ev.next_ready(fri_22, s, UTC), UTC)
    assert r.weekday() == 0 and (r.hour, r.minute) == (7, 30)


def test_learning_the_speed():
    st = {}
    s = _s()
    t = 0.0
    soc = 50.0
    for k in range(13):                     # 3 h at 11 kW, the car gains 1 % per 0.80 kWh
        ev.learn(st, t, soc, 11000.0, 16)
        t += 900
        soc += 11000 * 0.25 / 1000 / 0.80
    kpp, full = ev.speed(st, s)
    assert abs(kpp - 0.80) < 0.03 and st["n"] >= 3
    assert abs(full - 11000) < 1
    # driving lowers the charge level: the reference restarts, nothing silly is learned
    ev.learn(st, t, 30.0, 0.0, 0)
    assert abs(ev.speed(st, s)[0] - kpp) < 1e-9


def test_hourly_w_for_the_battery():
    p = ev.plan(MON_22, 70, True, _prices(MON_22), MON_22, _s(), tz=UTC)
    h = ev.hourly_w(p, MON_22, 36)
    assert abs(h.sum() / 1000 - _charged_kwh(p)) < 1e-6


# ---------------------------------------------------------------------------- in the engine
def _host(states):
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_battery_engine import Host
    return Host(states)


EVCFG = {"current": "number.charger_current", "soc": "sensor.car_soc", "connected": "sensor.cable",
         "power": "sensor.charger_power", "car_target": "sensor.car_target", "capacity_kwh": 75}


def _grid(now, n=144):
    import time
    return np.arange(n) * 900.0 + now // 900 * 900


def test_engine_block_plans_and_commands_only_with_control_on():
    import time
    now = time.time()
    st = {"number.charger_current": "0", "sensor.car_soc": "20", "sensor.cable": "vehicle_connected",
          "sensor.charger_power": ("0", {"unit_of_measurement": "W"}), "sensor.car_target": "90",
          "switch.mpc_heating_ev_control": "off", "select.mpc_heating_ev_mode": "cheapest",
          "number.mpc_heating_ev_min": "30", "time.mpc_heating_ev_ready": "07:30:00"}
    h = _host(st)
    g = _grid(now)
    blk = h._ev_charge({}, EVCFG, {"price": np.full(len(g), 0.3)}, g)
    assert blk["charge"]["amps_now"] == 16 and "minimum" in blk["charge"]["reason"]
    assert blk["cmd"] is None and blk["connected"] is True
    assert blk["plan"][0]["w"] > 0 and len(blk["plan"]) == 37
    h.states_["switch.mpc_heating_ev_control"] = "on"
    blk = h._ev_charge({}, EVCFG, {"price": np.full(len(g), 0.3)}, g)
    assert blk["cmd"] == {"entity": "number.charger_current", "amps": 16}


def test_engine_block_cable_only_is_not_connected_and_days_from_switches():
    import time
    now = time.time()
    st = {"number.charger_current": "16", "sensor.car_soc": "50", "sensor.cable": "cable_only",
          "switch.mpc_heating_ev_control": "on"}
    for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"):
        st[f"switch.mpc_heating_ev_day_{d}"] = "off"
    h = _host(st)
    g = _grid(now)
    blk = h._ev_charge({}, EVCFG, {"price": np.full(len(g), 0.3)}, g)
    assert blk["connected"] is False and blk["cmd"]["amps"] == 0
    assert h._ev_settings(EVCFG)["ev_days"] == [False] * 7
