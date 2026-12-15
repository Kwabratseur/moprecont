"""Where the electricity goes: flows, links, today's kWh and the 48 h history (1.12).

Run:  python3 tests/test_energyflow.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import energyflow as ef  # noqa: E402


def _t0():
    return time.mktime((2026, 12, 15, 10, 0, 0, 0, 0, -1))


def test_flows_balance():
    f = ef.flows(2956, battery_w=-1941, solar_w=0, hp_w=1200, car_w=0)
    assert f["house"] == 4897 and f["rest"] == 3697
    # meters that lag: heat pump + car above the house are scaled, the rest is never negative
    f = ef.flows(1000, battery_w=0, hp_w=900, car_w=600)
    assert abs(f["heat_pump"] + f["car"] - 1000) < 1e-6 and f["rest"] == 0
    assert ef.flows(None) is None


def test_links_add_up_per_source_and_use():
    # sun 3 kW, house rest 1 kW, battery charging 1.5 kW, export 0.5 kW
    f = ef.flows(-500, battery_w=1500, solar_w=3000)
    lk = ef.links(f)
    assert abs(sum(lk.values()) - 3000) < 1e-6
    assert abs(lk["solar>battery"] - 1500) < 1e-6 and abs(lk["solar>export"] - 500) < 1e-6
    assert not any(k.startswith("grid>") for k in lk)
    # evening: battery covers the car and the house, the grid tops up
    f = ef.flows(2000, battery_w=-8000, hp_w=0, car_w=10000)
    lk = ef.links(f)
    assert abs(lk["battery>car"] + lk["grid>car"] - 10000) < 1e-6
    assert "battery>battery" not in lk and "grid>export" not in lk


def test_record_integrates_today_and_buckets():
    tr, t = {}, _t0()
    for k in range(13):                       # an hour at 5 minutes: 1 kW from the grid to the house
        ef.record(tr, ef.flows(1000), {"soc": 50.0, "plan_w": 0}, now=t + 300 * k)
    b = ef.block(tr)
    assert abs(b["today"]["kwh"]["grid>rest"] - 1.0) < 1e-6
    assert b["hist"]["t"][:4] == [int(t), int(t) + 900, int(t) + 1800, int(t) + 2700]
    assert b["hist"]["rest"][0] == 1000 and b["hist"]["soc"][0] == 50.0
    # a gap of hours (HA down) is not integrated
    ef.record(tr, ef.flows(1000), now=t + 3600 + 5 * 3600)
    assert abs(ef.block(tr)["today"]["kwh"]["grid>rest"] - 1.0) < 1e-6


def test_new_day_and_48h_window():
    tr, t = {}, _t0()
    ef.record(tr, ef.flows(500), now=t)
    ef.record(tr, ef.flows(500), now=t + 86400)
    assert ef.block(tr)["today"]["date"] != time.strftime("%Y-%m-%d", time.localtime(t))
    for k in range(0, 3 * 86400, 900):
        ef.record(tr, ef.flows(500), now=t + 86400 + 900 + k)
    assert len(tr["hist"]["t"]) <= 48 * 4 + 1


def test_expected_soc_from_the_kept_schedule():
    t = _t0()
    kept = ef.keep_schedule({"t": [t, t + 900, t + 1800], "dt": [900, 900, 3600], "p": [0, 0, 0],
                             "soc": [50.0, 45.0, 45.0], "floor": [20.0, 21.0, 22.0]}, 52.0, t)
    assert ef.expected_soc(kept, t + 450) == (51.0, 20.0)
    s, fl = ef.expected_soc(kept, t + 900 + 450)
    assert abs(s - 47.5) < 1e-9 and fl == 21.0
    assert ef.expected_soc(kept, t + 9000) is None and ef.expected_soc(None, t) is None
    assert ef.keep_schedule(None, 50, t) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
