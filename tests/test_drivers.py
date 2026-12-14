"""Battery drivers (1.10): one schedule, three inverter shapes.

Run:  python3 tests/test_drivers.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from moprecont import drivers as dr  # noqa: E402

def _t0():
    # 14:00 local, computed when the test runs (another test module may change TZ at import)
    return time.mktime((2026, 12, 15, 14, 0, 0, 0, 0, -1))


def _sched(rows, t0=None, dt=3600):
    t0 = _t0() if t0 is None else t0
    """rows: (p, soc_end, grid) per hour."""
    return {"t": [t0 + k * dt for k in range(len(rows))], "dt": [dt] * len(rows),
            "p": [r[0] for r in rows], "soc": [r[1] for r in rows], "floor": [20.0] * len(rows),
            "grid": [r[2] for r in rows]}


# 14-17 hold at 60, 17-20 discharge to 30, 20-02 hold, 02-05 grid charge to 90, 05-14 hold
DAY = [(0, 60, 500)] * 3 + [(-2000, 50, 0), (-2000, 40, 0), (-2000, 30, 0)] + [(0, 30, 300)] * 6 + \
      [(3000, 60, 3500), (3000, 75, 3500), (3000, 90, 3500)] + [(0, 90, 400)] * 9


def test_segments_and_slots():
    sp = dr.slot_plan(_sched(DAY), 6, 60.0, now=_t0() + 60, max_charge_w=3000, max_discharge_w=8000)
    s = sp["slots"]
    assert len(s) == 6
    starts = [x["start"] for x in s]
    assert starts == sorted(starts)                          # ascending time of day
    by = {x["start"]: x for x in s}
    assert by["02:00"]["grid"] and by["02:00"]["soc"] == 90 and by["02:00"]["charge_w"] == 3000
    assert by["17:00"]["action"] == "discharge" and by["17:00"]["soc"] == 30 and by["17:00"]["power"] == 2000
    assert by["14:00"]["action"] == "hold" and by["14:00"]["power"] == 0 and by["14:00"]["soc"] == 60
    assert s[sp["now"]]["start"] == "14:00"                  # the slot running now


def test_more_segments_than_slots_merge_shortest():
    rows = []
    for k in range(24):     # alternating 1 h charge / hold / discharge -> 24 segments
        rows.append([(2000, 50 + k, 2500), (0, 50 + k, 0), (-1000, 50 + k, 0)][k % 3])
    sp = dr.slot_plan(_sched(rows), 6, 50.0, now=_t0() + 60)
    assert len(sp["slots"]) == 6 and len({x["start"] for x in sp["slots"]}) == 6
    assert sp["slots"][sp["now"]]["start"] == "14:00"        # the running segment is never merged away


def test_keep_start_writes_nothing_new():
    a = dr.slot_plan(_sched(DAY), 6, 60.0, now=_t0() + 60)
    # a quarter later the plan is the same but starts at the next quarter: same slots
    later = _sched(DAY[:], t0=_t0())
    b = dr.slot_plan(later, 6, 60.0, now=_t0() + 960, keep=a["current"])
    assert a["slots"] == b["slots"]


def test_reserve():
    sch = _sched(DAY)
    assert dr.reserve_target(sch, 60.0, now=_t0() + 60) == {"reserve": 60, "grid": False, "action": "hold"}
    assert dr.reserve_target(sch, 55.0, now=_t0() + 3 * 3600 + 60) == {"reserve": 20, "grid": False, "action": "discharge"}
    assert dr.reserve_target(sch, 30.0, now=_t0() + 12 * 3600 + 60) == {"reserve": 60, "grid": True, "action": "charge_grid"}


def test_solar_charge_is_not_grid():
    rows = [(1500, 70, -800)] * 4 + [(0, 70, 0)] * 20
    sp = dr.slot_plan(_sched(rows), 6, 64.0, now=_t0() + 60)
    cur = sp["slots"][sp["now"]]
    assert cur["action"] == "charge" and not cur["grid"] and cur["soc"] == 70


def test_discharge_target_uses_the_floor_where_it_ends():
    sch = _sched([(-1000, 80 - 2 * k, 0) for k in range(12)] + [(0, 56, 0)] * 12)
    sch["floor"] = [85.0] * 3 + [50.0] * 21          # evening reserve first, lower later
    sch["soc"][0:3] = [90, 88, 86]
    sp = dr.slot_plan(sch, 6, 92.0, now=_t0() + 60)
    cur = sp["slots"][sp["now"]]
    assert cur["action"] == "discharge" and cur["soc"] == 58, cur          # ends at 58 %, not the 85 % evening floor


def test_empty():
    assert dr.slot_plan(None, 6, 50.0) is None and dr.reserve_target({}, 50.0) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
