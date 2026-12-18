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
    assert by["17:00"]["action"] == "discharge" and by["17:00"]["soc"] == 30 and by["17:00"]["power"] == 8000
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


# --- 1.12.4: sell (discharge that exports to the grid) -------------------------------

def test_action_sell_vs_discharge():
    assert dr._action(-2000, -1500) == "sell"       # battery gives more than the house uses -> export
    assert dr._action(-2000, 500) == "discharge"     # covers the house, no export
    assert dr._action(-2000, None) == "discharge"      # unknown grid -> assume load cover
    assert dr._action(-2000, -30) == "discharge"      # below the charge threshold, not a sell
    assert dr._action(3000, 3500) == "charge_grid"
    assert dr._action(1500, -800) == "charge"         # solar charge


def test_sell_slot_carries_sell_w():
    # 14:00 sell 2000 W to grid (grid -1500), 15:00 cover load only, rest hold
    rows = [(-2000, 55, -1500), (-1000, 50, 500)] + [(0, 50, 300)] * 22
    sp = dr.slot_plan(_sched(rows), 6, 60.0, now=_t0() + 60)
    cur = sp["slots"][sp["now"]]
    assert cur["action"] == "sell"
    assert cur["sell_w"] == 1500                      # the planned feed-in (W)
    assert cur["power"] > 0 and not cur["grid"]       # discharge limit set, no grid charge
    # the cover-load step is its own segment (different action); the sell slot ends at 55 %
    assert cur["soc"] == 55


def test_sell_not_merged_away_in_favour_of_hold():
    # alternating sell / hold -> sell must survive merging (it is revenue)
    rows = []
    for k in range(24):
        rows.append([(-2000, 50, -1500), (0, 50, 300)][k % 2])
    sp = dr.slot_plan(_sched(rows), 4, 55.0, now=_t0() + 60)
    acts = {x["action"] for x in sp["slots"]}
    assert "sell" in acts
    assert sp["slots"][sp["now"]]["action"] == "sell"


def test_reserve_target_sell_uses_the_floor():
    rows = [(-2000, 40, -1500)] * 4 + [(0, 40, 300)] * 20
    rt = dr.reserve_target(_sched(rows), 60.0, now=_t0() + 60)
    assert rt["action"] == "sell" and rt["grid"] is False and rt["reserve"] == 20   # floor of the segment


# --- 1.12.4: adaptive near-term slots on high uncertainty ----------------------------

def test_uncertainty_splits_near_term_into_short_slots():
    # one long discharge from 14:00 on; with high uncertainty the near term gets own slots
    rows = [(-2000, 60 - k, 500) for k in range(24)]
    sp = dr.slot_plan(_sched(rows), 6, 60.0, now=_t0() + 60, uncertainty=0.9)
    starts = [x["start"] for x in sp["slots"]]
    assert starts == sorted(starts)
    # boundaries at now+15 and now+30 (14:00 -> 14:15, 14:30 local) are present as slot starts
    assert "14:15" in starts and "14:30" in starts
    assert sp["slots"][sp["now"]]["start"] == "14:00"


def test_low_uncertainty_spreads_slots_over_the_day():
    rows = [(-2000, 60 - k, 500) for k in range(24)]
    sp = dr.slot_plan(_sched(rows), 6, 60.0, now=_t0() + 60, uncertainty=0.1)
    starts = [x["start"] for x in sp["slots"]]
    assert "14:15" not in starts and "14:30" not in starts     # no forced near-term cuts
    assert len(starts) == 6


def test_fit_protects_near_segments():
    # 10 tiny segments near now + long ones later; n=4, protect=3 -> the 3 near ones survive
    segs = [{"start": _t0() + k * 300, "end": _t0() + (k + 1) * 300, "action": "hold",
             "soc": 50, "floor": 20, "power": 0, "grid": 0, "soc_start": 50} for k in range(10)]
    out = dr._fit(segs, 4, protect=3)
    assert len(out) == 4
    assert [g["start"] for g in out[:3]] == [segs[0]["start"], segs[1]["start"], segs[2]["start"]]


def _late_schedule(t0):
    rows = []
    for k in range(96):
        if k == 0:
            rows.append((-2328, 21.2, 9100))
        elif 26 <= k < 30:
            rows.append((7000, 36.6 + (k - 26) * 5, 8000))
        else:
            rows.append((0, 21.2 if k < 26 else 60.0, 500))
    return _sched(rows, t0=t0, dt=900)


def test_keep_cannot_shorten_horizon_or_change_active_slot():
    t0 = time.mktime((2026, 12, 18, 23, 15, 0, 0, 0, -1))
    now = t0 + 13 * 60
    keep = time.mktime((2026, 12, 18, 1, 0, 0, 0, 0, -1))
    sch = _late_schedule(t0)
    for with_action in (False, True):
        kw = {"keep_action": "discharge"} if with_action else {}
        sp = dr.slot_plan(sch, 6, 23.0, now=now, keep=keep, uncertainty=0.9, **kw)
        starts = [s["start"] for s in sp["slots"]]
        assert starts == sorted(starts) and len(starts) == len(set(starts))
        assert any(s["grid"] for s in sp["slots"])
        assert sp["slots"][sp["now"]]["action"] == "discharge"
        assert sp["slots"][sp["now"]]["start"] == "23:15"
        assert sp["current"] == t0


def test_keep_rejects_a_changed_action():
    t0 = time.mktime((2026, 12, 18, 23, 15, 0, 0, 0, -1))
    sp = dr.slot_plan(_late_schedule(t0), 6, 23.0, now=t0 + 13 * 60,
                      keep=t0 - 22 * 3600, keep_action="hold", uncertainty=0.9)
    assert sp["current"] == t0
    assert sp["slots"][sp["now"]]["action"] == "discharge"


def test_active_slot_wraps_at_midnight():
    t0 = time.mktime((2026, 12, 18, 23, 30, 0, 0, 0, -1))
    rows = [(-1000, 40, 500)] * 2 + [(0, 40, 500)] * 2 + [(3000, 60, 3500)] * 2 + [(0, 60, 500)] * 90
    sp = dr.slot_plan(_sched(rows, t0=t0, dt=900), 6, 40.0, now=t0 + 2 * 900 + 60,
                      keep=t0, keep_action="discharge")
    assert sp["slots"][sp["now"]]["start"] == "00:00"
    assert sp["slots"][sp["now"]]["action"] == "hold"
    assert any(s["grid"] for s in sp["slots"])


def test_future_start_is_not_rounded_into_current_slot():
    t0 = time.mktime((2026, 12, 18, 22, 59, 0, 0, 0, -1))
    rows = [(-1000, 40, 500), (3000, 60, 3500)] + [(0, 60, 500)] * 100
    sp = dr.slot_plan(_sched(rows, t0=t0, dt=300), 3, 40.0, now=t0 + 223, step_min=5)
    assert sp["slots"][sp["now"]]["start"] == "22:55"
    assert sp["slots"][sp["now"]]["action"] == "discharge"
    assert any(s["start"] == "23:05" for s in sp["slots"])


def test_duplicate_daily_start_keeps_current_action():
    t0 = time.mktime((2026, 12, 18, 23, 15, 30, 0, 0, -1))
    end = t0 + 24 * 3600 - 30
    sch = {"t": [t0, end], "dt": [end - t0, 900], "p": [-1000, 3000],
           "soc": [40, 60], "floor": [20, 20], "grid": [500, 3500]}
    sp = dr.slot_plan(sch, 6, 40.0, now=t0 + 60, step_min=5)
    starts = [s["start"] for s in sp["slots"]]
    assert len(starts) == len(set(starts)) and starts == sorted(starts)
    assert sp["slots"][sp["now"]]["action"] == "discharge"
    assert sp["current"] == t0


def test_fit_handles_one_slot_and_excess_protection():
    segs = [{"start": _t0() + k * 300, "end": _t0() + (k + 1) * 300, "action": "hold",
             "soc": 50, "floor": 20, "power": 0, "grid": 0, "soc_start": 50} for k in range(4)]
    assert len(dr._fit(segs, 1, protect=3)) == 1
    assert len(dr._fit(segs, 2, protect=3)) == 2
    sp = dr.slot_plan(_sched(DAY), 1, 60.0, now=_t0() + 60, uncertainty=0.9)
    assert len(sp["slots"]) == 1 and sp["now"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
