"""The heating water as a store of heat: learned from warming up and cooling down, shown in the balance."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import heatflows, heating_water as cv, network
from moprecont import plan as plan_mod
from moprecont.core import mpc_core as mc

LITRES, U, ROOM = 150, 137.0, 21.0


def house(hours, tap=None, period=4.0, seed=1):
    """(time, water °C as a sensor rounds it, W made, W given off, tap) per minute: 8 kW for half an hour, then nothing."""
    rng, T, C, out = np.random.default_rng(seed), 24.0, LITRES * 4186.0, []
    for k in range(int(hours * 60)):
        h, now = k / 60, 1_800_000_000 + k * 60
        made, taps = 8000.0 if h % period < 0.5 else 0.0, bool(tap and tap[0] <= h < tap[1])
        gives = U * max(T - ROOM, 0.0)
        T += ((0.0 if taps else made) - gives) * 60 / C
        out.append((now, 55.0 if taps else float(round(T)), made * float(rng.uniform(.95, 1.05)), gives, taps))
    return out


def follow(rows, track=None):
    track, memory, seen = {} if track is None else track, [], []
    for now, t, made, gives, tap in rows:
        cv.sample(track, memory, now, t, made, ROOM, tap)
        seen.append((cv.heat(track, now, t, ROOM, tap), gives))
    return track, seen


def test_it_learns_how_much_water_there_is_and_what_it_gives():
    track, seen = follow(house(24))
    known = cv.learned(track)
    assert known["litres"] == pytest.approx(LITRES, rel=.12) and known["u"] == pytest.approx(U, rel=.1)
    assert seen[60][0] is None and seen[-1][0] is not None                       # nothing is said before it is learned
    last = [(a, b) for a, b in seen[-480:]]
    assert np.mean([abs(a - b) for a, b in last]) < 120                          # W, with a sensor that shows whole degrees
    assert sum(a for a, _ in last) == pytest.approx(sum(b for _, b in last), rel=.08)
    assert json.loads(json.dumps(track)) == track                                # it is kept over a restart


def test_making_hot_water_does_not_disturb_it():
    track, _ = follow(house(24))
    before = cv.learned(track)
    rows = house(24, tap=(5.0, 6.0))
    shift = rows[-1][0] - rows[0][0] + 60
    track, seen = follow([(t + shift, *rest) for t, *rest in rows], track)
    during = seen[5 * 60 + 5:6 * 60]
    assert all(a == pytest.approx(b, abs=250) for a, b in during)                # not 137 W/K times a tank of 55 °C
    assert cv.learned(track)["litres"] == pytest.approx(before["litres"], rel=.1)


@pytest.mark.parametrize("rows", [
    [(1_800_000_000 + 60 * k, 21.0, 0.0, 0.0, False) for k in range(900)],       # summer: the water is as warm as the rooms
    [(1_800_000_000 + 60 * k, 35.0, 1918.0, 0.0, False) for k in range(900)],    # steady: C cannot be known
    [(1_800_000_000 + 7200 * k, 30.0 + k % 2, 0.0, 0.0, False) for k in range(200)],
], ids=["summer", "steady", "gaps"])
def test_it_stays_silent_when_it_cannot_know(rows):
    track, seen = follow(rows)
    assert cv.learned(track) is None and all(a is None for a, _ in seen)


def test_missing_readings_are_no_readings():
    memory, track = [], {}
    cv.sample(track, memory, 1000, None, 0.0, ROOM)
    cv.sample(track, memory, 1100, 30.0, None, ROOM)
    assert memory == [] and cv.heat(track, 1100, 30.0, ROOM) is None and cv.learned(None) is None


def test_the_rooms_get_no_more_than_what_was_unexplained():
    assert cv.per_room([300, -50, 100], 1000) == [300, 0, 100]
    assert cv.per_room([300, -50, 100], 200) == pytest.approx([150, 0, 50])
    assert cv.per_room([300, 100], -5) == [0, 0] and cv.per_room([-3, 0], 500) == [0, 0]


def test_the_balance_and_the_rooms_name_the_heating_water():
    p, rooms = mc.default_params(), [{"id": f"r{i}", "name": f"Room {i}"} for i in range(mc.NZ)]
    temps = {r["id"]: 21.0 for r in rooms}
    b = heatflows.compute(mc, p, rooms, temps, 5.0, gains={"heating": 1000, "water": 900, "electric": 200})
    assert b["gain_heating"] == 1000 and b["gain_water"] == 900
    assert {s["name"]: s["w"] for s in b["sources"]}["Verwarmingswater"] == 900 and sum(s["w"] for s in b["sources"]) == 1200
    est = plan_mod.mc.Estimator(p)
    est.init(np.full(mc.NZ, 21.0))
    est.x[mc.NX:] = [400.0] + [0.0] * (mc.NZ - 1)
    inputs = {"T_o": 5.0, "S": 0.0, "I": 200.0, "Qv": 60.0}
    nodes = network.build_network(mc, p, dict(mc.DEFAULT_PLANT), est, inputs, rooms, water=250)["nodes"]
    assert nodes[0]["inputs"]["storing (Kalman)"] == 150 and nodes[0]["inputs"]["verwarmingswater"] == 250
    assert all("verwarmingswater" not in n["inputs"] for n in nodes[1:mc.NZ])
