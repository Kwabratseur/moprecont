"""The queue: tests start one after another by themselves, in order, and one that fails does not hold up the rest."""
import threading
import time

import pytest

from test_library import call, get, server, until  # noqa: F401  (fixture)

from bench.waiting import MOST, QueueError, Waiting


def queue(**more):
    began, busy, failed = [], {"a": False, "b": False}, []

    def start(kind):
        def go(order, name):
            if order == "bad":
                raise ValueError("no such house")
            busy[kind] = True
            began.append((kind, order, name))
        return go
    q = Waiting({k: (lambda k=k: not busy[k]) for k in busy}, {k: start(k) for k in busy}, lambda item, error: failed.append((item["order"], error)), every=.01, **more)
    return q, began, busy, failed


def soon(look):
    until(look, 5)


def test_one_of_each_kind_at_a_time_in_order():
    q, began, busy, _ = queue()
    busy["a"] = True
    q.add("a", [(1, "one", "x"), (2, "", "y")])
    q.add("b", [(3, "three", "z")])
    soon(lambda: began == [("b", 3, "three")])
    assert [(i["kind"], i["what"], i["name"]) for i in q.list()] == [("a", "x", "one"), ("a", "y", "")] and "order" not in q.list()[0]
    busy["a"] = False
    soon(lambda: ("a", 1, "one") in began)
    time.sleep(.05)
    assert len(began) == 2                                       # the second one of a waits for the first
    busy["a"] = False
    soon(lambda: len(began) == 3 and not q.list())
    soon(lambda: q.thread is None)
    busy["a"] = False
    q.add("a", [(4, "", "")])                                    # and it starts again after it was empty
    soon(lambda: began[-1] == ("a", 4, ""))


def test_a_test_that_cannot_start_is_told_and_the_next_one_goes():
    q, began, _, failed = queue()
    q.add("a", [("bad", "", ""), (2, "", "")])
    soon(lambda: began == [("a", 2, "")])
    assert failed == [("bad", "no such house")]


def test_taking_away_and_closing():
    q, began, busy, _ = queue()
    busy["a"] = True
    first, second, third = q.add("a", [(1, "", ""), (2, "", ""), (3, "", "")])
    assert q.remove(second) == 1 and q.remove(second) == 0 and [i["id"] for i in q.list()] == [first, third]
    with pytest.raises(QueueError):
        q.add("a", [(i, "", "") for i in range(MOST)])
    with pytest.raises(QueueError):
        q.add("c", [(1, "", "")])
    q.close()
    busy["a"] = False
    soon(lambda: q.thread is None)
    assert began == [] and q.list() == [] and threading.active_count() < 10


def test_replays_after_each_other_through_the_server(server):  # noqa: F811
    activity = server + "/api/activity"
    get(server + "/api/restart?days=300&step_s=3600&workers=1", {})
    until(lambda: get(activity)["running"])
    for days, name in ((0.125, "short"), (0.25, "")):
        out = get(server + "/api/queue/add", {"kind": "replay", "query": f"days={days}&step_s=3600&workers=1", "name": name})
    assert [(w["kind"], w["what"], w["name"]) for w in out["waiting"]] == [("replay", 0.125, "short"), ("replay", 0.25, "")]
    gone = get(server + "/api/queue/add", {"kind": "replay", "query": "days=1&step_s=3600&workers=1"})["waiting"][-1]["id"]
    assert get(server + "/api/queue/remove", {"id": gone})["removed"] == 1
    get(server + "/api/stop", {})
    ended = until(lambda: len(get(activity)["ended"]) >= 3 and get(activity)["ended"])
    assert [(e["name"], e["status"]) for e in ended[-2:]] == [("short", "complete"), ("", "complete")] and get(activity)["waiting"] == []
    assert [e["run"]["days"] for e in ended[-2:]] == [0.125, 0.25]
    get(server + "/api/restart?days=300&step_s=3600&workers=1", {})
    until(lambda: get(activity)["running"])
    assert get(server + "/api/library/again", {"id": ended[-1]["id"], "name": "again"})["queued"] is True
    assert get(server + "/api/queue/remove", {})["removed"] == 1
    for body in ({"kind": "x"}, {"kind": "replay", "query": "days=0"}, {"kind": "boptest", "tests": []}, {"kind": "boptest", "tests": [{"config": {"testcase": "x"}}]}):
        assert call(server + "/api/queue/add", body)[0] == 400, body
    assert call(server + "/api/queue/other", {})[0] == 400
