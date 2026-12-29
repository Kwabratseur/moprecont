"""Local replay UI and control API.

    moprecont-replay --days 7 --workers 2
    python3 -m bench.serve --data /tmp/moprecont-replay --no-start

The server binds to loopback only. Runtime files live outside the installed package;
only the UI, replay feed, report and documented API routes are served.
"""
import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from bench.boptest_ui import BOPTEST_ARGUMENT_KEYS, BoptestJobs, BoptestUIError
from bench.ha_source import FILES as HA_FILES, HAError, HomeAssistant
from bench import app_settings, extensions, houses
from bench.house_ui import FILES as HOUSE_FILES, HouseBook, HouseRunner
from bench.library import KEEP_S, Library, LibraryError, now, reason
from bench.mcp_common import DEFAULT_DATA as MCP_DEFAULT_DATA
from bench.runtime import replay_command
from bench import run_pages, share
from bench.scenarios import list_scenarios
from bench.waiting import QueueError, Waiting
from bench.what_if_ui import WhatIfs
from moprecont import __version__, simcase

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.dirname(os.path.abspath(__file__))
UI = os.path.join(BENCH, "replay_live.html")
DEFAULT_DATA = os.environ.get("MOPRECONT_REPLAY_DIR") or str(Path.home() / ".moprecont" / "replay")
RUNTIME = DEFAULT_DATA
GOALS = os.path.join(RUNTIME, "goals.json")
LIVE = os.path.join(RUNTIME, "live.jsonl")
OUT = os.path.join(RUNTIME, "replay_year.json")
LOG = os.path.join(RUNTIME, "replay_year.log")
CLOG = os.path.join(RUNTIME, "control.log")
BOPTEST = None
HOUSE = None
HA = None
BOOK = None
LIBRARY = None
WHATIF = None
EXTRAS = {}                                  # tabs from other packages (bench/extensions.py)
SETTINGS = None
MCP = None                                   # the server of the app, when the app started it (bench/desktop_app.py)
QUEUE = None
APP = os.path.join(BENCH, "app.html")
HOUSES_UI = os.path.join(BENCH, "houses.html")
LIBRARY_UI = os.path.join(BENCH, "library.html")
WHATIF_UI = os.path.join(BENCH, "whatif.html")
SETTINGS_UI = os.path.join(BENCH, "settings.html")
MOMENTS_UI = os.path.join(BENCH, "moments.html")


def dashboard():
    """The HeatMind pages (Diorama, control) of heatmind-dashboard, where bench.get_dashboard put them."""
    places = [os.environ.get("MOPRECONT_DASHBOARD"), os.path.join(BENCH, "web", "heatmind-dashboard.js"),
              os.path.join(RUNTIME, "heatmind-dashboard.js")]
    return next((p for p in places if p and os.path.isfile(p)), places[1])



def configure(data_dir):
    global RUNTIME, GOALS, LIVE, OUT, LOG, CLOG
    RUNTIME = os.path.abspath(os.path.expanduser(data_dir))
    os.makedirs(RUNTIME, exist_ok=True)
    GOALS = os.path.join(RUNTIME, "goals.json")
    LIVE = os.path.join(RUNTIME, "live.jsonl")
    OUT = os.path.join(RUNTIME, "replay_year.json")
    LOG = os.path.join(RUNTIME, "replay_year.log")
    CLOG = os.path.join(RUNTIME, "control.log")


def read_case():
    try:
        with open(GOALS) as f:
            raw = json.load(f)
    except FileNotFoundError:
        return simcase.default_case()
    return simcase.normalize_case(raw)


def write_case(case):
    temporary = GOALS + ".tmp"
    with open(temporary, "w") as f:
        json.dump(case, f, indent=1)
    os.replace(temporary, GOALS)


def case_response(case):
    out = {"ok": True, "case": case, "goals": simcase.legacy_goals(case),
           "profiles": simcase.profiles(), "scenarios": list_scenarios(), "controls": simcase.case_controls()}
    if BOOK is not None and BOOK.chosen():         # without a chosen house the replay has its own four rooms
        house = BOOK.current()
        out["house"] = {"name": house["name"], "battery": bool(house["battery_kwh"]), "car": bool(house["car_kwh"]),
                        "rooms": [{"id": houses.slug(r["name"]), "name": r["name"], "heated": r["heated"], "wish": r["wish"]}
                                  for r in houses.ordered(house)]}
    return out


def move_in(house, before=None):
    """The goals of the replay follow the rooms of a newly chosen house, and so does what HeatMind can control in it."""
    there, had = houses.devices(house), houses.devices(before) if before else {}
    with CTL.lock:
        case = read_case()
        for name in {**had, **there}:                         # what somebody switched on for a replay alone stays on
            case["devices"][name] = {**case["devices"][name], **(there.get(name) or {"enabled": False})}
        case["goals"]["setpoints"] = {r["name"]: r["wish"] for r in house["rooms"] if r["heated"]}
        ids = [houses.slug(r["name"]) for r in houses.ordered(house)]
        if case["devices"]["blinds"]["zone"] not in ids:
            case["devices"]["blinds"]["zone"] = ids[0]
        write_case(simcase.normalize_case(case))


def houses_post(action, raw):
    """use, save, delete, check, from-ha: everything the page with houses can do."""
    if action == "check":
        return BOOK.check(raw)
    if action == "save":
        return BOOK.save(raw)
    if action == "delete":
        return BOOK.delete(raw)
    if action == "from-ha":
        house, notes = houses.from_heatmind(HA.file("mpc.json"), str(raw.get("name") or "My house")[:60], HA.model())
        return {"house": house, "facts": houses.facts(house), "notes": notes}
    if action == "use":
        leave_house()
        before = BOOK.current()
        house = BOOK.use(raw)
        move_in(house, before)
        log_ctl("house", source=house["source"], rooms=len(house["rooms"]))
        if HOUSE.running():
            scenario = HOUSE.status().get("scenario")
            HOUSE.command("reset", {"scenario": scenario} if scenario in list_scenarios() else {})
        return {"house": house, "facts": houses.facts(house)}
    raise ValueError("unknown action")


# ------------------------------------------------------------------ the library: keep, follow and repeat tests
class Follow:
    """What is running and what has just ended, for the bar on every page."""
    ended = []                       # {seq, id, kind, name, status, error}
    seq = 0
    seen = (0.0, {})                 # when the BOPTEST server was asked last, and its answer
    first_day = None                 # (run id, time, day) when the MPC part of a BOPTEST test began
    lock = threading.Lock()


def ended(kind, run_id, status, name="", error=None, **more):
    try:
        run = LIBRARY.card(run_id) if run_id else None
    except LibraryError:                                            # a server with another data folder
        run_id = run = None
    with Follow.lock:
        Follow.seq += 1
        Follow.ended = [*Follow.ended[-19:], {"seq": Follow.seq, "id": run_id, "kind": kind, "status": status, "name": name, "error": error and reason(error), "run": run, **more}]


def boptest_ended(job):
    """A BOPTEST job of this page ended: give the test its name and tell the pages."""
    ids = job["run_ids"] or [job["run_id"]]
    if ids == [None]:                                               # a job that failed does not say which test it was
        fresh = [r for r in LIBRARY.list()["runs"] if r["kind"] == "boptest" and (r["created_at"] or "") >= job["created_at"]]
        ids = [max(fresh, key=lambda r: r["created_at"])["id"]] if fresh else ids
    status = "stopped" if job["status"] == "failed" and "was stopped" in (job["error"] or "") else job["status"]
    if job.get("name") and len(ids) == 1 and ids[0]:
        try:
            LIBRARY.about(ids[0], name=job["name"])
        except (OSError, LibraryError):
            pass
    ended("boptest", ids[0], status, job.get("name") or job["config"].get("testcase"), job["error"])


def keep_replay(status):
    """Store the replay that ended (the caller holds CTL.lock or is alone)."""
    test, CTL.test = CTL.test, None
    if LIBRARY is None or test is None:
        return
    settings = dict(test["settings"])
    try:
        now, then = read_case(), test["case"]                  # another month is for the next test
        if {**now, "weather": None} != {**then, "weather": None}:
            settings["goals_changed"] = True               # steered while it ran: the stored goals are those of the start
    except (OSError, ValueError):
        pass
    try:
        run_id = LIBRARY.keep_replay(LIVE, OUT, LOG, settings, test["case"], test["house"], status, test["created_at"], test["name"])
    except (OSError, ValueError) as exc:
        return log_ctl("keep_failed", error=str(exc))
    if run_id:
        card = LIBRARY.card(run_id)
        ended("replay", run_id, card["status"], test["name"], card["error"])


def watch(proc):
    """Wait for a replay to end by itself; one that is stopped or replaced is stored by ``stop_replay``."""
    code = proc.wait()
    with CTL.lock:
        if CTL.proc is proc:
            keep_replay("complete" if code == 0 and last_record(LIVE).get("done") else "failed")


def keep_twin(name=""):
    house = houses.load(os.path.join(HOUSE.dir, "house_now.json")) or BOOK.current()
    with open(HOUSE.file("twin.json"), encoding="utf-8") as fh:
        twin = json.load(fh)
    with open(HOUSE.file("states.json"), encoding="utf-8") as fh:
        states = json.load(fh)
    controls = {k: v.get("state") for k, v in states.items() if k.split(".")[0] in ("select", "number", "switch", "time")}
    return LIBRARY.keep_twin(twin, HOUSE.status(), house, controls, name)


def what_if_ended(group, jobs, error):
    """A group of variants is done: one message for all of them."""
    states = [j["state"] for j in jobs]
    status = "complete" if "complete" in states and "stopped" not in states else "stopped" if "stopped" in states else "failed"
    ended("whatif", None, status, jobs[0]["group_name"], error, group=group, count=states.count("complete"))


def settings_now():
    ha, slots = HA.status(), SETTINGS.program()["slots"]
    return {"ha": {**ha, "last": HA.last() if ha["connected"] else []}, "ai": SETTINGS.assistants(MCP, BOPTEST.url if mcp_here() else None),
            "program": {"slots": slots, "slots_now": WHATIF.slots, "cores": app_settings.cores(), "data": RUNTIME, "version": __version__, "pages": SETTINGS.pages_version(dashboard())}}


def mcp_here():
    """Whether the MCP server answers; a server that was started apart is there as well."""
    return bool(boptest_now())


def settings_post(action, raw):
    """ai: who else may use the MCP server; key: show or replace its key; program: how much runs at the same time."""
    if action == "ai":
        url = SETTINGS.save_assistants(raw, MCP, lambda: not boptest_free())
        if url:
            BOPTEST.url = url
        log_ctl("assistants", **{k: v for k, v in SETTINGS.access.now().items() if k != "key"})
    elif action == "key":
        if set(raw) - {"new"} or not isinstance(raw.get("new", False), bool):
            raise ValueError("unknown setting")
        choice = SETTINGS.access.save({}, new_key=True) if raw.get("new") else SETTINGS.access.now()
        return {"key": choice["key"]}
    elif action == "program":
        WHATIF.set_slots(SETTINGS.save_program(raw))
    else:
        raise ValueError("unknown action")
    return settings_now()


def what_if_post(action, raw):
    """start: read the real house again; run: put variants in the queue; stop: a run, a group or everything."""
    if action == "start":
        if not HA.status()["connected"]:
            raise HAError("not connected to Home Assistant")
        WHATIF.make(HA, " ".join(str(raw.get("name") or "My house").split())[:60])
        return WHATIF.state()
    if action == "run":
        lang = raw.get("lang") if raw.get("lang") in houses.LANGS else "en"
        controls = {}
        if raw.get("way") == "free" and HOUSE.running():             # the simulated house keeps the settings it was given
            try:
                with open(HOUSE.file("states.json"), encoding="utf-8") as fh:
                    controls = {k: v["state"] for k, v in json.load(fh).items() if k.split(".")[0] in ("select", "number", "switch", "time") and "mpc_heating" in k}
            except (OSError, ValueError, KeyError):
                pass
        group = WHATIF.order(raw, BOOK.current(lang), controls, lang)
        log_ctl("what_if", group=group, variants=len(raw["variants"]))
        return {"group": group, **WHATIF.state()}
    if action == "stop":
        return {"stopped": WHATIF.stop(raw.get("group"), raw.get("id")), **WHATIF.state()}
    raise ValueError("unknown action")


def leave_house():
    """The simulated house is about to start over: keep what it lived through when that was two days or more."""
    if LIBRARY is None or HOUSE is None or not HOUSE.running():
        return
    try:
        s = HOUSE.status()
        if s.get("twin") and s["t"] - s["twin"]["since"] >= 2 * KEEP_S:
            ended("twin", keep_twin(), "stopped")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log_ctl("keep_failed", error=str(exc))


def boptest_now():
    """The BOPTEST test that runs, also one that somebody else started at the MCP server; asked every two seconds."""
    if BOPTEST is None:
        return {}
    if time.monotonic() - Follow.seen[0] > 2.0:
        try:
            answer = BOPTEST.progress()
        except BoptestUIError:
            answer = {}
        Follow.seen = (time.monotonic(), answer)
    return Follow.seen[1]


def activity():
    running = []
    proc, test = CTL.proc, CTL.test                                 # another request can end the test meanwhile
    if proc is not None and proc.poll() is None and test:
        rec = last_record(LIVE)
        part = (rec["k"] + 1) / rec["n"] if rec.get("n") else 0.0
        spent = time.monotonic() - test["began"]
        running.append({"kind": "replay", "id": None, "name": test["name"], "part": round(part, 4), "paused": CTL.paused,
                        "days": CTL.days, "scenario": test["settings"]["scenario"], "house": (test["house"] or {}).get("name"),
                        "left_s": round(spent / part * (1 - part)) if part > .01 and spent > 2 and not CTL.paused else None})
    now_ = boptest_now()
    if now_.get("running"):
        job = next((j for j in list(BOPTEST.jobs.values()) if j["job_id"] == BOPTEST.active), None) or {}
        out = {"kind": "boptest", "id": now_.get("run_id"), "job": BOPTEST.active, "name": job.get("name") or "", "part": None, "left_s": None, "paused": False}
        try:
            card = LIBRARY.card(out["id"])
            out.update(case=card["case"], scenario=card["scenario"])
        except LibraryError:                                        # a server with another data folder
            out["id"] = None
        day = re.search(r"MPC day (\d+) of (\d+)", now_.get("progress") or "")
        if day:
            d, of = int(day[1]), int(day[2])
            if Follow.first_day is None or Follow.first_day[0] != out["id"]:
                Follow.first_day = (out["id"], time.monotonic(), d)
            _, t0, d0 = Follow.first_day
            out.update(part=round((d - 1) / of, 4), day=d, of=of)
            if d > d0:
                out["left_s"] = round((time.monotonic() - t0) / (d - d0) * (of - d + 1))
        running.append(out)
    what_if = WHATIF and WHATIF.busy()
    if what_if:
        running.append(what_if)
    return {"running": running, "waiting": QUEUE.list() if QUEUE else [], "ended": Follow.ended, "seq": Follow.seq}


# ---------------------------------------------------------------- the tests that wait
def replay_free():
    return CTL.proc is None or CTL.proc.poll() is not None


def boptest_free():
    if BOPTEST is None or BOPTEST.active is not None:
        return False
    Follow.seen = (0.0, {})                                         # ask again: somebody else can use the server too
    return not boptest_now().get("running")


def replay_order(settings, scenario, case, house, own_rooms):
    """Everything a replay needs, as it is now: what changes on the pages meanwhile does not change it."""
    return {"settings": settings, "scenario": scenario, "case": case, "house": house, "own_rooms": own_rooms}


def begin_replay(order, name=""):
    with CTL.lock:
        stop_replay()                                               # stores the present one with its own goals
        case = dict(order["case"])
        case["scenario"] = order["scenario"]
        write_case(case)
        apply_settings(order["settings"])
        CTL.scenario = None
        start_replay(order["settings"]["workers"], house=order["house"], name=name, own_rooms=order["own_rooms"])


def queue_post(action, raw):
    """add: {kind: "boptest", tests: [{config, name}]} or {kind: "replay", query, name}; remove: {id}, or everything."""
    if action == "remove":
        return {"removed": QUEUE.remove(raw.get("id")), "waiting": QUEUE.list()}
    if action != "add":
        raise ValueError("unknown action")
    label = lambda value: " ".join(str(value or "").split())[:80]
    if raw.get("kind") == "boptest":
        tests = raw.get("tests")
        if not isinstance(tests, list) or not tests or not all(isinstance(t, dict) for t in tests):
            raise QueueError("tests must be a list")
        orders = [(config, label(t.get("name")), config["testcase"]) for t in tests for config in [BOPTEST.check(t.get("config"))]]
    elif raw.get("kind") == "replay":
        settings = restart_settings(parse_qs(str(raw.get("query") or ""), keep_blank_values=True))
        house = BOOK.current() if BOOK.chosen() else None
        case = read_case()
        orders = [(replay_order(settings, CTL.scenario or case.get("scenario"), case, house, not house), label(raw.get("name")), settings["days"])]
    else:
        raise QueueError("unknown kind of test")
    QUEUE.add(raw["kind"], orders)
    log_ctl("queue", kind=raw["kind"], count=len(orders))
    return {"waiting": QUEUE.list()}


def again(raw):
    """Run a stored test again, with ``changes``: settings, and in ``house`` what stands in the house."""
    if not isinstance(raw.get("id"), str) or not isinstance(raw.get("changes", {}), dict):
        raise LibraryError("id and changes are required")
    kind, config, case, house = LIBRARY.again(raw["id"])
    if config.get("way"):
        raise LibraryError("order this one again on the page What if")
    changes, name = dict(raw.get("changes") or {}), " ".join(str(raw.get("name") or "").split())[:80]
    fields = changes.pop("house", None) or {}
    if kind == "boptest":
        if fields or set(changes) - set(BOPTEST_ARGUMENT_KEYS):
            raise LibraryError("a BOPTEST building is fixed: only its test can change")
        config = {k: v for k, v in {**config, **changes}.items() if k in BOPTEST_ARGUMENT_KEYS and v is not None}
        if "scenario" in changes:                                   # the days belong to the scenario, unless they were asked for
            config = {k: v for k, v in config.items() if k not in ("start_day", "ident_days", "eval_days", "gate") or k in changes}
        if BOPTEST.active is not None:
            QUEUE.add("boptest", [(BOPTEST.check(config), name, config["testcase"])])
            return {"kind": "boptest", "queued": True}
        return {"kind": "boptest", **BOPTEST.start(config, name)}
    if kind != "twin" and {"month", "spell"} & set(changes):
        weather = {"month": 1, "spell": None, **((case or read_case()).get("weather") or {}), **{k: changes.pop(k) for k in ("month", "spell") if k in changes}}
        case = simcase.normalize_case({**(case or read_case()), "weather": None if weather == {"month": 1, "spell": None} else weather})
    if set(changes) - {"days", "step_s", "seed", "scenario", "thermal", "outlook", *(["month", "spell"] if kind == "twin" else [])}:
        raise LibraryError("unknown setting")
    if fields:
        if not house or not isinstance(fields, dict) or set(fields) - {*houses.LIMITS, "type"}:
            raise LibraryError("only a test in a chosen house can get another battery, panels or insulation")
        kept = {k: v for k, v in fields.items() if k not in ("insulation", "type")}
        if kept.get("battery_kwh") and not house["battery_kwh"]:
            kept.setdefault("battery_kw", kept["battery_kwh"] / 2)
        house = houses.normalize({**house, **kept})
        if set(fields) - set(kept):
            house = houses.renovate(house, fields.get("insulation"), fields.get("type"))
    config = {**config, **changes}
    scenario = config.get("scenario") or None
    if scenario is not None and scenario not in list_scenarios():
        raise LibraryError("unknown scenario")
    if kind == "twin":
        leave_house()
        before = BOOK.current()
        BOOK.use({"house": house})
        move_in(house, before)
        weather = {"month": 1, "spell": None, **(config.get("weather") or {}), **{k: v for k, v in changes.items() if k in ("month", "spell")}}
        HOUSE.command("reset" if HOUSE.running() else "start", {"scenario": scenario, "seed": config.get("seed"), **weather})
        return {"kind": "twin"}
    wanted = {k: [str(config[k])] for k in ("days", "step_s", "seed", "outlook", "thermal") if config.get(k) is not None}
    settings = restart_settings({**wanted, "workers": ["1" if config.get("thermal") else str(CTL.workers or os.cpu_count() or 4)]})
    order = replay_order(settings, scenario, simcase.normalize_case(case) if case else read_case(), house, not house)
    if not replay_free():
        QUEUE.add("replay", [(order, name, settings["days"])])
        return {"kind": "replay", "queued": True}
    begin_replay(order, name)
    return {"kind": "replay"}


def library_post(action, raw):
    if action == "describe":
        return LIBRARY.describe(raw)
    if action in ("trash", "restore"):
        return LIBRARY.trash(raw, away=action == "trash")
    if action == "delete":
        return LIBRARY.delete(raw)
    if action == "again":
        return again(raw)
    if action == "import":
        return {"ids": share.unpack(LIBRARY, raw)}
    if action == "keep-twin":
        if not HOUSE.running():
            raise LibraryError("the simulated house is not running")
        run_id = keep_twin(" ".join(str(raw.get("name") or "").split())[:80])
        return {"run": LIBRARY.card(run_id)}
    raise ValueError("unknown action")


def library_get(action, query):
    ids = query.get("ids", [""])[0].split(",")
    if action == "":
        return LIBRARY.list()
    if action == "/run":
        return LIBRARY.get(query.get("id", [""])[0])
    if action == "/compare":
        return LIBRARY.compare(ids)
    if action == "/share":
        return share.pack(LIBRARY, ids, "Kamer" if query.get("lang") == ["nl"] else "Room")
    if action == "/series":
        return LIBRARY.series(ids, _query_number(query, "points", 600, integer=True))
    raise LibraryError("unknown endpoint")


def log_ctl(action, **details):
    rec = {"ts": round(time.time(), 1), "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "action": action, **details}
    try:
        with open(CLOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass
    print(f"[serve] ctl {action} {details}", flush=True)


class Ctl:
    proc = None
    run = str(time.time_ns())     # names the feed file: a page with another run starts over
    workers = 0
    days = 365.0
    step_s = 3600.0
    seed = 20261213
    scenario = None
    outlook = False
    thermal = False
    paused = False
    test = None                   # the replay that runs: settings, goals and house of its start, for the library
    lock = threading.Lock()


CTL = Ctl()


def _query_number(query, key, default, integer=False):
    raw = query.get(key, [None])[0]
    if raw is None:
        return default
    try:
        value = int(raw) if integer else float(raw)
    except (TypeError, ValueError):
        kind = "an integer" if integer else "a number"
        raise ValueError(f"{key} must be {kind}") from None
    if not integer and not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def _query_boolean(query, key, default):
    raw = query.get(key, [None])[0]
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{key} must be true or false")


def _query_int(query, key, default):
    raw = query.get(key, [str(default)])[0]
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise BoptestUIError(f"{key} must be an integer") from None


def restart_settings(query):
    settings = {
        "workers": _query_number(query, "workers", CTL.workers or 24, integer=True),
        "days": _query_number(query, "days", CTL.days),
        "step_s": _query_number(query, "step_s", CTL.step_s),
        "seed": _query_number(query, "seed", CTL.seed, integer=True),
        "outlook": _query_boolean(query, "outlook", CTL.outlook),
        "thermal": _query_boolean(query, "thermal", CTL.thermal),
    }
    settings["workers"] = max(1, min(settings["workers"], os.cpu_count() or 4))
    if settings["days"] <= 0 or settings["step_s"] <= 0:
        raise ValueError("days and step_s must be positive")
    if settings["thermal"] and settings["workers"] != 1:
        raise ValueError("thermal replay requires workers=1 because plant trajectories are path-dependent")
    if settings["thermal"] and settings["step_s"] % 900 != 0:
        raise ValueError("thermal replay requires step_s to be a multiple of 900")
    if not 0 <= settings["seed"] <= 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-1")
    cycles = settings["days"] * 86400 / settings["step_s"]
    if not math.isfinite(cycles) or cycles < 1:
        raise ValueError("days and step_s must produce a finite run of at least one cycle")
    return settings


def extension_of(path):
    """(extension, rest of the path) for /api/<id>[/...] and /<id>/..., or (None, "")."""
    parts = path.strip("/").split("/")
    if parts[0] == "api":
        parts = parts[1:]
    return (EXTRAS[parts[0]], "/".join(parts[1:])) if parts and parts[0] in EXTRAS else (None, "")


def _pythonpath():
    entries = [ROOT, os.path.join(ROOT, "src")]
    if os.environ.get("PYTHONPATH"):
        entries.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(entries)


def apply_settings(settings):
    for key in ("days", "step_s", "seed", "outlook", "thermal"):
        setattr(CTL, key, settings[key])


def start_replay(workers, house=None, name="", own_rooms=False):
    """Start a replay in ``house``, else in the chosen house; ``own_rooms``: in the four rooms of the replay."""
    stop_replay()
    if house is None and not own_rooms and BOOK is not None and BOOK.chosen():
        house = BOOK.current()
    case = read_case()
    if house:                                                      # its rooms need a wish; what was set stays
        wishes = case["goals"]["setpoints"]
        case = simcase.normalize_case({**case, "goals": {**case["goals"], "setpoints": {
            **{r["name"]: r["wish"] for r in house["rooms"] if r["heated"]}, **wishes}}})
        write_case(case)
        house_file = os.path.join(RUNTIME, "replay_house.json")     # a copy: the house page can go on editing
        with os.fdopen(os.open(house_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
            json.dump(house, fh, ensure_ascii=False)
    CTL.run = str(time.time_ns())
    for path in (LIVE, LIVE + ".plan"):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    run_pages.clear(LIVE + ".pages")
    cmd = replay_command(["--days", str(CTL.days), "--step-s", str(CTL.step_s),
                          "--seed", str(CTL.seed), "--workers", str(workers),
                          "--live", LIVE, "--out", OUT])
    if CTL.scenario:
        cmd += ["--scenario", CTL.scenario]
    if house:
        cmd += ["--house", house_file]
    if CTL.outlook:
        cmd += ["--outlook"]
    if CTL.thermal:
        cmd += ["--thermal"]
    env = dict(os.environ, PYTHONPATH=_pythonpath(), MOPRECONT_REPLAY_GOALS=GOALS)
    with open(LOG, "w") as log:
        CTL.proc = subprocess.Popen(
            cmd, cwd=RUNTIME, env=env, stdin=subprocess.DEVNULL,         # see bench.runtime.new_group
            stdout=log, stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
        )
    CTL.workers = workers
    CTL.paused = False
    CTL.test = {"created_at": now(), "began": time.monotonic(), "case": case, "house": house, "name": name,
                "settings": {"days": CTL.days, "step_s": CTL.step_s, "seed": CTL.seed, "outlook": CTL.outlook, "thermal": CTL.thermal,
                             "scenario": CTL.scenario or case.get("scenario")}}
    threading.Thread(target=watch, args=(CTL.proc,), daemon=True).start()
    log_ctl("start", workers=workers, pid=CTL.proc.pid, days=CTL.days,
            step_s=CTL.step_s, seed=CTL.seed, scenario=CTL.scenario, outlook=CTL.outlook,
            thermal=CTL.thermal)
    print(f"[serve] replay started: workers={workers} pid={CTL.proc.pid}", flush=True)


def stop_replay():
    proc = CTL.proc
    if proc and proc.poll() is None:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=10, check=False)
                proc.wait(timeout=10)
            else:
                os.killpg(proc.pid, signal.SIGTERM)
                if CTL.paused:
                    os.killpg(proc.pid, signal.SIGCONT)             # a paused process only hears it when it goes on
                proc.wait(timeout=10)
        except Exception:
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        log_ctl("stop", pid=proc.pid)
        keep_replay("stopped")
    elif proc and CTL.test:                                        # it had just ended by itself
        keep_replay("complete" if proc.returncode == 0 and last_record(LIVE).get("done") else "failed")
    CTL.proc = None
    CTL.paused = False


def last_record(path, tail=1 << 18):
    """The last complete JSON line of a file that is still growing, without reading all of it."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - tail))
            lines = f.read().splitlines()
    except FileNotFoundError:
        return {}
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            return rec
    return {}


def status():
    rec = last_record(LIVE)
    k, n, done, report = rec.get("k"), rec.get("n"), bool(rec.get("done")), rec.get("report")
    if not done:
        try:
            with open(OUT) as f:
                report = json.load(f)
        except (OSError, ValueError):
            report = None
    return {"running": CTL.proc is not None and CTL.proc.poll() is None,
            "paused": CTL.paused, "workers": CTL.workers, "days": CTL.days,
            "step_s": CTL.step_s, "seed": CTL.seed, "seed_text": str(CTL.seed), "outlook": CTL.outlook,
            "thermal": CTL.thermal, "k": k, "n": n, "done": done, "report": report}


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        # the pages work with what this server gives them and nothing else
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline' 'unsafe-eval' data: blob:; "
                                                    "frame-ancestors 'self'; form-action 'self'")
        super().end_headers()

    def _json(self, obj, code=200, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except FileNotFoundError:
            return self._json({"error": "not found"}, 404)
        return self._body(body, content_type)

    def _text(self, text, content_type):
        return self._body(text.encode(), content_type)

    def _body(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _feed(self, query):
        """The complete feed lines from byte ``from`` of run ``run`` on; from the start for another run."""
        run = CTL.run
        try:
            start = int(query["from"][0])
        except ValueError:
            start = 0
        try:
            with open(LIVE, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                if query.get("run") != [run] or not 0 <= start <= size:
                    start = 0
                f.seek(start)
                body = f.read()
        except FileNotFoundError:
            start, body = 0, b""
        body = body[:body.rfind(b"\n") + 1]
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Feed-Run", run)
        self.send_header("X-Feed-From", str(start))
        self.send_header("X-Feed-Next", str(start + len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        host = self.headers.get("Host", "")
        try:
            return urlparse("http://" + host).hostname in {"127.0.0.1", "localhost"}
        except ValueError:
            return False

    def _post_ok(self):
        if not self._host_ok():
            return False
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlparse(origin)
                if parsed.scheme != "http" or parsed.netloc.lower() != self.headers.get("Host", "").lower():
                    return False
            except ValueError:
                return False
        return self.headers.get("Sec-Fetch-Site", "same-origin") in {"same-origin", "none"}

    def _boptest(self, callback, code=200):
        if BOPTEST is None:
            return self._json({"ok": False, "error": "BOPTEST UI is not configured"}, 503)
        try:
            result = callback()
        except BoptestUIError as exc:
            return self._json({"ok": False, "error": str(exc)}, exc.status)
        return self._json({"ok": True, **result}, code)

    def _moment(self, parts):
        if len(parts) != 3 or not re.fullmatch(r"\d{1,8}", parts[1]):
            return self._json({"error": "unknown endpoint"}, 404)
        try:
            body = run_pages.read(LIVE + ".pages" if parts[0] == "now" else LIBRARY.pages(parts[0]), int(parts[1]), parts[2])
        except LibraryError as exc:
            return self._json({"error": str(exc)}, 404)
        if body is None:
            return self._json({"error": "this moment is not kept"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "invalid host"}, 403)
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/status":
            return self._json(status())
        if path == "/api/house":
            return self._json({**HOUSE.status(), "pages": os.path.isfile(dashboard()), "scenarios": list_scenarios()})
        if path == "/api/ha":
            return self._json(HA.status())
        if path == "/api/ha/check":
            try:
                return self._json(HA.check())
            except HAError as exc:
                return self._json({"error": str(exc)}, 502)
        if path == "/api/settings":
            return self._json(settings_now())
        if path == "/api/houses":
            lang = parse_qs(parsed.query).get("lang", ["en"])[0]
            return self._json({**BOOK.overview(lang), "connected": HA.status()["connected"]})
        if path.startswith("/ha/house/") and path[10:] in HA_FILES:
            try:
                return self._json(HA.file(path[10:]))
            except HAError as exc:
                return self._json({"error": str(exc)}, 502)
        if path.startswith("/local/house/") and path[13:] in HOUSE_FILES:
            return self._file(HOUSE.file(path[13:]), "application/json")
        extra, rest = extension_of(path)
        if extra:
            try:
                return self._file(extra.file(rest) or "", "application/json") if path[:5] != "/api/" else self._json(extra.get(rest))
            except ValueError as exc:
                return self._json({"error": str(exc)}, 404)
        if path == "/app":
            with open(APP, encoding="utf-8") as fh:
                return self._text(fh.read().replace("/*EXTENSIONS*/[]", json.dumps(extensions.described(EXTRAS)).replace("<", "\\u003c")), "text/html; charset=utf-8")
        if path == "/app/help.js":
            with open(os.path.join(BENCH, "help.js"), encoding="utf-8") as fh:
                return self._text(fh.read() + extensions.helps(EXTRAS), "text/javascript; charset=utf-8")
        if path[:5] == "/app/" and path[5:] in EXTRAS:
            return self._file(EXTRAS[path[5:]].page, "text/html; charset=utf-8")
        if path == "/api/whatif/engines":                             # this one looks at PyPI, so only when it is asked for
            try:
                published, error = WHATIF.engines.published(), None
            except ValueError as exc:
                published, error = {}, str(exc)
            here = WHATIF.engines.here()
            return self._json({"now": __version__, "error": error, "versions": [{"name": v, "date": (published.get(v) or {}).get("date"), "here": v in here}
                                                                              for v in dict.fromkeys([*here, *published]) if v != __version__]})
        if path == "/api/whatif":
            return self._json({**WHATIF.state(), "version": __version__, "connected": HA.status()["connected"], "token": HA.status()["token"], "scenarios": list_scenarios(),
                               "house": BOOK.current(parse_qs(parsed.query).get("lang", ["en"])[0])})
        if path == "/api/activity":
            return self._json(activity())
        if path == "/api/moments":                                    # what there is to see on HeatMind's own pages
            test = parse_qs(parsed.query).get("test", [""])[0]
            try:
                folder = LIBRARY.pages(test) if test else LIVE + ".pages"
            except LibraryError as exc:
                return self._json({"error": str(exc)}, 404)
            return self._json({"run": test or CTL.run, "moments": [{"k": k, "t": t} for k, t in run_pages.kept(folder)],
                               "running": not test and CTL.proc is not None and CTL.proc.poll() is None})
        if path.startswith("/moments/"):                              # /moments/<now or a test>/<cycle>/mpc.json
            return self._moment(path[9:].split("/"))
        if path == "/api/library/feed":
            try:
                return self._file(LIBRARY.feed(parse_qs(parsed.query).get("id", [""])[0]) or "", "application/x-ndjson")
            except LibraryError as exc:
                return self._json({"error": str(exc)}, 404)
        if path.startswith("/api/library"):
            try:
                return self._json(library_get(path[12:], parse_qs(parsed.query, keep_blank_values=True)))
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
        if path == "/api/boptest/options":
            return self._boptest(lambda: BOPTEST.options())
        if path == "/api/boptest/runs":
            query = parse_qs(parsed.query, keep_blank_values=True)
            return self._boptest(lambda: BOPTEST.runs(_query_int(query, "limit", 20)))
        if path == "/api/boptest/compare":
            query = parse_qs(parsed.query, keep_blank_values=True)
            ids = query.get("ids", [""])[0].split(",")
            return self._boptest(lambda: BOPTEST.compare(ids))
        if path == "/api/boptest/run":
            query = parse_qs(parsed.query, keep_blank_values=True)
            run_id = query.get("id", [""])[0]
            return self._boptest(lambda: BOPTEST.run(
                run_id, _query_int(query, "tail", 200)))
        if path == "/api/boptest/progress":
            return self._boptest(lambda: BOPTEST.progress())
        if path == "/api/boptest/job":
            query = parse_qs(parsed.query, keep_blank_values=True)
            return self._boptest(lambda: BOPTEST.job(query.get("id", [""])[0]))
        if path in {"/api/goals", "/api/case"}:
            try:
                case = read_case()
            except (OSError, ValueError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            if path == "/api/case":
                return self._json(case_response(case))
            return self._json(simcase.legacy_goals(case))
        if path == "/api/log":
            entries = []
            try:
                with open(CLOG) as f:
                    for line in f:
                        try:
                            entries.append(json.loads(line))
                        except ValueError:
                            pass
            except FileNotFoundError:
                pass
            return self._json({"entries": entries[-100:]})
        if path in {"/api/pause", "/api/resume", "/api/restart", "/api/stop"}:
            return self._json({"error": "use POST"}, 405, {"Allow": "POST"})
        if path in {"/", ""}:
            self.send_response(302)
            self.send_header("Location", "/bench/replay_live.html")
            self.end_headers()
            return
        if path == "/bench/live.jsonl":
            query = parse_qs(parsed.query, keep_blank_values=True)
            if "from" in query:
                return self._feed(query)
        files = {
            "/app/houses": (HOUSES_UI, "text/html; charset=utf-8"),
            "/app/library": (LIBRARY_UI, "text/html; charset=utf-8"),
            "/app/whatif": (WHATIF_UI, "text/html; charset=utf-8"),
            "/app/settings": (SETTINGS_UI, "text/html; charset=utf-8"),
            "/app/moments": (MOMENTS_UI, "text/html; charset=utf-8"),
            "/app/answers.js": (os.path.join(BENCH, "answers.js"), "text/javascript; charset=utf-8"),
            "/app/heatmind-dashboard.js": (dashboard(), "text/javascript; charset=utf-8"),
            "/bench/replay_live.html": (UI, "text/html; charset=utf-8"),
            "/bench/live.jsonl": (LIVE, "application/x-ndjson"),
            "/bench/live.jsonl.plan": (LIVE + ".plan", "application/json"),
            "/bench/replay_year.json": (OUT, "application/json"),
        }
        if path in files:
            filename, content_type = files[path]
            return self._file(filename, content_type)
        return self._json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        if not self._post_ok():
            return self._json({"error": "cross-origin or invalid host request"}, 403)
        parsed = urlparse(self.path)
        path = parsed.path
        extra, rest = extension_of(path)
        if extra and path[:5] == "/api/" or path.startswith(("/api/house/", "/api/houses/", "/api/library/", "/api/whatif/", "/api/queue/", "/api/settings/")) or path in {"/api/ha/connect", "/api/ha/disconnect", "/api/ha/control", "/api/ha/call", "/api/ha/command"}:
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= (share.MAX_BYTES if path == "/api/library/import" else 65_536):
                    return self._json({"ok": False, "error": "body too large"}, 413)
                raw = json.loads(self.rfile.read(length) if length else b"{}")
                if path == "/api/ha/connect":
                    result = HA.connect(raw)
                elif path == "/api/ha/disconnect":
                    result = HA.disconnect()
                elif not isinstance(raw, dict):
                    raise ValueError("JSON object required")
                elif extra:
                    result = extra.post(rest, raw)
                elif path == "/api/ha/control":                       # whether the pages may change the real house
                    result = HA.allow(raw.get("on"))
                    log_ctl("real_house_controls", on=result["control"])
                elif path == "/api/ha/call":
                    result = HA.call(raw.get("domain"), raw.get("service"), raw.get("data", {}))
                elif path == "/api/ha/command":
                    result = HA.command(raw.get("event"), raw.get("data", {}))
                elif path.startswith("/api/houses/"):
                    result = houses_post(path[12:], raw)
                elif path.startswith("/api/library/"):
                    result = library_post(path[13:], raw)
                elif path.startswith("/api/queue/"):
                    result = queue_post(path[11:], raw)
                elif path.startswith("/api/settings/"):
                    result = settings_post(path[14:], raw)
                elif path.startswith("/api/whatif/"):
                    result = what_if_post(path[12:], raw)
                else:
                    if path[11:] in ("reset", "stop"):
                        leave_house()
                    result = HOUSE.command(path[11:], raw)
            except (ValueError, UnicodeDecodeError) as exc:       # HouseError, HAError and LibraryError are ValueErrors
                return self._json({"ok": False, "error": str(exc)}, 400)
            except BoptestUIError as exc:
                return self._json({"ok": False, "error": str(exc)}, exc.status)
            return self._json({"ok": True, **result}, 202)
        if path == "/api/boptest/stop":
            log_ctl("boptest_stop")
            return self._boptest(lambda: BOPTEST.stop())
        if path in {"/api/boptest/run", "/api/boptest/sweep"}:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json({"ok": False, "error": "invalid Content-Length"}, 400)
            if length <= 0:
                return self._json({"ok": False, "error": "JSON body required"}, 400)
            if length > 65_536:
                return self._json({"ok": False, "error": "body too large"}, 413)
            try:
                raw = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)

            def start():
                sweep = path == "/api/boptest/sweep"
                result = BOPTEST.start_sweep(raw) if sweep else BOPTEST.start(raw)
                log_ctl("boptest_sweep_start" if sweep else "boptest_start",
                        job_id=result["job"]["job_id"])
                return result
            return self._boptest(start, 202)
        if path in {"/api/pause", "/api/resume"}:
            pause = path == "/api/pause"
            if os.name == "nt":
                return self._json({"ok": False, "error": "pause/resume is not supported on Windows"}, 501)
            if CTL.proc and CTL.proc.poll() is None:
                try:
                    os.killpg(CTL.proc.pid, signal.SIGSTOP if pause else signal.SIGCONT)
                    CTL.paused = pause
                    log_ctl("pause" if pause else "resume", k=status().get("k"))
                except ProcessLookupError:
                    pass
            return self._json({"ok": True, "paused": CTL.paused})
        if path == "/api/restart":
            try:
                settings = restart_settings(parse_qs(parsed.query, keep_blank_values=True))
            except ValueError as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            with CTL.lock:
                log_ctl("restart", **settings, prev_workers=CTL.workers, k=status().get("k"))
                stop_replay()
                apply_settings(settings)
                start_replay(settings["workers"])
            return self._json({"ok": True, **settings, "seed_text": str(settings["seed"])})
        if path == "/api/stop":
            with CTL.lock:
                test, seq = CTL.test, Follow.seq
                stop_replay()
                if test and Follow.seq == seq:                      # under a simulated day: say that it is gone
                    ended("replay", None, "stopped", test["name"], "too short to keep")
            return self._json({"ok": True, "running": False})
        if path in {"/api/goals", "/api/case"}:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 1_000_000:
                return self._json({"ok": False, "error": "body too large"}, 413)
            try:
                raw = json.loads(self.rfile.read(length) if length else b"{}")
                with CTL.lock:
                    before = read_case()
                    case = simcase.normalize_case(raw, before)
                    write_case(case)
                    goals = simcase.legacy_goals(case)
                    log_ctl("case" if path == "/api/case" else "goals",
                            before=before, after=case)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            if path == "/api/case":
                return self._json(case_response(case))
            return self._json({"ok": True, "goals": goals})
        return self._json({"error": "unknown endpoint"}, 404)


def main(argv=None, ready=None):
    """Serve until interrupted; ``ready(server)`` is called once the port is open."""
    global BOPTEST, HOUSE, HA, BOOK, LIBRARY, WHATIF, QUEUE, SETTINGS, EXTRAS
    parser = argparse.ArgumentParser(prog="moprecont-replay")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bind", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--days", type=float, default=365.0)
    parser.add_argument("--step-s", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--outlook", action="store_true", help="compute the 7-day outlook for slot/reserve device commands")
    parser.add_argument("--thermal", action="store_true", help="independent base/MPC thermal trajectories; requires one worker")
    parser.add_argument("--data", default=DEFAULT_DATA, help="writable runtime directory")
    parser.add_argument("--mcp-url", default=os.environ.get(
        "MOPRECONT_MCP_URL", "http://127.0.0.1:8766/mcp"), help="loopback MCP endpoint for the BOPTEST UI")
    parser.add_argument("--mcp-data", default=MCP_DEFAULT_DATA, help="MCP data directory containing mcp_token")
    parser.add_argument("--no-start", action="store_true", help="serve only, do not start the replay")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.days) or not math.isfinite(args.step_s)
            or args.days <= 0 or args.step_s <= 0 or args.workers < 1):
        parser.error("--days and --step-s must be finite and positive; --workers must be positive")
    if not 0 <= args.seed <= 2**63 - 1:
        parser.error("--seed must be between 0 and 2^63-1")
    if args.thermal and args.workers != 1:
        parser.error("--thermal requires --workers 1")
    if args.thermal and args.step_s % 900 != 0:
        parser.error("--thermal requires --step-s to be a multiple of 900")
    try:
        BOPTEST = BoptestJobs(args.mcp_url, args.mcp_data)
    except BoptestUIError as exc:
        parser.error(str(exc))
    configure(args.data)
    BOOK = HouseBook(RUNTIME)
    HOUSE = HouseRunner(RUNTIME, dict(os.environ, PYTHONPATH=_pythonpath()), BOOK)
    EXTRAS = extensions.start(RUNTIME, dict(os.environ, PYTHONPATH=_pythonpath()), BOOK)
    HA = HomeAssistant(RUNTIME)
    LIBRARY = Library(args.mcp_data)
    LIBRARY.busy = lambda: {boptest_now().get("run_id")}
    BOPTEST.on_done = boptest_ended
    WHATIF = WhatIfs(RUNTIME, LIBRARY, dict(os.environ, PYTHONPATH=_pythonpath()), what_if_ended)
    SETTINGS = app_settings.Settings(RUNTIME, args.mcp_data)
    WHATIF.set_slots(SETTINGS.program()["slots"])
    QUEUE = Waiting({"replay": replay_free, "boptest": boptest_free}, {"replay": begin_replay, "boptest": lambda order, name: BOPTEST.start(order, name)},
                    lambda item, error: ended(item["kind"], None, "failed", item["name"], error))
    CTL.workers = args.workers
    CTL.days = args.days
    CTL.step_s = args.step_s
    CTL.seed = args.seed
    CTL.scenario = args.scenario
    CTL.outlook = args.outlook
    CTL.thermal = args.thermal
    server = ThreadingHTTPServer((args.bind, args.port), H)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, interrupt)
    try:
        if not args.no_start:
            start_replay(args.workers)
        print(f"[serve] http://127.0.0.1:{server.server_address[1]}/bench/replay_live.html", flush=True)
        print(f"[serve] app: http://127.0.0.1:{server.server_address[1]}/app", flush=True)
        print(f"[serve] runtime data: {RUNTIME}", flush=True)
        if ready:
            ready(server)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        QUEUE.close()
        with CTL.lock:
            stop_replay()
        leave_house()
        HOUSE.stop()
        for extra in EXTRAS.values():
            extra.stop()
        WHATIF.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
