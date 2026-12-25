"""The files behind HeatMind's own pages, for the simulated house and for moments of a replay.

In Home Assistant HeatMind writes ``mpc.json`` and ``live.json`` and the pages read the entities next to them. Here the
same three come from any engine that ran a cycle, so a test can be looked at in the very same pages: calibration,
model, prediction error, health and the rest. A replay keeps at most ``MOMENTS`` of them, spread over its days and
packed; they hold what the engine knew then and nothing of it is worked out again later.
"""
import gzip
import json
import math
import os
import re
import shutil
from functools import lru_cache

import numpy as np

from moprecont import publish, ring

MOMENTS = 40
NAME = re.compile(r"(\d{1,8})_(\d{9,11})\.json\.gz")
FILES = ("mpc.json", "live.json", "states.json")


def clean(o):
    """NaN and infinity are not JSON: a page gets null instead."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def files(eng, out, active, at, next_in_s, source, past=None):
    """{"mpc.json", "live.json", "states.json"} of the cycle ``out`` that ``eng`` just ran. ``past`` is a ring next to
    the engine (see ``remember``), with the prediction errors that follow from it."""
    track, past = eng._track, eng._act.get("past_ring") if past is None else past
    if past is not eng._act.get("past_ring"):
        names = [r["name"] for r in eng.house["rooms"]]
        seen, n = ring.tracking(past, names, len(eng.house["zones"]), at), len(eng.house["zones"])
        track = {**track, **seen, "rmse_1h": seen["rmse_1h"][:n], "rmse_6h": seen["rmse_6h"][:n],
                 "rmse_1h_all": seen["rmse_1h"], "rmse_6h_all": seen["rmse_6h"]}
    live = eng.build_live(active, next_cycle_in_s=next_in_s) or {}
    measured = out.get("measured") or {}
    sensor = {u["id"]: u.get("sensor") for u in eng.house.get("uncontrolled", [])}
    layout = [{"id": r["id"], "name": r["name"], "floor": r["floor"], "controlled": r["controlled"],
               "temp": measured.get(r["name"]), "entity": r.get("climate") or sensor.get(r["id"])}
              for r in eng.house["rooms"]]
    data = {"plan": out, "live": live, "layout": layout, "wrote": {"wrote": active}, "cycles": None}
    mpc = publish.mpc_json_payload(data, eng.cfg, active, now=at, params=eng._p, track=track,
                                   ring=past, events=eng._act.get("events"), source=source)
    states = {e: {"entity_id": e, "state": s.state, "attributes": s.attributes} for e, s in eng.table.items()}
    states["sensor.mpc_heating_status"] = {
        "entity_id": "sensor.mpc_heating_status", "state": "active" if active else "shadow",
        "attributes": {"api": mpc["api"], "health": out.get("health"), "layout": layout, "source": source}}
    extras = {name: {k: v for k, v in what.items() if k != "plan"} for name, what in (out.get("extras") or {}).items() if isinstance(what, dict)}
    states["sensor.mpc_heating_plan"] = {"entity_id": "sensor.mpc_heating_plan", "state": "ok", "attributes": {"extras": extras}}
    tank = extras.get("boiler") or {}
    if tank.get("tank") is not None:                         # as in the sensor HeatMind has in Home Assistant
        evening = tank.get("deadline") or {}
        states["sensor.mpc_heating_tapwater"] = {"entity_id": "sensor.mpc_heating_tapwater", "state": evening.get("tank_at_ready"), "attributes": {
            "unit_of_measurement": "°C", "plan": evening or None, "showers": tank.get("showers"), "boost": tank.get("boost"), "tank": tank["tank"],
            "setpoint": tank.get("sp"), "reason": tank.get("reason")}}
    return {"mpc.json": clean(mpc), "live.json": clean(publish.live_json_payload(data, active, now=at, source=source)),
            "states.json": clean(states)}


def remember(eng, past=None):
    """Put this cycle into the 48 hours the pages show as the past. HeatMind steers a little by that past: it knows from
    it how far its predictions are off. A replay keeps it apart in ``past``, so its results stay what they were and do
    not depend on the number of cores; a scout adds only what was measured, it has no plan."""
    act, own = eng._act, eng._act.get("past_ring")
    if past is not None:
        act["past_ring"] = past
    try:
        eng.append_ring(extra={} if getattr(eng, "scout", False) else {**(eng._cycle_ring or {}), "applied": 1, "mode": "active"})
    finally:
        if past is not None:
            act["past_ring"] = own if own is not None else {}


def moment(k, n):
    """Whether the pages of cycle ``k`` of ``n`` are kept."""
    every = max(1, math.ceil(n / MOMENTS))
    return k == n - 1 or k % every == every - 1


def pack(contents):
    return gzip.compress(json.dumps(contents, allow_nan=False, separators=(",", ":")).encode(), 6, mtime=0)


# ------------------------------------------------------------------ on disk: DIR/<cycle>_<time>.json.gz
def keep(folder, k, t, packed):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{k}_{t}.json.gz")
    with open(path + ".tmp", "wb") as fh:
        fh.write(packed)
    os.replace(path + ".tmp", path)


def kept(folder):
    """[(cycle, time)] of what is there, oldest first."""
    try:
        return sorted((int(m[1]), int(m[2])) for m in map(NAME.fullmatch, os.listdir(folder)) if m)
    except OSError:
        return []


def _path(folder, k, t):
    return os.path.join(folder, f"{k}_{t}.json.gz")


@lru_cache(maxsize=3)
def _read(path, stamp):
    with gzip.open(path, "rb") as fh:
        return {name: json.dumps(content).encode() for name, content in json.loads(fh.read(64 * 1024 * 1024)).items()}


def read(folder, k, name):
    """One of ``FILES`` of cycle ``k`` as JSON bytes, None when it is not there."""
    path = next((_path(folder, *moment) for moment in kept(folder) if moment[0] == k), None)
    if path is None or name not in FILES:
        return None
    try:
        return _read(path, os.stat(path).st_mtime_ns).get(name)
    except (OSError, EOFError, ValueError, AttributeError):
        return None


def clear(folder):
    """Remove the moments of an earlier run, and nothing else."""
    for moment in kept(folder):
        os.remove(_path(folder, *moment))


def copy(source, target):
    """Keep the moments of a run with it in the library."""
    for moment in kept(source):
        os.makedirs(target, exist_ok=True)
        shutil.copyfile(_path(source, *moment), _path(target, *moment))
