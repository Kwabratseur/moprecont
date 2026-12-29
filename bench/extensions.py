"""Extra tabs of HeatMind Lab that come from another package.

A package offers one with an entry point; installing the package next to moprecont is all it takes:

    [project.entry-points."heatmind.lab"]
    game = "heatmind_game.lab:Lab"

The name on the left is the id: it names the tab and the addresses below. On the right a class with

    api = 1                               the version of this agreement
    name, note, about                     {"nl": ..., "en": ...}: the tab, the line at the top right and the one behind it
    page                                  the path of an HTML file, shown in the tab as /app/<id>?lang=nl
    help                                  the path of a script that adds rows to HM_HELP for "lab-<id>", or None
    rests                                 True: the simulated house of the app waits while this tab is open
    __init__(data_dir, env, houses)       where it may keep files, the environment for a worker, and the houses (read only)
    get(path)                             the answer to GET /api/<id>/<path> as a dict
    post(path, body)                      the answer to POST /api/<id>/<path>; a ValueError becomes "error" on the page
    file(path)                            the path of a JSON file for GET /<id>/<path>, or None
    stop()                                the app closes

The page may set ``window.LAB_LEAVE``: a function that is called when the player goes to another tab. A worker is started
with ``bench.runtime.extension_command``, so that it also runs in the packaged app. An extension that does not load is
left out with a line in the log; the app itself always starts."""
import re
import sys
from importlib import metadata

GROUP, API = "heatmind.lab", 1
TAKEN = {"app", "api", "bench", "local", "ha", "house", "houses", "library", "whatif", "queue", "settings", "status", "log", "pause", "resume", "restart",
         "stop", "diorama", "mpc", "twin", "lab", "moments", "boptest", "about"}
NEEDS = ("name", "note", "about", "page", "help", "rests", "get", "post", "file", "stop")


def found(points=None):
    """{id: class} of every extension that is installed and fits this app."""
    out = {}
    for point in metadata.entry_points(group=GROUP) if points is None else points:
        try:
            if not re.fullmatch(r"[a-z][a-z0-9]*", point.name) or point.name in TAKEN or point.name in out:
                raise ValueError("its name cannot be used")
            made = point.load()
            if getattr(made, "api", None) != API:
                raise ValueError(f"it is made for version {getattr(made, 'api', None)} of the agreement, this app has {API}")
            lacks = [name for name in NEEDS if not hasattr(made, name)]
            if lacks:
                raise ValueError("it lacks " + ", ".join(lacks))
            out[point.name] = made
        except Exception as exc:                                      # whatever is wrong with it: the app starts
            print(f"[app] left out the extension {point.name}: {exc}", file=sys.stderr, flush=True)
    return out


def start(data_dir, env, houses, classes=None):
    """{id: running extension}"""
    out = {}
    for name, made in (found() if classes is None else classes).items():
        try:
            out[name] = made(data_dir, dict(env), houses)
        except Exception as exc:
            print(f"[app] the extension {name} did not start: {exc}", file=sys.stderr, flush=True)
    return out


def described(running):
    """What the page of the app needs to know to make the tabs."""
    return [{"id": name, "name": it.name, "note": it.note, "about": it.about, "rests": bool(it.rests)} for name, it in running.items()]


def helps(running):
    """The explanations of all extensions, to go behind those of the app."""
    out = ""
    for name, it in running.items():
        if it.help:
            with open(it.help, encoding="utf-8") as fh:
                out += f"\n// ---------- {name}\n{fh.read()}"
    return out


def packages(points=None):
    """[(id, distribution, package)] for the build of the packaged app."""
    return [(p.name, p.dist.name, p.value.split(":")[0].split(".")[0]) for p in (metadata.entry_points(group=GROUP) if points is None else points)]
