"""A test as one file, to give to somebody else, without the names of rooms and houses.

``pack`` makes the file: settings, outcome and curves of one or more tests. Rooms become "Room 1", "Room 2", the
house gets no name, and a note, a log and what the sensors measured quarter by quarter stay at home. ``Pack.check``
looks once more for a name that slipped through and then refuses. ``unpack`` checks such a file from somebody else
and puts its tests in the library, as new ones."""
import copy
import json
import math
import os
import re
import shutil
import uuid
from datetime import datetime

from bench import houses
from bench.library import LibraryError, _text, now, write_json
from bench.run_registry import MAX_CONTRACT_STEPS, RegistryError, inspect_contract
from moprecont import simcase
from moprecont.house import slug

FORMAT, FORMAT_VERSION = "heatmind-lab-tests", 1
MAX_TESTS, MAX_BYTES = 24, 32_000_000
MANIFEST = ("kind", "status", "case_name", "engine_version", "created_at", "completed_at", "config", "what_if", "report_ok")
SERIES = ("T", "sp", "P", "price", "cost_cum", "t_out", "hp_el_w", "soc_pct", "q", "sup")
USER_FOLDER = re.compile(r"(/home/|/Users/|[A-Za-z]:\\+Users\\+)[^/\\\s\"']+")


class Pack:
    """Replaces names: as a whole value or key, as a word in a sentence, and as part of an id (``bedroom_x``)."""

    def __init__(self, names, word="Room"):
        self.names = {n: f"{word} {i}" for i, n in enumerate(dict.fromkeys(names), 1)}
        self.new = set(self.names.values())
        long = sorted((n for n in self.names if len(n) > 2), key=len, reverse=True)        # one or two letters are in every sentence
        self.words = [(re.compile(r"(?<!\w)" + re.escape(n) + r"(?!\w)", re.I), self.names[n]) for n in long]
        self.ids = [(re.compile(r"(?<![a-z0-9])" + re.escape(slug(n)) + r"(?![a-z0-9])"), slug(self.names[n])) for n in long]

    def clean(self, value):
        if isinstance(value, dict):
            return {k if k in SERIES else self._text(k): self.clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.clean(v) for v in value]
        return self._text(value) if isinstance(value, str) else value

    def _text(self, text):
        if text in self.names:
            return self.names[text]
        if " " in text:
            for word, new in self.words:
                text = word.sub(new, text)
        for word, new in self.ids:
            text = word.sub(new, text)
        return USER_FOLDER.sub("~", text)

    def check(self, value):
        """LibraryError when a name is still in it."""
        if isinstance(value, dict):
            for k, v in value.items():
                self.check(None if k in SERIES else k)
                self.check(v)
        elif isinstance(value, list):
            for v in value:
                self.check(v)
        elif isinstance(value, str) and value not in self.new:
            for word, _ in self.words:
                found = word.search(value)
                if found and (" " in value or found[0] in self.names) and found[0] not in self.new:
                    raise LibraryError("a name of a room is still in this test, so it is not shared")


def pack(library, ids, word="Room"):
    """The tests ``ids`` as one document. Two tests in the same house keep the same numbers for its rooms."""
    ids = library._many({"ids": ids})
    if len(ids) > MAX_TESTS:
        raise LibraryError(f"at most {MAX_TESTS} tests in one file")
    raw, names = [], []
    for run_id in ids:
        card, house, case = library.card(run_id), library._read(run_id, "house.json"), library._read(run_id, "case.json")
        if not card["contract"] or card["status"] not in ("complete", "stopped"):
            raise LibraryError("only a test with an outcome can be shared")
        with open(os.path.join(library._dir(run_id), "contract.jsonl"), encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        manifest, report = library._read(run_id, "run.json"), library._read(run_id, "report.json")
        if card["kind"] != "boptest":                          # the rooms of a BOPTEST building are known to everybody
            names += [r["name"] for r in house.get("rooms") or []]
            names += [z for z in rows[0]["meta"].get("zones") or [] if z != "heated rooms"]
            names += list(((case.get("goals") or {}).get("setpoints") or {}))
        raw.append((card, manifest, report, rows, house, case))
    # a BOPTEST building next to a house keeps its own names: "Pack" only knows those of houses
    packer, tests = Pack(names, word), []
    secret = {h["name"] for *_, h, _ in raw if h.get("name")}
    for card, manifest, report, rows, house, case in raw:
        report = {k: v for k, v in report.items() if k not in ("logs", "house")}
        test = {"name": card["name"], "manifest": {k: manifest[k] for k in MANIFEST if manifest.get(k) is not None}, "report": report,
                "meta": {k: v for k, v in rows[0]["meta"].items() if k != "case"},
                "steps": [{"t": r["t"], **{side: {k: r[side][k] for k in SERIES if k in r[side]} for side in ("base", "mpc") if isinstance(r.get(side), dict)}} for r in rows[1:]]}
        if case:
            test["case"] = case
        test = packer.clean(test)
        for name in secret:                                    # the name of the house, where somebody typed it
            for where, key in ((test, "name"), (test["manifest"].get("what_if") or {}, "label"), (test["manifest"].get("what_if") or {}, "group_name")):
                if len(name) > 2 and isinstance(where.get(key), str):
                    where[key] = re.sub(re.escape(name), "House", where[key], flags=re.I)
        if house:
            test["house"] = packer.clean({**{k: v for k, v in house.items() if k not in ("id", "source")}, "name": "House"})
        packer.check(test)
        tests.append(test)
    return {"format": FORMAT, "format_version": FORMAT_VERSION, "made_at": now()[:10], "tests": tests}


# ------------------------------------------------------------------ from somebody else
def _plain(value, depth=0):
    """Numbers, text, lists and objects of a sane size, or LibraryError."""
    if depth > 12 or isinstance(value, float) and not math.isfinite(value) or isinstance(value, str) and len(value) > 2000 or isinstance(value, dict) and len(value) > 2000:
        raise LibraryError("this file holds something that is not a test")
    for v in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        _plain(v, depth + 1)
    return value


def _moment(value):
    try:
        return datetime.fromisoformat(value).isoformat()
    except (TypeError, ValueError):
        return None


def unpack(library, raw):
    """Put the tests of a file in the library; all of them, or none when one is not right. Returns their ids."""
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise LibraryError("this is not a file with tests of HeatMind Lab")
    if raw.get("format_version") != FORMAT_VERSION:
        raise LibraryError("this file was made by a newer version: update the app first")
    tests = raw.get("tests")
    if not isinstance(tests, list) or not 1 <= len(tests) <= MAX_TESTS or not all(isinstance(t, dict) for t in tests):
        raise LibraryError("this file holds no tests")
    made, groups = [], {}
    try:
        for test in tests:
            run_id = uuid.uuid4().hex[:16]
            with library.storing(run_id):
                made.append(_one(library, run_id, test, groups))
    except BaseException as exc:
        for run_id in made:
            shutil.rmtree(library._dir(run_id), ignore_errors=True)
        if isinstance(exc, (ValueError, KeyError, TypeError, AttributeError, RegistryError)) and not isinstance(exc, LibraryError):
            raise LibraryError(f"a test in this file is damaged: {exc}") from None
        raise
    return made


def _one(library, run_id, test, groups):
    given, steps = test["manifest"], test["steps"]
    if given.get("kind") not in ("replay", "twin", "boptest") or given.get("status") not in ("complete", "stopped") or not isinstance(given.get("config"), dict):
        raise LibraryError("this file holds a kind of test this app does not know")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_CONTRACT_STEPS:
        raise LibraryError("a test in this file has no curves")
    _plain({k: test.get(k) for k in ("manifest", "report", "case", "meta")})
    house = houses.normalize({k: v for k, v in test["house"].items() if k != "id"}) if test.get("house") else None
    case = simcase.normalize_case(test["case"]) if test.get("case") else None
    folder = os.path.join(str(library.registry.runs), run_id)
    os.mkdir(folder)
    try:
        with open(os.path.join(folder, "contract.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"meta": {**test["meta"], "case": run_id}}, allow_nan=False) + "\n")
            for row in steps:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
        inspect_contract(library.registry._artifact(run_id, "contract", required=True))
        manifest = {"manifest_version": 1, "run_id": run_id, "kind": given["kind"], "status": given["status"],
                    "case_name": _text(str(given.get("case_name") or ""), 80, "case"), "engine_version": _text(str(given.get("engine_version") or ""), 60, "version"),
                    "created_at": _moment(given.get("created_at")) or now(), "completed_at": _moment(given.get("completed_at")), "config": copy.deepcopy(given["config"]),
                    "report_ok": given.get("report_ok") is True, "shared": now(),
                    "files": {k: f"runs/{run_id}/{v}" for k, v in {"manifest": "run.json", "report": "report.json", "contract": "contract.jsonl"}.items()}}
        w = given.get("what_if")
        if isinstance(w, dict) and isinstance(w.get("change"), dict):          # a group stays together, next to the groups that are here
            manifest["what_if"] = {"group": groups.setdefault(str(w.get("group")), uuid.uuid4().hex[:8]), "group_name": _text(str(w.get("group_name") or ""), 80, "name"),
                                   "label": _text(str(w.get("label") or ""), 80, "label"), "reference": w.get("reference") is True,
                                   "way": w.get("way") if w.get("way") in ("ahead", "back", "free") else "free", "change": w["change"]}
        write_json(os.path.join(folder, "report.json"), test["report"] if isinstance(test.get("report"), dict) else {})
        if house:
            write_json(os.path.join(folder, "house.json"), house)
        if case:
            write_json(os.path.join(folder, "case.json"), case)
        write_json(os.path.join(folder, "run.json"), manifest)
        if test.get("name"):
            library.about(run_id, name=_text(test["name"], 80, "name"))
        library.card(run_id)                                    # it can be read: otherwise it does not belong here
        library.settings(run_id)
        library._series(run_id, 100)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return run_id
