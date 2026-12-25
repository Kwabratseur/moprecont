"""One library for everything that was simulated: BOPTEST tests, replays and periods of the twin.

Every test is a folder of the run registry (``bench.run_registry``), so what the MCP server runs is in the list
too. This module adds what a person does with them: a name, a note, a trash, a comparison that says when it is
not fair, and the settings to run a test again.

A replay used to be overwritten by the next one. Now a finished replay is kept, and one that was stopped or
replaced as well, once it simulated a day.
"""
import copy
import functools
import json
import math
import os
import re
import shutil
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from bench import houses, run_pages
from bench.boptest_data import OFFICIAL_RUNS
from bench.replay_to_contract import convert as convert_replay
from bench.run_registry import RUN_ID_RE, RegistryError, RunRegistry, hash_live_case_sequence, inspect_contract, make_case_key
from moprecont import __version__, simcase

ABOUT = "about.json"
MAX_NAME, MAX_NOTE, MAX_COMPARE, MAX_POINTS = 80, 2000, 6, 1500
LIMITS = {"comfort_hi": "a thermostat above what is allowed", "comfort_lo": "a thermostat below the comfort limit",
          "battery_power": "more battery power than it can give", "fuse": "more power than the main fuse allows",
          "backup": "a battery without its reserve"}
KEEP_S = 86400.0                              # a stopped replay is kept from one simulated day on
# what stands in a house and may differ in a fair "what if"; everything else is the building itself
EQUIPMENT = {"battery_kwh", "battery_kw", "car_kwh", "car_kw", "pv_kwp", "heat_pump_kw", "fuse_a", "phases", "devices"}
LABELS = {"id", "name", "source", "schema"}
SHELL = {"insulation", "ground_w_k"}           # better insulated is still the same house; per room that is:
ROOM_SHELL = {"loss_w_k", "strength_w_k"}
METRICS = {"cost": "cost_eur", "energy": "energy_kwh", "kwh": "kwh", "cold": "kh_under", "warm": "kh_over", "hp": "hp_kwh", "kept": "kept_eur"}


class LibraryError(ValueError):
    pass


def _whole(store):
    """Gives ``store`` the id of a new test, which is only in the list once all of it is stored."""
    @functools.wraps(store)
    def keep(self, *args, **kwargs):
        run_id = uuid.uuid4().hex[:16]
        with self.storing(run_id):
            return store(self, run_id, *args, **kwargs)
    return keep


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, allow_nan=False, indent=1)
    os.replace(path + ".tmp", path)


def _text(value, limit, what):
    if not isinstance(value, str) or len(value) > limit or any(ord(c) < 32 and c not in "\n\t" for c in value):
        raise LibraryError(f"{what} must be text of at most {limit} characters")
    return value.strip()


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def flatten(value, prefix=""):
    """{"a": {"b": 1}} -> {"a.b": 1}; a list stays one value."""
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flatten(item, f"{prefix}{key}.").items()}
    return {prefix[:-1]: value}


def building(house):
    """A digest of the building alone: another battery, other panels or better insulation do not make it another house."""
    if not house:
        return None
    return houses.digest({**{k: v for k, v in house.items() if k not in EQUIPMENT | LABELS | SHELL},
                          "rooms": [{k: v for k, v in r.items() if k not in ROOM_SHELL} for r in house.get("rooms") or []]})


def shell(house):
    return house and ([house.get(k) for k in sorted(SHELL)], [[r.get(k) for k in sorted(ROOM_SHELL)] for r in house.get("rooms") or []])


class Library:
    def __init__(self, data_dir):
        self.registry = RunRegistry(data_dir)
        self.lock = threading.Lock()
        self.cache = {}
        self.half = set()                    # ids of tests that are being stored now
        self.since = now()
        self.busy = lambda: set()            # ids of tests that run now; the server knows

    # ------------------------------------------------------------------ files of one test
    def _dir(self, run_id):
        """The folder of a test; an id that is not one never becomes a path."""
        try:
            return str(self.registry._run_dir(run_id))
        except RegistryError as exc:
            raise LibraryError(str(exc)) from None

    def _read(self, run_id, name):
        """A JSON file of a test, {} when it is not there or damaged."""
        path = os.path.join(self._dir(run_id), name)
        try:
            if os.path.islink(path):
                return {}
            with open(path, encoding="utf-8") as fh:
                value = json.load(fh)
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def pages(self, run_id):
        """The folder with the moments of a test for HeatMind's own pages; there may be none in it."""
        return os.path.join(self._dir(run_id), "pages")

    def feed(self, run_id):
        """Path of the replay feed of a test, or None when it has none."""
        path = os.path.join(self._dir(run_id), "live.jsonl")
        return path if os.path.isfile(path) and not os.path.islink(path) else None

    @contextmanager
    def storing(self, run_id):
        """Leave a test out of the list meanwhile: without its last file, run.json, it looked like a failed one."""
        self.half.add(run_id)
        try:
            yield
        finally:
            self.half.discard(run_id)

    def _ids(self):
        half = set(self.half)                # first, so one that is ready while we look is only later in the list
        return [p.name for p in self.registry.runs.iterdir()
                if RUN_ID_RE.fullmatch(p.name) and p.name not in half and not p.is_symlink() and p.is_dir()]

    # ------------------------------------------------------------------ the list
    def card(self, run_id):
        """What the list shows of one test. Reports can be large, so a card is only made anew after a change."""
        folder = self._dir(run_id)
        stamp = []
        for name in ("run.json", "report.json", ABOUT):
            try:
                stamp.append(os.stat(os.path.join(folder, name)).st_mtime_ns)
            except FileNotFoundError:
                stamp.append(0)
        known = self.cache.get(run_id)
        if known is None or known[0] != stamp:
            known = self.cache[run_id] = (stamp, self._card(run_id, folder))
        card = dict(known[1])
        if card["status"] == "running" and card["created_at"] and card["created_at"] < self.since and run_id not in self.busy():
            card.update(status="stopped", error="the app was closed while this test was running")
        return card

    def _card(self, run_id, folder):
        manifest, report, about = self._read(run_id, "run.json"), self._read(run_id, "report.json"), self._read(run_id, ABOUT)
        config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
        kind = manifest.get("kind") or ("boptest" if report.get("testcase") else "replay")
        status = manifest.get("status") or ("complete" if report else "failed")
        realized = isinstance(report.get("baseline"), dict) and isinstance(report.get("mpc"), dict)
        sides = {side: {key: _number(report[source].get(name)) for key, name in METRICS.items()}
                 for side, source in (("base", "baseline"), ("mpc", "mpc"))} if realized else \
            {"base": {"cost": _number(report.get("cost_base"))}, "mpc": {"cost": _number(report.get("cost_plan"))}} if report else None
        if sides and _number(report.get("stored_eur")):
            sides["stored"] = _number(report["stored_eur"])               # worth of what is left in battery and car, against the other house
        if sides and isinstance(report.get("measured"), dict):
            sides["measured"] = {k: _number(report["measured"].get(k)) for k in ("cost", "kwh", "hp_kwh", "kept")}
        gate = report.get("gate") if isinstance(report.get("gate"), dict) else {}
        house = self._read(run_id, "house.json")
        size = sum(e.stat(follow_symlinks=False).st_size for e in os.scandir(folder) if e.is_file(follow_symlinks=False))
        days = _number(config.get("eval_days") if kind == "boptest" else config.get("days"))
        return {"id": run_id, "kind": kind, "status": status, "name": about.get("name") or "", "note": about.get("note") or "",
                "trashed": bool(about.get("trashed_at")), "created_at": manifest.get("created_at"), "completed_at": manifest.get("completed_at"),
                "version": manifest.get("engine_version"), "case": manifest.get("case_name") or report.get("testcase"),
                "scenario": config.get("scenario") or None, "start_day": _number(config.get("start_day") or report.get("start_day")),
                "days": days, "days_done": _number(config.get("days_done")) if status == "stopped" else days,
                "seed": config.get("seed"), "house": house.get("name"), "error": reason(manifest["error"]) if manifest.get("error") else manifest.get("error_type"),
                "realized": realized, "metrics": sides, "ok": report.get("ok") if isinstance(report.get("ok"), bool) else None,
                "gate": gate.get("passed") if isinstance(gate.get("passed"), bool) else None,
                "feed": os.path.isfile(os.path.join(folder, "live.jsonl")), "contract": os.path.isfile(os.path.join(folder, "contract.jsonl")),
                "size": size, "shared": bool(manifest.get("shared")), "what_if": manifest.get("what_if") if isinstance(manifest.get("what_if"), dict) else None}

    def list(self):
        cards = []
        ids = self._ids()
        for run_id in ids:
            try:
                cards.append(self.card(run_id))
            except (OSError, LibraryError, TypeError, AttributeError):
                continue                                                 # somebody else's folder, or a damaged one
        self.cache = {k: v for k, v in self.cache.items() if k in set(ids)}
        cards.sort(key=lambda c: c["created_at"] or "", reverse=True)
        return {"runs": cards, "size": sum(c["size"] for c in cards)}

    # ------------------------------------------------------------------ manage
    def about(self, run_id, **change):
        with self.lock:
            about = self._read(run_id, ABOUT)
            about.update(change)
            write_json(os.path.join(self._dir(run_id), ABOUT), {k: v for k, v in about.items() if v})
        return self.card(run_id)

    def describe(self, raw):
        change = {key: _text(raw[key], limit, key) for key, limit in (("name", MAX_NAME), ("note", MAX_NOTE)) if key in raw}
        if not change:
            raise LibraryError("name or note is required")
        return {"run": self.about(self._one(raw), **change)}

    @staticmethod
    def _one(raw):
        if not isinstance(raw.get("id"), str):
            raise LibraryError("id is required")
        return raw["id"]

    @staticmethod
    def _many(raw):
        ids = raw.get("ids")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 500 or any(not isinstance(i, str) for i in ids):
            raise LibraryError("ids must be a list of tests")
        return list(dict.fromkeys(ids))

    def trash(self, raw, away=True):
        ids = self._many(raw)
        if away and any(self.card(i)["status"] == "running" for i in ids):
            raise LibraryError("a test that is running cannot be deleted; stop it first")
        for run_id in ids:
            self.about(run_id, trashed_at=now() if away else None)
        return {"ids": ids}

    def delete(self, raw):
        """For good, and only from the trash."""
        ids = self._many(raw)
        if not all(self.card(i)["trashed"] for i in ids):
            raise LibraryError("only a test in the trash can be deleted for good")
        for run_id in ids:
            shutil.rmtree(self._dir(run_id))
        return {"ids": ids}

    # ------------------------------------------------------------------ keep what was simulated
    def _new(self, run_id, kind, case_name, config, created_at=None):
        folder = os.path.join(str(self.registry.runs), run_id)
        os.mkdir(folder)
        files = {"manifest": "run.json", "report": "report.json", "contract": "contract.jsonl"}
        return folder, {"manifest_version": 1, "run_id": run_id, "kind": kind, "status": "running", "case_name": case_name,
                        "engine_version": __version__, "created_at": created_at or now(), "config": config,
                        "files": {k: f"runs/{run_id}/{v}" for k, v in files.items()}}

    @_whole
    def keep_replay(self, run_id, live, out, log, settings, case, house, status, created_at=None, name=""):
        """Store a replay that ended: ``status`` is complete, stopped or failed. Returns its id, None when there
        was less than a day to keep."""
        last = _read_feed(live)
        done_s = (last["t"] - last["first_t"] + last["step_s"]) if last else 0.0
        if status == "stopped" and done_s < KEEP_S:
            return None
        config = {**settings, "thermal": bool(settings.get("thermal")), "outlook": bool(settings.get("outlook"))}
        if status == "stopped":
            config["days_done"] = round(done_s / 86400.0, 3)
        folder, manifest = self._new(run_id, "replay", settings.get("scenario") or "synthetic_year", config, created_at)
        report = None
        try:
            write_json(os.path.join(folder, "case.json"), case)
            if house:
                write_json(os.path.join(folder, "house.json"), house)
            if os.path.isfile(log):
                shutil.copyfile(log, os.path.join(folder, "replay.log"))
            if last:
                feed = os.path.join(folder, "live.jsonl")
                _read_feed(live, feed)
                manifest["files"]["live"] = f"runs/{run_id}/live.jsonl"
                contract = os.path.join(folder, "contract.jsonl")
                convert_replay(feed, contract, case=run_id)
                run_pages.copy(live + ".pages", os.path.join(folder, "pages"))
                report = _load(out) if status == "complete" or last["done"] else None   # the end can be reached with a limit broken
                report = report or _partial_report(last, settings)
                write_json(os.path.join(folder, "report.json"), report)
                summary, _ = inspect_contract(self.registry._artifact(run_id, "contract", required=True))
                sha = hash_live_case_sequence(self.registry._artifact(run_id, "live", required=True))
                key = {**config, **({"house": houses.digest(house)} if house else {})}
                manifest.update(case_sha256=sha, report_ok=report.get("ok"),
                                case_key=make_case_key("replay", manifest["case_name"], key, summary["goals_sha256"], __version__, case_sha256=sha))
            else:
                status = "failed"
            if status == "failed":
                manifest.update(error_type="ReplayError", error=broken(report) or reason(_tail(log)))
        except (OSError, ValueError) as exc:
            status = "failed"
            manifest.update(error_type=type(exc).__name__, error=str(exc)[:500])
        manifest.update(status=status, completed_at=now())
        write_json(os.path.join(folder, "run.json"), manifest)
        if name:
            self.about(run_id, name=name[:MAX_NAME])
        return run_id

    @_whole
    def keep_twin(self, run_id, twin, status, house, controls=None, name="", what_if=None, measured=None, engine=None):
        """Store what the simulated house of the app lived through since its start, or the result of a "what if":
        ``what_if`` holds {group, group_name, label, reference, way, start, change}."""
        keys, rows = twin.get("keys") or [], twin.get("rows") or []
        if len(rows) < 2:
            raise LibraryError("the simulated house has not lived long enough yet")
        at, step = {k: i for i, k in enumerate(keys)}, float(status.get("step_s") or 900.0)
        result = status.get("twin") or {}
        since = float(result.get("since") or rows[0][at["t"]])      # the rows are its last seven days, the totals go back to the start
        days = round((rows[-1][at["t"]] - since) / 86400.0, 3)
        config = {"days": days, "step_s": step, "seed": status.get("seed"), "scenario": status.get("scenario"), "thermal": True,
                  "outlook": bool(what_if), "controls": controls or {}, **({"weather": {"month": status["month"], "spell": status.get("spell")}} if (status.get("month") or 1) != 1 or status.get("spell") else {})}
        if what_if:
            change = what_if.get("change") or {}
            config.update(way=what_if["way"], start=what_if.get("start"), contract=change.get("contract") or {"kind": "same"}, wish_k=change.get("wish_k", 0.0))
        folder, manifest = self._new(run_id, "twin", status.get("scenario") or ("real_house" if config.get("start") else "dutch_market"), config)
        manifest["engine_version"] = engine or __version__
        if what_if:
            manifest["what_if"] = {k: what_if.get(k) for k in ("group", "group_name", "label", "reference", "way", "change")}
        meta = {"contract_version": "1.1", "case": run_id, "source": "replay", "step_s": step, "zones": ["heated rooms"],
                "cost_basis": "realized_electric", "thermal_trajectories": "independent"}
        with open(os.path.join(folder, "contract.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"meta": meta}) + "\n")
            for row in rows:
                line = {"t": row[at["t"]] - since}
                for side, word in (("base", "without"), ("mpc", "with")):
                    series = {"T": {"heated rooms": row[at["temp_" + word]]}, "P": row[at["grid_" + word]], "price": row[at["price"]],
                              "cost_cum": row[at["cost_" + word]], "t_out": row[at["t_out"]], "hp_el_w": row[at["hp_" + word]],
                              "soc_pct": row[at["soc_" + word]]}
                    line[side] = {k: v for k, v in series.items() if v is not None}
                fh.write(json.dumps(line, allow_nan=False) + "\n")
        def side(word):
            m = result.get(word) or {}
            return {"cost_eur": m.get("cost"), "kwh": m.get("kwh"), "hp_kwh": m.get("hp_kwh"), "kh_under": m.get("cold_kh"),
                    **{k: m[v] for k, v in (("kept_eur", "kept"), ("sold_kwh", "sold_kwh"), ("devices", "devices")) if v in m}}
        write_json(os.path.join(folder, "report.json"), {"ok": True, "days": days, "step_s": step, "seed": status.get("seed"),
                                                         "scenario": status.get("scenario"), "baseline": side("without"), "mpc": side("with"),
                                                         "stored_eur": result.get("stored_eur"), "saved_eur": result.get("saved_eur"),
                                                         **({"measured": {k: measured.get(k) for k in ("cost", "kwh", "hp_kwh", "kept")}} if measured else {})})
        if measured:
            write_json(os.path.join(folder, "measured.json"), measured)
        write_json(os.path.join(folder, "house.json"), house)
        manifest.update(status="complete", completed_at=now(), report_ok=True,
                        case_key=make_case_key("replay", manifest["case_name"], {**config, "house": houses.digest(house)}, None, engine or __version__))
        write_json(os.path.join(folder, "run.json"), manifest)
        if name:
            self.about(run_id, name=name[:MAX_NAME])
        return run_id

    # ------------------------------------------------------------------ look at one, compare several
    def settings(self, run_id):
        """Everything that was chosen for a test, as one flat list."""
        manifest, case, house = self._read(run_id, "run.json"), self._read(run_id, "case.json"), self._read(run_id, "house.json")
        config = {k: v for k, v in (manifest.get("config") or {}).items() if k != "days_done"}
        out = {"kind": manifest.get("kind"), "version": manifest.get("engine_version"), "case": manifest.get("case_name"), **flatten(config)}
        if case:
            goals = copy.deepcopy(case)
            wishes = {r["name"] for r in house.get("rooms") or [] if r.get("heated")}
            if wishes and isinstance(goals.get("goals"), dict):        # not the rooms of another house
                goals["goals"] = simcase.for_rooms(goals["goals"], wishes)
            out.update({k: v for k, v in flatten(goals).items() if not k.startswith(("schema", "case_id", "scenario"))})
        if house:
            out.update({f"house.{k}": v for k, v in house.items() if k not in ("rooms", "model", "schema", "id", "source", "devices")})
            out.update({f"house.devices.{k}": v for k, v in (house.get("devices") or {}).items()})
            for r in house.get("rooms") or []:
                out.update({f"house.{r['name']}.{k}": v for k, v in r.items() if k != "name"})
            out.update(flatten({"house": {"model": house.get("model") or {}}}))
        return {k: v for k, v in out.items() if v is not None}

    def get(self, run_id):
        card, report = self.card(run_id), self._read(run_id, "report.json")
        logs = report.pop("logs", None)
        log = os.path.join(self._dir(run_id), "replay.log")
        return {"run": card, "settings": self.settings(run_id), "report": report, "log": _tail(log),
                "house": self._read(run_id, "house.json") or None, "has_logs": bool(logs)}

    def compare(self, ids):
        """The tests next to each other, what differs, and per test why it cannot be compared fairly with the first."""
        ids = self._many({"ids": ids})
        if len(ids) > MAX_COMPARE:
            raise LibraryError(f"at most {MAX_COMPARE} tests at a time")
        cards = [self.card(i) for i in ids]
        if any(not c["contract"] for c in cards):
            raise LibraryError("a test without results cannot be compared")
        chosen = [self.settings(i) for i in ids]
        keys = [k for k in dict.fromkeys(k for s in chosen for k in s) if len({json.dumps(s.get(k), sort_keys=True) for s in chosen}) > 1]
        first = (cards[0], self._read(ids[0], "house.json"), chosen[0])
        return {"runs": cards, "differs": [{"key": k, "values": [s.get(k) for s in chosen]} for k in keys],
                "unfair": [[]] + [unfair(first, (c, self._read(c["id"], "house.json"), s)) for c, s in zip(cards[1:], chosen[1:])]}

    def series(self, ids, points=600):
        """The curves of the tests, averaged to at most ``points`` steps. ``h`` counts hours since the start."""
        ids = self._many({"ids": ids})
        if len(ids) > MAX_COMPARE or type(points) is not int or not 10 <= points <= MAX_POINTS:
            raise LibraryError(f"at most {MAX_COMPARE} tests and {MAX_POINTS} points")
        return {"series": {i: self._series(i, points) for i in ids}}

    def _series(self, run_id, points):
        try:
            path = self.registry._artifact(run_id, "contract", required=True)
        except RegistryError as exc:
            raise LibraryError(str(exc)) from None
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()][1:]
        size = max(1, math.ceil(len(rows) / points))
        start = 0.0 if self._read(run_id, "run.json").get("kind") == "twin" else rows[0]["t"]      # a long twin period kept its last week
        out = {"h": [], "price": [], "t_out": [], **{f"{k}_{s}": [] for s in ("base", "mpc") for k in ("cost", "power", "temp", "soc")}}

        def mean(values):
            values = [v for v in values if v is not None]
            return round(sum(values) / len(values), 4) if values else None
        for i in range(0, len(rows), size):
            group = rows[i:i + size]
            out["h"].append(round((group[-1]["t"] - start) / 3600.0, 3))
            for key in ("price", "t_out"):
                out[key].append(mean([(r.get("mpc") or r.get("base") or {}).get(key) for r in group]))
            for side in ("base", "mpc"):
                part = [r.get(side) or {} for r in group]
                out["cost_" + side].append(next((p["cost_cum"] for p in reversed(part) if p.get("cost_cum") is not None), None))
                out["power_" + side].append(mean([p.get("P") for p in part]))
                out["temp_" + side].append(mean([mean((p.get("T") or {}).values()) for p in part]))
                out["soc_" + side].append(mean([p.get("soc_pct") for p in part]))
        return {k: v for k, v in out.items() if any(x is not None for x in v)}

    def again(self, run_id):
        """(kind, settings, case, house) to run a test again."""
        manifest = self._read(run_id, "run.json")
        config = dict(manifest.get("config") or {})
        if not config:
            raise LibraryError("this test is too old to run again: its settings were not stored")
        config.pop("days_done", None)
        return manifest.get("kind"), config, self._read(run_id, "case.json") or None, self._read(run_id, "house.json") or None


# A house with hot water or cooling uses more than one without, and so do people who shower longer.
HABITS = [f"devices.{name}.enabled" for name in simcase.CAPABILITY_ENGINE] + ["devices.dhw.showers", "devices.dhw.minutes"]


def unfair(a, b):
    """Why test ``b`` cannot be compared fairly with ``a``: codes, the serious ones first.

    Serious (another building, period, weather, devices or way of counting) means that only the saving of each test against
    its own baseline says something. The others are choices that explain a part of the difference."""
    (ca, ha, sa), (cb, hb, sb) = a, b
    part = lambda settings, word: {k: v for k, v in settings.items() if k.startswith(word)}
    out = []
    if (ca["kind"] == "boptest") != (cb["kind"] == "boptest") or ca["kind"] == "boptest" and ca["case"] != cb["case"] or building(ha) != building(hb):
        out.append("building")
    if (ca["days_done"], ca["start_day"]) != (cb["days_done"], cb["start_day"]) or \
            ca["kind"] == "boptest" and _period(ca["scenario"]) != _period(cb["scenario"]):
        out.append("period")
    if ca["seed"] != cb["seed"] or (ca["kind"] == "twin") != (cb["kind"] == "twin") or sa.get("start") != sb.get("start") or part(sa, "weather.") != part(sb, "weather."):
        out.append("weather")
    own = lambda config, house: config["kind"] == "twin" and set((house or {}).get("devices") or ())            # in a replay the case tells
    if any(sa.get(key) != sb.get(key) for key in HABITS) or own(ca, ha) != own(cb, hb):
        out.append("devices")
    if ca["realized"] != cb["realized"]:
        out.append("basis")
    if not ca["realized"] and not cb["realized"]:
        out.append("plan")
    if sa.get("step_s", sa.get("step")) != sb.get("step_s", sb.get("step")):
        out.append("step")
    if "building" not in out and shell(ha) != shell(hb):
        out.append("insulation")
    if "building" not in out and ha and any(ha.get(k) != hb.get(k) for k in EQUIPMENT - {"devices"}):
        out.append("equipment")
    if _prices(ca["scenario"]) != _prices(cb["scenario"]) or part(sa, "contract.") != part(sb, "contract."):
        out.append("prices")
    both = lambda key: all(settings.get(".".join([*key.split(".")[:2], "enabled"])) for settings in (sa, sb))     # what a device that is off is set to says nothing
    chosen = lambda settings: {k: v for k, v in part(settings, "devices.").items() if k not in HABITS and both(k)}
    if part(sa, "goals.") != part(sb, "goals.") or chosen(sa) != chosen(sb) or sa.get("wish_k", 0) != sb.get("wish_k", 0):
        out.append("wishes")
    if ca["version"] != cb["version"]:
        out.append("version")
    return out


def _period(scenario):
    """The weeks of an official BOPTEST scenario (without its prices); None for the others."""
    return OFFICIAL_RUNS.get(scenario, (None,))[0]


def _prices(scenario):
    return OFFICIAL_RUNS[scenario][1] if scenario in OFFICIAL_RUNS else scenario


def _load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _tail(path, size=6000):
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, fh.seek(0, os.SEEK_END) - size))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def reason(text):
    """One line out of the end of a log: the last exception with its message, else the last line."""
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    raised = [line for line in lines if re.match(r"([\w.]*(Error|Exception|Interrupt|Exit)|[A-Z]\w*Warning): \S", line)]
    return (raised or lines or ["it stopped without a message"])[-1][:300]


def broken(report):
    """What went wrong in a replay that reached its end: its first error, else the limits it did not keep."""
    where = {name: cycles for name, cycles in ((report or {}).get("violations") or {}).items() if cycles}
    if where.get("errors"):
        return reason(str(where["errors"][0][1]))
    said = []
    for name, cycles in where.items():
        numbers = [str(c) for c in cycles if isinstance(c, int)]
        said.append(LIMITS.get(name, name) + (f" (cycle {', '.join(numbers[:4])}{', ...' if len(numbers) > 4 else ''})" if numbers else ""))
    return "limit not kept: " + "; ".join(said) if said else None


def _read_feed(live, copy_to=None):
    """The first and last cycle of a feed: {t, first_t, step_s, row, done}, None without any. ``copy_to`` gets every
    complete line: the last one can be cut off when the replay was stopped while it wrote."""
    first = last = None
    done = False
    try:
        with open(live, encoding="utf-8") as fh, open(copy_to or os.devnull, "w", encoding="utf-8") as out:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                out.write(line)
                done = done or bool(row.get("done"))
                if not row.get("done") and "error" not in row and "t" in row:
                    first, last = first or row, row
    except OSError:
        return None
    return {"t": last["t"], "first_t": first["t"], "step_s": last.get("step_s") or 3600.0, "row": last,
            "done": done} if last else None


def _partial_report(last, settings):
    """What a replay that was stopped had reached."""
    row = last["row"]
    out = {"ok": None, "stopped": True, "days": settings.get("days"), "step_s": settings.get("step_s"), "seed": settings.get("seed"),
           "cost_plan": row.get("cost_plan"), "cost_base": row.get("cost_base")}
    real = row.get("realized")
    if isinstance(real, dict) and row.get("thermal_mode") == "independent":
        for key, side in (("baseline", "base"), ("mpc", "mpc")):
            r = real.get(side) or {}
            out[key] = {"cost_eur": r.get("cost_cum"), "kwh": r.get("energy_kwh_cum"), "hp_kwh": r.get("hp_kwh_cum"),
                        "kh_under": r.get("under_kh_cum"), "kh_over": r.get("over_kh_cum")}
    return out
