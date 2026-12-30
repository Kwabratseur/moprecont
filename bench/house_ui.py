"""The houses behind the app: which one is lived in, your own ones, and the process that simulates it.

``HouseBook`` keeps the documents (see ``bench.houses``) in the data folder: ``house.json`` is the chosen house
and ``houses/`` holds the ones somebody saved. ``HouseRunner`` starts ``bench.local_house``, passes commands on
and serves its files."""
import json
import os
import subprocess
import threading
import time
import uuid

from bench import houses, weather
from bench.local_house import MAX_SPEED
from bench.runtime import house_command, new_group
from bench.scenarios import list_scenarios

FILES = ("mpc.json", "live.json", "states.json", "twin.json")


class HouseError(ValueError):
    pass


def _number(raw, key, lo, hi, integer=False):
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi \
            or integer and value != int(value):
        raise HouseError(f"{key} must be {'an integer' if integer else 'a number'} between {lo} and {hi}")
    return int(value) if integer else float(value)


class HouseBook:
    MAX_SAVED = 200

    def __init__(self, data_dir):
        self.current_path = os.path.join(data_dir, "house.json")
        self.dir = os.path.join(data_dir, "houses")
        self.lock = threading.Lock()

    def current(self, lang="en"):
        """The chosen house; a file that is damaged counts as no choice."""
        try:
            return houses.load(self.current_path) or houses.example(lang)
        except (OSError, ValueError):
            return houses.example(lang)

    def chosen(self):
        """Path of the chosen house for a simulation, None when nobody chose one."""
        return self.current_path if os.path.isfile(self.current_path) else None

    def saved(self):
        out = []
        try:
            names = sorted(os.listdir(self.dir))
        except FileNotFoundError:
            return out
        for name in names:
            if name.endswith(".json"):
                try:
                    out.append(houses.load(os.path.join(self.dir, name)))
                except (OSError, ValueError):
                    continue
        return sorted((h for h in out if h), key=lambda h: h["name"].lower())

    def overview(self, lang="en"):
        def card(h):
            return {"house": h, "facts": houses.facts(h)}
        current = self.current(lang)
        return {"current": card(current), "standard": [card(h) for h in houses.standard(lang)], "saved": [card(h) for h in self.saved()]}

    @staticmethod
    def check(raw):
        """The complete house and what it needs; ``again`` names sizes to estimate anew, ``insulation`` and ``type``
        renovate it."""
        house, again = raw.get("house"), raw.get("again") or []
        if not isinstance(again, list) or set(again) - {"loss_w_k", "strength_w_k", "ground_w_k", "vent_m3h", "window_sun_w"}:
            raise HouseError("again names fields that are not estimated")
        if isinstance(house, dict) and again:
            house = {**{k: v for k, v in house.items() if k not in again},
                     "rooms": [{k: v for k, v in r.items() if k not in again} if isinstance(r, dict) else r
                               for r in house.get("rooms") or []]}
        house = houses.normalize(house)
        if raw.get("insulation") is not None or raw.get("type") is not None:
            house = houses.renovate(house, raw.get("insulation"), raw.get("type"))
        return {"house": house, "facts": houses.facts(house)}

    @staticmethod
    def _write(path, house):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)      # it may be somebody's real house
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(house, fh, indent=1, ensure_ascii=False)
        os.replace(path + ".tmp", path)

    def use(self, raw):
        house = houses.normalize(raw.get("house"))
        with self.lock:
            self._write(self.current_path, house)
        return house

    def save(self, raw):
        """Keep a house under its own id; a standard one or a copy gets a new id."""
        house = houses.normalize(raw.get("house"))
        with self.lock:
            taken = {h["id"] for h in self.saved()}
            if house["id"] not in taken or house["source"] == "standard":
                if len(taken) >= self.MAX_SAVED:
                    raise HouseError("there is no room for more houses: delete one first")
                base = houses.slug(house["name"])[:50]
                house["id"] = next(i for i in (f"my_{base}{f'_{n}' if n else ''}" for n in range(self.MAX_SAVED + 1)) if i not in taken)
            if house["source"] == "standard":
                house["source"] = "own"
            self._write(os.path.join(self.dir, house["id"] + ".json"), house)
        return {"house": house, "facts": houses.facts(house)}

    def delete(self, raw):
        with self.lock:
            if raw.get("id") not in [h["id"] for h in self.saved()]:
                raise HouseError("this house is not in your list")
            os.remove(os.path.join(self.dir, raw["id"] + ".json"))
        return {"deleted": raw["id"]}


class HouseRunner:
    def __init__(self, data_dir, env=None, book=None):
        self.book = book
        self.dir = os.path.join(data_dir, "house")
        self.env = env
        self.proc = None
        self.lock = threading.Lock()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def file(self, name):
        return os.path.join(self.dir, name) if name in FILES else None

    def status(self):
        try:
            with open(os.path.join(self.dir, "status.json"), encoding="utf-8") as fh:
                out = json.load(fh)
        except (OSError, ValueError):
            out = {}
        if not self.running():
            out["state"] = "stopped" if self.proc is None or self.proc.returncode == 0 else "failed"
        elif not out:
            out["state"] = "starting"
        return out

    def start(self, raw):
        lang, speed = raw.get("lang", "en"), raw.get("speed", 900)
        if lang not in houses.LANGS:
            raise HouseError(f"lang must be one of {', '.join(sorted(houses.LANGS))}")
        args = ["--out", self.dir, "--lang", lang, "--speed", str(_number({"speed": speed}, "speed", 0, MAX_SPEED))]
        args += self._scenario(raw)
        if self.book:
            args += ["--house", self.book.current_path]       # read at every new start; without the file the example house
        with self.lock:
            if self.running():
                return self.status()
            os.makedirs(self.dir, exist_ok=True)
            for name in (*FILES, "status.json"):
                try:
                    os.remove(os.path.join(self.dir, name))
                except FileNotFoundError:
                    pass
            with open(os.path.join(self.dir, "house.log"), "w") as log:
                self.proc = subprocess.Popen(house_command(args), cwd=self.dir, env=self.env, text=True, encoding="utf-8",
                                             stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, **new_group())
        return self.status()

    @staticmethod
    def _scenario(raw):
        out = []
        if raw.get("scenario"):
            if raw["scenario"] not in list_scenarios():
                raise HouseError("unknown scenario")
            out += ["--scenario", raw["scenario"]]
        if raw.get("seed") is not None:
            out += ["--seed", str(_number(raw, "seed", 0, 2**31 - 1, integer=True))]
        if raw.get("month") is not None:
            out += ["--month", str(_number(raw, "month", 1, 12, integer=True))]
        if raw.get("spell") is not None:
            if raw["spell"] not in weather.SPELL_K:
                raise HouseError("spell must be heat or cold")
            out += ["--spell", raw["spell"]]
        return out

    def _send(self, msg):
        with self.lock:
            if not self.running():
                raise HouseError("the simulated house is not running")
            try:
                self.proc.stdin.write(json.dumps(msg) + "\n")
                self.proc.stdin.flush()
            except OSError:
                raise HouseError("the simulated house stopped") from None

    def command(self, action, raw):
        """start, stop, call, speed or reset with the body of the request."""
        if not isinstance(raw, dict):
            raise HouseError("JSON object required")
        if action == "start":
            return self.start(raw)
        if action == "stop":
            self.stop()
        elif action == "call" and raw.get("domain") == "mpc_heating" and raw.get("service") == "debug_report":
            return self._debug_report(raw.get("data") or {})
        elif action == "call":
            if not all(isinstance(raw.get(k), str) for k in ("domain", "service")) or not isinstance(raw.get("data", {}), dict):
                raise HouseError("domain, service and data are required")
            self._send({"cmd": "call", "domain": raw["domain"], "service": raw["service"], "data": raw.get("data") or {}})
        elif action == "speed":
            self._send({"cmd": "speed", "x": _number(raw, "x", 0, MAX_SPEED)})
        elif action == "reset":
            self._scenario(raw)
            self._send({"cmd": "reset", "scenario": raw.get("scenario") or None,
                        **{key: int(raw[key]) for key in ("seed", "month") if raw.get(key) is not None},
                        **({"spell": raw["spell"]} if raw.get("spell") else {})})
        else:
            raise HouseError("unknown action")
        return self.status()

    def _debug_report(self, data, wait_s=20.0):
        """Ask the house for its debug report: the answer Home Assistant gives too."""
        if not isinstance(data, dict) or set(data) - {"anonymise"} or not isinstance(data.get("anonymise", True), bool):
            raise HouseError("anonymise is true or false")
        ask, until = uuid.uuid4().hex, time.monotonic() + wait_s
        self._send({"cmd": "debug", "id": ask, "anonymise": data.get("anonymise", True)})
        while time.monotonic() < until and self.running():
            try:
                with open(os.path.join(self.dir, "debug.json"), encoding="utf-8") as fh:
                    got = json.load(fh)
                if got.get("id") == ask:
                    return {"response": {"house": {"text": got["text"]}}}
            except (OSError, ValueError):
                pass
            time.sleep(.05)
        raise HouseError("the simulated house gave no report")

    def stop(self):
        with self.lock:
            proc, self.proc = self.proc, None
            if proc is None:
                return
            try:
                proc.stdin.close()                  # the house ends by itself when its input closes
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait(timeout=5)
