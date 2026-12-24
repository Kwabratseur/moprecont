"""The simulated house behind the app: starts ``bench.local_house``, passes commands on, serves its files."""
import json
import os
import subprocess
import threading

from bench.local_house import MAX_SPEED, NAMES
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


class HouseRunner:
    def __init__(self, data_dir, env=None):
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
        if lang not in NAMES:
            raise HouseError(f"lang must be one of {', '.join(sorted(NAMES))}")
        args = ["--out", self.dir, "--lang", lang, "--speed", str(_number({"speed": speed}, "speed", 0, MAX_SPEED))]
        args += self._scenario(raw)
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
        elif action == "call":
            if not all(isinstance(raw.get(k), str) for k in ("domain", "service")) or not isinstance(raw.get("data", {}), dict):
                raise HouseError("domain, service and data are required")
            self._send({"cmd": "call", "domain": raw["domain"], "service": raw["service"], "data": raw.get("data") or {}})
        elif action == "speed":
            self._send({"cmd": "speed", "x": _number(raw, "x", 0, MAX_SPEED)})
        elif action == "reset":
            self._scenario(raw)
            self._send({"cmd": "reset", "scenario": raw.get("scenario") or None,
                        **({"seed": int(raw["seed"])} if raw.get("seed") is not None else {})})
        else:
            raise HouseError("unknown action")
        return self.status()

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
