"""The game behind the app: starts ``bench.game``, passes on what the player does and keeps the progress.

The progress is one file in the data folder (game.json): per mission the best stars, the best result and the plan
that gave it. Nothing here can reach a real house."""
import json
import os
import subprocess
import threading

from bench import game, game_home, houses
from bench.runtime import game_command, new_group

FILES = ("mpc.json", "live.json", "states.json", "review.json")


class GameRunner:
    def __init__(self, data_dir, env=None, houses_of=None):
        """``houses_of``: the HouseBook of the app, for the missions in the house of the player. It is only read."""
        self.homes = houses_of
        self.dir, self.path, self.env = os.path.join(data_dir, "game"), os.path.join(data_dir, "game.json"), env
        self.book, self.proc, self.lang, self.lock = game.load(), None, None, threading.RLock()

    # ------------------------------------------------------------------ progress
    def progress(self):
        """{"attempts": n, "missions": {id: {stars, attempts, score, values}}}; a damaged file counts as a new player."""
        try:
            with open(self.path, encoding="utf-8") as fh:
                kept = json.load(fh)
            done = {k: v for k, v in kept["missions"].items() if isinstance(v, dict) and v.get("stars") in (0, 1, 2, 3)}
            return {"attempts": int(kept["attempts"]), "counted": int(kept.get("counted", 0)), "missions": done}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return {"attempts": 0, "counted": 0, "missions": {}}

    def _keep(self, progress):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(progress, fh, indent=1)
        os.replace(self.path + ".tmp", self.path)

    def _count(self, now):
        """A finished attempt counts once; the best one stays."""
        with self.lock:
            kept = self.progress()
            if now["attempt"] <= kept["counted"]:
                return
            was = kept["missions"].get(now["mission"]) or {"stars": 0, "attempts": 0}
            week = (now.get("made") or {}).get("week")       # another week is another challenge: its first result counts, the stars stay
            fresh = week != was.get("week")
            better = "score" not in was or fresh or (now["stars"], now["score"]["saved_pct"]) > (was["stars"], was["score"]["saved_pct"])
            kept["missions"][now["mission"]] = {**was, **({"stars": max(now["stars"], was["stars"]), "score": now["score"], "values": now["values"], **({"week": week} if week else {})} if better else {}),
                                                "attempts": was["attempts"] + 1}
            kept["counted"] = now["attempt"]
            self._keep(kept)

    def open_missions(self, progress=None):
        """What may be played: a mission after the one before it has a star."""
        done, out, before = (progress or self.progress())["missions"], [], True
        for chapter in self.book["chapters"]:
            for one in chapter.get("missions", []):
                if before:
                    out.append(one["id"])
                before = before and done.get(one["id"], {}).get("stars", 0) > 0
        return out

    def views(self, progress=None):
        """The views of the Diorama that were earned."""
        done = (progress or self.progress())["missions"]
        return ["huis"] + [one["reward"] for c in self.book["chapters"] for one in c.get("missions", []) if one.get("reward") and done.get(one["id"], {}).get("stars")]

    # ------------------------------------------------------------------ the worker
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def file(self, name):
        return os.path.join(self.dir, name) if name in FILES else None

    def status(self):
        try:
            with open(os.path.join(self.dir, "status.json"), encoding="utf-8") as fh:
                now = json.load(fh)
        except (OSError, ValueError):
            now = {"state": "empty"}
        if not self.running():
            return {"state": "empty" if self.proc is None else "failed"}
        if now.get("state") == "done" and now.get("stars") is not None:
            self._count(now)
        return now

    def overview(self):
        kept = self.progress()
        names = {lang: [[h["id"], h["name"]] for h in houses.standard(lang) if h["id"] != "example"] for lang in sorted(houses.LANGS)}
        return {"houses": names, "book": self.book, "progress": kept, "open": self.open_missions(kept), "views": self.views(kept), "status": self.status()}

    def _open(self, lang):
        if self.running() and self.lang == lang:
            return
        self.stop()
        os.makedirs(self.dir, exist_ok=True)
        for name in (*FILES, "status.json"):
            if os.path.isfile(os.path.join(self.dir, name)):
                os.remove(os.path.join(self.dir, name))
        with open(os.path.join(self.dir, "game.log"), "w") as log:
            self.proc = subprocess.Popen(game_command(["--out", self.dir, "--lang", lang]), cwd=self.dir, env=self.env, text=True, encoding="utf-8",
                                         stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, **new_group())
        self.lang = lang

    def _send(self, msg):
        if not self.running():
            raise game.GameError("no mission is running")
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except OSError:
            raise game.GameError("the game stopped") from None

    def command(self, action, raw):
        """start {mission, lang}, set {values}, speed {x}, call {do, what, when} or forget (the progress)."""
        with self.lock:
            if action == "start":
                lang, name = raw.get("lang", "en"), raw.get("mission")
                if lang not in houses.LANGS:
                    raise game.GameError("unknown language")
                one, more = game.mission(name, self.book), {}
                if "made" in one or "quest" in one:
                    more["own"] = self.homes.current(lang) if self.homes and self.homes.chosen() else None
                if one.get("made") == "free":
                    more["setup"] = game_home.check_setup(raw.get("setup"), one["twists"])
                kept = self.progress()
                if name not in self.open_missions(kept):
                    raise game.GameError("this mission is still locked")
                kept["attempts"] = max(kept["attempts"], kept["counted"]) + 1
                self._keep(kept)
                self._open(lang)
                self._send({"cmd": "start", "mission": name, "attempt": kept["attempts"], **more})
                return {"attempt": kept["attempts"]}
            if action == "set":
                self._send({"cmd": "set", "values": raw.get("values")})
            elif action == "speed":
                x = raw.get("x")
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= game.SPEEDS[-1]:
                    raise game.GameError(f"x must be a number from 0 to {game.SPEEDS[-1]:.0f}")
                self._send({"cmd": "speed", "x": x})
            elif action == "call":
                self._send({"cmd": "call", **{key: str(raw.get(key) or "") for key in ("do", "what", "when")}})
            elif action == "forget":
                self.stop()
                if os.path.isfile(self.path):
                    os.remove(self.path)
            else:
                raise game.GameError("unknown action")
        return {}

    def stop(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=5)
