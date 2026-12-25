"""The queue behind the page "What if": the starting point, the orders, and as many of them at once as fit.

``WhatIfs`` keeps the starting point of the real house in the data folder (``whatif/start.json``, for its user only)
and runs orders in processes of ``bench.what_if``, one per core with one core left for the rest of the app. Every
result goes to the library with the name of its group, so a table of variants survives the app."""
import json
import os
import shutil
import subprocess
import threading
import time
import uuid

from bench import engines, houses, real_house
from bench.library import _tail, reason
from bench.runtime import new_group, what_if_command
from bench.what_if import WhatIfError, changed_house, check
from moprecont import __version__

MAX_VARIANTS, MAX_WAITING = 24, 96


def private(path, value):
    """Write JSON that only its user can read: it holds somebody's real house."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


class WhatIfs:
    def __init__(self, data_dir, library, env=None, on_end=lambda *a: None, slots=None):
        self.dir, self.library, self.on_end = os.path.join(data_dir, "whatif"), library, on_end
        self.start_path = os.path.join(self.dir, "start.json")
        self.env = {**(env or os.environ), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        self.usual = self.slots = slots or max(1, min(12, (os.cpu_count() or 2) - 1))
        self.engines = engines.Engines(data_dir)
        self.lock, self.jobs, self.making, self.closed = threading.RLock(), [], None, False
        self.summary, self.pace = None, 40.0                   # seconds for a simulated day on one core
        os.makedirs(self.dir, exist_ok=True)
        for name in os.listdir(self.dir):                       # orders of an app that was killed
            if os.path.isdir(os.path.join(self.dir, name)):
                shutil.rmtree(os.path.join(self.dir, name), ignore_errors=True)

    # ------------------------------------------------------------------ the real house as starting point
    def start(self):
        """What the page tells about the starting point, or None."""
        doc = load(self.start_path)
        if doc is None:
            return None
        if self.summary is None or self.summary["id"] != doc["id"]:
            s, now = doc["series"], doc["now"]
            mean = lambda a: round(sum(a) / len(a), 4)
            self.summary = {
                "id": doc["id"], "taken": doc["taken"], "house": doc["house"], "facts": houses.facts(doc["house"]), "notes": doc["notes"], "exact": doc["exact"],
                "version": doc["version"], "back_days": max(0, int((now - 24) / 24) / 4), "ahead_days": real_house.AHEAD, "soc": doc.get("soc"),
                "controls": doc["controls"], "trust": (load(os.path.join(self.dir, "trust.json")) or {}).get(doc["id"]),
                "price": {"mean": mean(s["price"][now:now + 192]), "low": min(s["price"][now:now + 192]), "high": max(s["price"][now:now + 192]),
                          "sell": mean(s["sell"][now:now + 192])}}
        return self.summary

    def make(self, ha, name="My house"):
        """Read the real house in the background; ``making`` tells how that goes."""
        with self.lock:
            if self.making and self.making["state"] == "busy":
                return
            self.making = {"state": "busy", "step": "read", "error": None}
        threading.Thread(target=self._make, args=(ha, name), daemon=True).start()

    def _make(self, ha, name):
        folder = os.path.join(self.dir, "check-" + uuid.uuid4().hex[:8])
        try:
            mpc, states, model = ha.file("mpc.json"), ha.file("states.json"), ha.model()
            history = None
            if model and ha.status()["token"]:
                self.making = {**self.making, "step": "history"}
                history = ha.history({e for e, _ in real_house.wanted(model).values()}, time.time(), real_house.LONGEST)
            doc = real_house.start_point(mpc, states, model, name, history)
            self.making = {**self.making, "step": "check"}
            private(self.start_path, doc)
            self.summary = None
            private(os.path.join(folder, "order.json"), {"start": self.start_path})
            done = subprocess.run(what_if_command(["--spec", os.path.join(folder, "order.json"), "--out", folder, "--trust"]), env=self.env, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=300, **new_group())
            found = load(os.path.join(folder, "trust.json"))
            if done.returncode or found is None:
                raise WhatIfError(reason(done.stderr))
            private(os.path.join(self.dir, "trust.json"), {doc["id"]: found["trust"]})
            self.summary = None
            self.making = {"state": "done", "step": None, "error": None}
        except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:            # HAError, StartError and HouseDocError are ValueErrors
            self.making = {"state": "failed", "step": self.making["step"], "error": str(exc) or type(exc).__name__}
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    # ------------------------------------------------------------------ orders
    def order(self, raw, house=None, controls=None, lang="en"):
        """Put a group of runs in the queue: {name, way, days, seed, scenario, month, spell, variants: [{label, change}]}.
        ``way`` ahead and back start from the real house, free from ``house``. The first one is the house as it is."""
        variants = raw.get("variants")
        if not isinstance(variants, list) or not all(isinstance(v, dict) for v in variants):
            raise WhatIfError("variants must be a list")
        if len(variants) > MAX_VARIANTS:
            raise WhatIfError(f"at most {MAX_VARIANTS} variants at a time")
        common = {k: raw[k] for k in ("way", "days", "seed", "scenario", "month", "spell") if k in raw}
        way, start = common.get("way", "ahead"), None
        if way != "free":
            start = self.start()
            if start is None:
                raise WhatIfError("take a starting point from your real house first")
            if way == "back" and isinstance(common.get("days"), (int, float)) and common["days"] > start["back_days"]:
                raise WhatIfError(f"your house was only seen for {start['back_days']:g} days")
            house, controls = start["house"], start["controls"]
        text = lambda value, size: " ".join(str(value or "").split())[:size]
        group, name, items = uuid.uuid4().hex[:8], text(raw.get("name"), 80), []
        for v in [{"label": "", "change": {}}, *variants]:
            spec = check({**common, "change": v.get("change") or {}})
            if spec["change"].get("engine") == __version__:
                del spec["change"]["engine"]                       # that is the one in this app
            if items and spec["change"] == items[0]["spec"]["change"]:
                continue                                       # nothing changes: that is the reference already
            check_house(house, spec["change"]["house"])
            if spec["change"].get("engine"):
                self.engines.folder(spec["change"]["engine"])        # fetched now, so that a problem is told now
            items.append({"id": uuid.uuid4().hex[:12], "group": group, "group_name": name, "label": text(v.get("label"), 80), "reference": not items,
                          "spec": spec, "state": "queued", "part": 0.0, "left_s": None, "run_id": None, "error": None, "proc": None, "at": time.time()})
        with self.lock:
            if sum(j["state"] in ("queued", "running") for j in self.jobs) + len(items) > MAX_WAITING:
                raise WhatIfError("the queue is full: wait for some of it, or stop some")
            for item in items:
                private(os.path.join(self.dir, item["id"], "order.json"), {
                    "spec": item["spec"], "lang": lang, "controls": controls, **({"house": house} if way == "free" else {"start": self._frozen(group)})})
            self.jobs = [j for j in self.jobs if j["state"] in ("queued", "running")] + [j for j in self.jobs if j["state"] not in ("queued", "running")][-40:] + items
            self._pump()
        return group

    def _frozen(self, group):
        """The group keeps its own copy of the starting point: a newer one can come while it waits."""
        path = os.path.join(self.dir, "start-" + group + ".json")
        if not os.path.exists(path):
            private(path, load(self.start_path))
        return path

    def set_slots(self, slots):
        """How many run at the same time, None for the usual number; what runs already goes on."""
        with self.lock:
            self.slots = slots or self.usual
            self._pump()

    def _pump(self):
        """Start what fits (the caller holds the lock)."""
        busy = sum(j["state"] == "running" for j in self.jobs)
        for job in self.jobs:
            if busy >= self.slots or self.closed:
                break
            if job["state"] != "queued":
                continue
            folder = os.path.join(self.dir, job["id"])
            with open(os.path.join(folder, "run.log"), "w") as log:
                job["proc"] = subprocess.Popen(what_if_command(["--spec", os.path.join(folder, "order.json"), "--out", folder, "--with-parent"]), env=self._env(job),
                                               cwd=folder, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, **new_group())
            job["state"], job["began"] = "running", time.monotonic()
            busy += 1
            threading.Thread(target=self._watch, args=(job,), daemon=True).start()

    @staticmethod
    def _name(chosen, version):
        """What the library calls it: 1.22.0, or "mine (1.24.0)" for a version of somebody's own."""
        return chosen if chosen == version else f"{chosen} ({version})"

    def _env(self, job):
        version = job["spec"]["change"].get("engine")
        return {**self.env, engines.VARIABLE: self.engines.folder(version)} if version else self.env

    def _watch(self, job):
        code = job["proc"].wait()
        folder = os.path.join(self.dir, job["id"])
        with self.lock:
            state, error = job["state"], None
            if state == "running":
                result = load(os.path.join(folder, "result.json")) if code == 0 else None
                if result:
                    try:
                        spec = job["spec"]
                        about = {k: job[k] for k in ("group", "group_name", "label", "reference")}
                        order = load(os.path.join(folder, "order.json"))
                        start = (load(order["start"]) or {}).get("id") if order.get("start") else None
                        run_id = self.library.keep_twin(result["twin"], result["status"], result["house"], result["controls"], what_if={
                            **about, "way": spec["way"], "change": spec["change"], "start": start}, measured=result.get("measured"),
                            engine=spec["change"].get("engine") and self._name(spec["change"]["engine"], result.get("engine")))
                        job.update(state="complete", part=1.0, left_s=None, run_id=run_id)
                        self.pace = round(.5 * self.pace + .5 * (time.monotonic() - job["began"]) / job["spec"]["days"], 1)
                    except (OSError, ValueError) as exc:
                        job.update(state="failed", error=str(exc))
                else:
                    job.update(state="failed", error=reason(_tail(os.path.join(folder, "run.log"))))
            job["proc"].stdin.close()
            job["proc"] = None
            shutil.rmtree(folder, ignore_errors=True)
            # a stopped group is over when its last process is gone: said once, not once per process
            left = [j for j in self.jobs if j["group"] == job["group"] and (j["state"] in ("queued", "running") or j.get("proc") is not None)]
            if not left:
                self._tidy(job["group"])
                error = next((j["error"] for j in self.jobs if j["group"] == job["group"] and j["error"]), None)
            self._pump()
        if not left and not self.closed:
            self.on_end(job["group"], [j for j in self.jobs if j["group"] == job["group"]], error)

    def _tidy(self, group):
        try:
            os.remove(os.path.join(self.dir, "start-" + group + ".json"))
        except FileNotFoundError:
            pass

    def stop(self, group=None, job=None):
        """Stop one run, a group or everything that waits or runs."""
        with self.lock:
            hit = [j for j in self.jobs if j["state"] in ("queued", "running") and group in (None, j["group"]) and job in (None, j["id"])]
            for j in hit:
                waiting = j["state"] == "queued"
                j.update(state="stopped", left_s=None)
                if waiting:
                    shutil.rmtree(os.path.join(self.dir, j["id"]), ignore_errors=True)
                else:
                    j["proc"].kill()
            for g in {j["group"] for j in hit}:
                if not any(j["group"] == g and j["state"] in ("queued", "running") or j["group"] == g and j["proc"] for j in self.jobs):
                    self._tidy(g)
        return len(hit)

    def close(self):
        self.closed = True
        self.stop()

    # ------------------------------------------------------------------ what the pages read
    def queue(self):
        with self.lock:
            jobs = list(self.jobs)
        for j in jobs:
            if j["state"] == "running":
                j.update({k: v for k, v in (load(os.path.join(self.dir, j["id"], "progress.json")) or {}).items() if k in ("part", "left_s")})
        return [{k: j[k] for k in ("id", "group", "group_name", "label", "reference", "state", "part", "left_s", "run_id", "error")}
                | {"way": j["spec"]["way"], "days": j["spec"]["days"], "change": j["spec"]["change"]} for j in jobs]

    def busy(self):
        """One line for the bar on every page, None when nothing runs."""
        jobs = [j for j in self.queue()]
        open_ = [j for j in jobs if j["state"] in ("queued", "running")]
        if not open_:
            return None
        groups = {j["group"] for j in open_}
        ours = [j for j in jobs if j["group"] in groups]
        part = sum(j["part"] if j["state"] in ("queued", "running") else 1.0 for j in ours) / len(ours)
        lefts = [j["left_s"] for j in open_ if j["left_s"] is not None]
        # what still waits takes as long as what runs now, spread over the cores
        waiting = sum(j["state"] == "queued" for j in open_)
        began = [time.monotonic() - j["began"] for j in self.jobs if j["state"] == "running" and "began" in j]
        whole = max((b / max(j["part"], .02) for b, j in zip(began, [j for j in open_ if j["state"] == "running"])), default=0.0)
        left = round(max(lefts) + whole * -(-waiting // self.slots)) if lefts else None
        return {"kind": "whatif", "id": None, "name": open_[0]["group_name"], "part": round(part, 4), "left_s": left, "paused": False,
                "count": len(ours), "ready": sum(j["state"] not in ("queued", "running") for j in ours)}

    def state(self):
        return {"start": self.start(), "making": self.making, "queue": self.queue(), "slots": self.slots, "pace_s": self.pace, "max_variants": MAX_VARIANTS}


def check_house(house, fields):
    """Whether a house can get these fields; the message comes before the queue, not out of it."""
    if fields:
        changed_house(house, fields)
