"""The game: somebody runs the simulated house by hand, next to the same house with an ordinary thermostat.

    python -m bench.game --out DIR [--lang nl]          the house of the tab Game (commands on standard input)
    python -m bench.game --try 1.1 night_k=3 night_to=5   one attempt from start to end, printed

The simulator itself does not change: ``GameHouse`` is a ``LocalHouse`` in which HeatMind only measures along and
the player's values become the setpoints, and ``Building`` is its building, for which the wish of the residents
stays the measure. A mission is data (``bench/data/missions.json``): house, weather, price, controls, limits, texts.
See docs/game-plan.md."""
import argparse
import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np

from bench import houses, local_house as L, replay as R
from bench.run_pages import clean
from moprecont import simcase
from moprecont.core import mpc_core as mc

HERE = os.path.dirname(os.path.abspath(__file__))
MISSIONS = os.path.join(HERE, "data", "missions.json")
STEP_S, DAY = L.STEP_S, 86400 // L.STEP_S
HISTORY = 96                             # quarters before the start: a day to look back on
HOME = ((7, 23),)                        # the hours in which comfort counts, unless the mission says when people are home
COLD_K = .5                              # a room this much below the wish is too cold
HEAT_COP = 3.0                           # what heat left in the house is worth: the power a heat pump needs for it
SPEEDS = (0.0, 3600.0, 7200.0, 14400.0)  # simulated seconds per second; the last one is as fast as most computers can
SHOW_EVERY = 2                           # quarters between two pictures while the days run


class GameError(ValueError):
    pass


# ------------------------------------------------------------------ missions
def load(path=MISSIONS):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def mission(name, book=None):
    for chapter in (book or load())["chapters"]:
        for one in chapter.get("missions", []):
            if one["id"] == name and "limits" in one:
                return one
    raise GameError(f"unknown mission: {name}")


def check_values(one, raw, before=None):
    """The complete values of a plan: every control of the mission, inside its range."""
    if not isinstance(raw, dict) or set(raw) - set(one["controls"]):
        raise GameError("this mission does not have that control")
    out = {**one.get("fixed", {}), **{key: c["start"] for key, c in one["controls"].items()}, **(before or {})}
    for key, value in raw.items():
        c = one["controls"][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not c["min"] <= value <= c["max"]:
            raise GameError(f"{key} must be a number from {c['min']:g} to {c['max']:g}")
        out[key] = float(value)
    return out


def in_night(hour, begin, end):
    """Is this hour of the day inside a night that may begin before midnight?"""
    begin, end = begin % 24, end % 24
    return begin <= hour < end if begin <= end else hour >= begin or hour < end


def offset(values, hour):
    """How far (K) the thermostats stand from the wish at this hour of the day."""
    night = values.get("night_k", 0.0)
    if night and in_night(hour, values.get("night_from", 23.0), values.get("night_to", 6.0)):
        return -night
    if night and "away_to" in values and in_night(hour, values.get("away_from", 9.0), values["away_to"]):
        return -night                    # nobody home: as low as at night
    return values.get("day_k", 0.0)


# ------------------------------------------------------------------ the house
class Building(L.House):
    """The thermostats stand where the player put them; the wish of the residents stays the measure."""
    decided = None

    def _decisions(self, out):
        if self.decided is None:
            return super()._decisions(out)
        wish, sp, supply = self.decided
        rows = lambda v: np.tile(v, (self.n_sub, 1))
        water = np.full(self.n_sub, supply)
        return wish, rows(wish), rows(sp), water, water


class GameHouse(L.LocalHouse):
    unseen = False                       # nobody watches: no picture to draw, which is much faster with the same result

    def __init__(self, one, lang="en"):
        self.mission, self.values, self.days = one, None, one["days"]
        house = next(h for h in houses.standard(lang) if h["id"] == one["house"])
        super().__init__(seed=one.get("seed", 20261213), scenario=one.get("scenario"), lang=lang, days=self.days + 5, history=HISTORY,
                         house=house, building=Building, month=one.get("month", 1), spell=one.get("spell"))
        if one.get("price"):                                # one price all day
            self.Y["price"] = np.full(self.Y["n"], float(one["price"]))
            self.Y["sell"] = self.Y["price"] / 1.21 - .11
        self.home_hours = one.get("home") or HOME
        self.rows, self.spent = [], {"mpc": 0.0, "base": 0.0}

    @property
    def wish(self):
        return np.array([self.goals["setpoints"][zone["name"]] for zone in self.eng.house["zones"]], float)

    def plan(self):
        """HeatMind reads the sensors and draws the picture, but does not search; what happens is the player's."""
        self.eng.scout = True
        out = self.out if self.unseen and self.values is not None else super().plan()
        if self.values is not None:
            t = self._local()
            supply = simcase.curve_supply(self.case, float(self.Y["t_out"][self.k])) or 36.5
            self.thermal.decided = (self.wish, self.wish + offset(self.values, t.tm_hour + t.tm_min / 60), float(supply))
        return out

    def begin(self, clk):
        """The day before, then the player's turn."""
        self.warm_up(clk)
        self.values, self.first = check_values(self.mission, {}), self.k
        self.heat0 = self._heat("mpc")
        clk["t"] = self.now()
        self.plan()

    @property
    def done(self):
        return self.k >= self.first + self.days * DAY

    def quarter(self, clk):
        """Carry out this quarter and note what it did."""
        price, t = float(self.Y["price"][self.k]), self._local()
        self.advance()
        for kind in self.spent:
            self.spent[kind] += self.realized[kind]["hp_el_w"] * STEP_S / 3.6e6 * price
        zones = self.thermal.zone_names
        low = {kind: min(self.realized[kind]["T"][z] - w for z, w in zip(zones, self.wish)) for kind in self.spent}
        self.rows.append([round(self.now() - STEP_S), any(a <= t.tm_hour < b for a, b in self.home_hours), round(float(low["mpc"]), 2), round(float(low["base"]), 2),
                          round(self.realized["mpc"]["hp_el_w"]), round(self.realized["base"]["hp_el_w"]), round(offset(self.values, t.tm_hour + t.tm_min / 60), 2),
                          round(price, 4), round(float(self.Y["t_out"][self.k - 1]), 1), round(self.spent["mpc"], 3), round(self.spent["base"], 3), t.tm_hour])
        clk["t"] = self.now()
        self.plan()

    ROWS = ("t", "home", "low", "low_ref", "hp", "hp_ref", "set", "price", "t_out", "cost", "cost_ref", "hour")

    def _heat(self, kind):
        """kWh in rooms, floors and walls, seen from 0 degrees."""
        p = self.thermal.p
        return float(np.sum(np.concatenate([p["Cz"], p["Cm"]]) * self.thermal.x[kind][:mc.NX]) / 3.6e6)

    def score(self):
        """What counts so far. A house that ends colder than the other has to pay for the heat it still needs."""
        rows, price = self.rows, float(np.mean(self.Y["price"][self.first:max(self.k, self.first + 1)]))
        owed = (self._heat("base") - self._heat("mpc")) / HEAT_COP * price
        cost, ref = self.spent["mpc"] + owed, self.spent["base"]
        cold = lambda i: sum(bool(r[1] and r[i] < -COLD_K) for r in rows) * STEP_S / 3600.0
        return {"cost": round(cost, 3), "cost_ref": round(ref, 3), "owed": round(owed, 3), "saved_pct": round(100 * (ref - cost) / ref, 2) if ref > .01 else 0.0,
                "cold_h": round(cold(2), 2), "cold_h_ref": round(cold(3), 2),
                "coldest": round(min((r[2] for r in rows if r[1]), default=0.0), 2), "coldest_ref": round(min((r[3] for r in rows if r[1]), default=0.0), 2)}


def meets(score, limits):
    """Is every limit kept? {"cold_h_max": 2, "saved_pct_min": 4}"""
    return all(score[key[:-4]] <= value if key.endswith("_max") else score[key[:-4]] >= value for key, value in limits.items())


def stars(one, score):
    """0 to 3: each star has its own limits and needs the one before."""
    n = 0
    for limits in one["limits"]:
        if not meets(score, limits):
            break
        n += 1
    return n


def hint(one, score):
    """The number of the first hint that fits this result."""
    return next((i for i, h in enumerate(one.get("hints", [])) if meets(score, h["if"])), None)


def play(one, values, lang="en", unseen=True):
    """One attempt from start to end: (score, stars, house)."""
    house = GameHouse(one, lang)
    house.unseen = unseen
    with R.sim_clock() as clk:
        house.begin(clk)
        house.values = check_values(one, values)
        house.plan()
        while not house.done:
            if not unseen:
                house.record()
            house.quarter(clk)
    score = house.score()
    return score, stars(one, score), house


# ------------------------------------------------------------------ the worker of the tab
def serve(out_dir, lang="en", stdin=sys.stdin, book=None):
    """Play missions until ``stdin`` closes. Commands: start (mission), set (values), speed (x), finish."""
    os.makedirs(out_dir, exist_ok=True)
    inbox = queue.Queue()

    def listen():
        for line in stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                inbox.put(msg)
        inbox.put(None)

    threading.Thread(target=listen, daemon=True).start()
    house, state, speed, error, rev, attempt, due = None, "empty", 0.0, None, int(L.REAL_TIME() * 1000), 0, 0.0

    def status():
        nonlocal rev
        rev += 1
        now = {"state": state, "rev": rev, "attempt": attempt, "speed": speed, "error": error, "step_s": STEP_S, "at": L.REAL_TIME(), "lang": lang}
        if house:
            score = house.score()
            now |= {"mission": house.mission["id"], "t": house.now() + house.again, "begin": house.start + house.first * STEP_S, "part": (house.k - house.first) / (house.days * DAY),
                    "values": house.values, "score": score, "stars": stars(house.mission, score) if house.done else None, "hint": hint(house.mission, score) if house.done else None,
                    "keys": GameHouse.ROWS, "rows": house.rows, "wish": float(np.mean(house.wish))}
        L.write_json(os.path.join(out_dir, "status.json"), clean(now))

    def show():
        for name, obj in house.files().items():
            L.write_json(os.path.join(out_dir, name), obj)

    with R.sim_clock() as clk:
        status()
        while True:
            running = state == "running" and speed
            try:
                msg = inbox.get(timeout=max(0.0, due - time.monotonic()) if running else None)
            except queue.Empty:
                house.record()
                house.quarter(clk)
                if house.done:
                    state = "done"
                if house.done or (house.k - house.first) % SHOW_EVERY == 0:
                    show()
                    status()
                due = max(due + STEP_S / speed, time.monotonic())
                continue
            if msg is None:
                return
            error, what = None, msg.get("cmd")
            try:
                if what == "start":
                    one, state, house = mission(msg.get("mission"), book), "starting", None
                    attempt = int(msg.get("attempt") or attempt + 1)
                    status()
                    fresh = GameHouse(one, lang)
                    fresh.begin(clk)
                    house, state, speed = fresh, "ready", 0.0
                    show()
                elif house is None:
                    raise GameError("choose a mission first")
                elif what == "set":
                    house.values = check_values(house.mission, msg.get("values") or {}, house.values)
                    if not house.done:
                        house.replan()
                elif what == "speed" and state != "done":
                    speed = float(np.clip(float(msg.get("x") or 0.0), 0.0, SPEEDS[-1]))
                    state = "running" if speed else "paused" if house.rows else "ready"
                    due = time.monotonic() + (STEP_S / speed if speed else 0.0)
            except (GameError, TypeError, ValueError) as exc:
                error = str(exc)
                if state == "starting":
                    state = "empty"
            status()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="moprecont-game", description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="directory for the page data")
    ap.add_argument("--lang", choices=sorted(houses.LANGS), default="en")
    ap.add_argument("--try", dest="attempt", nargs="+", metavar=("MISSION", "KEY=VALUE"), help="one attempt, printed")
    args = ap.parse_args(argv)
    if args.attempt:
        values = {k: float(v) for k, v in (pair.split("=", 1) for pair in args.attempt[1:])}
        score, n, _ = play(mission(args.attempt[0]), values, args.lang)
        print(json.dumps({"stars": n, **score}))
        return 0
    if not args.out:
        ap.error("--out is needed")
    serve(args.out, args.lang)
    return 0


if __name__ == "__main__":
    sys.exit(main())
