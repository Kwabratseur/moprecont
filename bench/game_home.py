"""Chapter 8 of the game: the house of the player, a challenge every week, and free play.

``Quest`` (8.1) lives the same two days in the house of the tab House with one idea at a time, and the player bets on the best.
``compose`` (8.2 and 8.3) makes an ordinary mission out of a house, a month, the weather and twists. Nobody weighed such a
mission beforehand, so Grumbles plays it first with a handful of plans: what he reached are the stars. So every mission can be
won, whatever the house. The week comes from the number of the week: the same for everybody, without internet.
Nothing here can reach a real house: the house is a description that is only read."""
import json
import random
import time

import numpy as np

from bench import game, houses
from bench.game_shop import equip

SPELLS = ("none", "cold", "heat")
SEASONS = (1, 4, 11, 2)                  # the months of the first, second... attempt of 8.1
TRIP_KWH = 30.0
COLD_FREE_H = 2.0                        # hours that may be too cold in the plan of the cat, more than without a plan
VETO_H = 5.0                             # an idea that leaves the house cold for longer is no idea
KINDS = ({"kind": "window", "k": 60, "cure": "window"}, {"kind": "battery", "dies": 6, "cure": "battery"}, {"kind": "valve", "cure": "fix"}, {"kind": "drift", "k": 2.5, "grow_h": 3, "cure": "fix"},
         {"kind": "lamp", "k": 3, "lit": [17, 22.5], "cure": "move"})
VISITS = {"now": {"eur": 120, "extra": 40}, "morning": {"hour": 9, "eur": 45, "extra": 20}}


# ------------------------------------------------------------------ the week and the choices
def week_of(now):
    """(year, week) of this moment, on the calendar of this computer."""
    return tuple(int(v) for v in time.strftime("%G %V", time.localtime(now)).split())


def setup_of_week(year, week, twists):
    """House, month, weather and twist of a week: the same everywhere."""
    dice = random.Random(year * 100 + week)
    month = dice.choice((1, 2, 3, 4, 10, 11, 12))
    return {"house": dice.choice(("terraced", "semi", "newbuild", "farmhouse")), "month": month, "spell": "cold" if month in (1, 2, 12) and dice.random() < .4 else "none",
            "twists": [twists[(week + year) % len(twists)]]}


def check_setup(raw, twists):
    raw = raw if isinstance(raw, dict) else {}
    out = {"house": raw.get("house", "mine"), "month": raw.get("month", 1), "spell": raw.get("spell", "none"), "twists": raw.get("twists", [])}
    if out["house"] not in ("mine", *(h["id"] for h in houses.standard("en"))):
        raise game.GameError("unknown house")
    if isinstance(out["month"], bool) or out["month"] not in range(1, 13) or out["spell"] not in SPELLS:
        raise game.GameError("unknown month or weather")
    if not isinstance(out["twists"], list) or len(set(map(str, out["twists"]))) != len(out["twists"]) or not set(map(str, out["twists"])) <= set(twists):
        raise game.GameError("unknown twist")
    return {**out, "month": int(out["month"])}


def the_house(name, own, lang):
    """(the description, whether it is one of the player)."""
    if name == "mine" and own:
        return houses.normalize(own), True
    return next(h for h in houses.standard(lang) if h["id"] == ("example" if name == "mine" else name)), False


# ------------------------------------------------------------------ a mission out of choices
def controls_of(house):
    out = {"hours": {"kind": "hours", "start": [0] * 24}, "early_k": {"min": .5, "max": 3, "step": .5, "start": 1}, "late_k": {"min": .5, "max": 3, "step": .5, "start": 1}}
    if house["battery_kwh"]:
        out = {"battery": {"kind": "battery", "start": ["use"] * len(game.PARTS)}, **out}
    if house["car_kwh"]:
        out |= {"car_from": {"min": 18, "max": 32, "step": .5, "start": 18}, "car_kw": {"min": 2, "max": int(max(3, min(11, house["car_kw"]))), "step": 1, "start": int(max(3, min(11, house["car_kw"])))}}
    return out


def order_of(prices):
    """The hours of a day, the cheapest first."""
    return sorted(range(24), key=lambda h: prices[h])


def painted(prices, warm, cool):
    order = order_of(prices)
    return [1 if h in order[:warm] else -1 if h in order[24 - cool:] else 0 for h in range(24)] if cool else [1 if h in order[:warm] else 0 for h in range(24)]


def plans(one, prices):
    """The plans that the cat tries, one part after another: each round goes on from the best so far."""
    yield [{"hours": painted(prices, 6, 0), "early_k": 1.5}, {"hours": painted(prices, 6, 5), "early_k": 2.0, "late_k": 1.0}, {"hours": painted(prices, 0, 6), "late_k": .5}]
    if one.get("home"):                                      # nobody home: cooler in the middle of the day
        yield [{"hours": [-1 if h in range(9, 15) else 1 if h == 16 else 0 for h in range(24)], "early_k": .5, "late_k": 2.0}]
    if "car_kw" in one["controls"]:
        top = one["controls"]["car_kw"]["max"]
        yield [{"car_from": 24, "car_kw": min(top, 7)}, {"car_from": 24, "car_kw": min(top, 4)}]
    if "battery" in one["controls"]:
        yield [{"battery": ["charge", "use", "charge", "use"]}, {"battery": ["charge", "use", "use", "use"]}]


def tries(house, twists):
    """How many attempts the cat needs, for the counter on the page."""
    return 4 + ("work" in twists) + 2 * bool(house["car_kwh"]) + 2 * bool(house["battery_kwh"])


def compose(one, setup, own, lang, clk, attempt=0, now=None, tell=lambda n, of: None):
    """The mission of this week (``setup`` is None) or of the player's choices, with the limits that the cat could reach."""
    twists, week = one["twists"], None
    if one["made"] == "week":
        week = week_of(time.time() if now is None else now)
        setup = setup_of_week(*week, twists)
    else:
        setup = check_setup(setup, twists)
    doc, mine = the_house(setup["house"], own, lang)
    if "pump" in setup["twists"]:
        doc = houses.normalize({**doc, "heat_pump_kw": max(1.0, round(doc["heat_pump_kw"] / 2, 1))})
    made = {**one, "house": doc["id"] if not mine else "mine", "doc": doc, "own": mine, "days": 2, "month": setup["month"], "spell": None if setup["spell"] == "none" else setup["spell"], "controls": controls_of(doc),
            "seed": 20261213 + (week[0] * 100 + week[1] if week else 0), "limits": [{}, {}, {}], "tariff": [], "players": {}}
    if doc["car_kwh"]:
        made["trip_kwh"] = round(min(TRIP_KWH, .45 * doc["car_kwh"]), 1)
    if "work" in setup["twists"]:
        made["home"] = [[7, 9], [17, 23]]
    if "strike" in setup["twists"]:
        made["tariff"].append({"hours": [17, 21], "times": 2.0, "plus": .1})
    if "sale" in setup["twists"]:
        made["tariff"].append({"hours": [1, 5], "times": 0.0, "plus": .02})
    calls = []
    if "broken" in setup["twists"]:
        dice = random.Random(week[0] * 100 + week[1] if week else attempt)
        rooms = [i for i, r in enumerate(houses.ordered(doc)) if r["heated"]]
        fault, room = dict(dice.choice(KINDS)), dice.choice(rooms)
        cure, at = fault.pop("cure"), dice.choice((9, 11, 14))
        made |= {"faults": [{"what": f"room_{room}", "from": at, **fault}], "hands": True, "visits": VISITS, "cat": None}
        calls = [[at + 2 if "lit" not in fault else 18, cure, f"room_{room}", *(["now"] if cure == "fix" else [])]]
    n, of = 0, tries(doc, setup["twists"])

    def attempt_of(values):
        nonlocal n
        house = game.live(made, game.check_values(made, values), clk, lang, calls=calls)
        n += 1
        tell(n, of)
        return house.score(), house

    best, prices = {}, None
    score, house = attempt_of({})
    prices, free = house.day_prices(), score["cold_h"] + COLD_FREE_H
    for choices in plans(made, prices):
        for more in choices:
            got, _ = attempt_of({**best, **more})
            if got["cold_h"] <= free and got.get("short_kwh", 0) <= .5 and not got.get("blown") and (score.get("blown") or got["saved_eur"] > score["saved_eur"]):
                score, best = got, {**best, **more}
    made["limits"] = limits(score)
    show = {k: made[k] for k in ("limits", "controls", "home", "trip_kwh", "visits", "hands", "days", "month") if k in made}
    made["shown"] = {**show, "setup": setup, "week": week, "name": doc["name"], "mine": mine, "cat": {"values": game.check_values(made, best), "saved_eur": score["saved_eur"], "cold_h": score["cold_h"], "repair_eur": score.get("repair_eur", 0)}}
    return made


def limits(score):
    """Three stars for what the cat reached himself; in a house in which nothing can be won, for not spoiling it."""
    top, cold = score["saved_eur"], score["cold_h"]
    cents = lambda part: int(100 * part * top) / 100 if top > 0 else round(top - .05, 2)
    out = [{"cold_h_max": round(cold + 4), "saved_eur_min": cents(.2)}, {"cold_h_max": round(cold + 2), "saved_eur_min": cents(.65)}, {"cold_h_max": int(np.ceil(cold + .5)), "saved_eur_min": cents(.98)}]
    for i, one in enumerate(out):
        if "short_kwh" in score:
            one["short_kwh_max"] = .5
        if "broken" in score and i:
            one["broken_max"] = 0
        if "broken" in score and i == 2:
            one["repair_eur_max"] = score["repair_eur"]
    return out


# ------------------------------------------------------------------ know your house
def ideas(house):
    """What can be tried in this house: name -> what it changes. Ideas for things that it does not have are left out."""
    out = {"night": {"fixed": {"night_k": 3.0, "night_from": 23.0, "night_to": 5.0}}, "price": {"painted": (6, 5), "fixed": {"early_k": 2.0, "late_k": 1.0}}}
    if house["battery_kwh"]:
        out["store"] = {"fixed": {"battery": ["charge", "use", "charge", "use"]}}
    else:
        out["battery"] = {"buy": ["battery"]}
    if house["car_kwh"]:
        out["car"] = {"fixed": {"car_from": 24.0}}
    if not house["pv_kwp"]:
        out["panels"] = {"buy": ["panels"]}
    return {**out, "walls": {"buy": ["walls"]}, "glass": {"buy": ["glass"]}}


KEPT = {}                               # houses that were worked out already: the same house in the same month gives the same answer


class Quest:
    """One attempt at 8.1: two ideas may be tried, then the three best are bet on, in order. Every attempt is another season."""
    key = "quest"

    def __init__(self, one, own=None, lang="en", turn=0):
        self.mission, self.lang = one, lang
        self.month, (self.doc, self.mine) = SEASONS[turn % len(SEASONS)], the_house("mine", own, lang)
        self.ideas = ideas(self.doc)
        self.gain, self.cold, self.tried, self.podium, self.done, self.house = {}, {}, [], [], False, None

    def _live(self, idea, clk, prices=None):
        doc = equip(self.doc, idea.get("buy", ())) if idea.get("buy") else self.doc
        fixed = {"battery": ["use"] * len(game.PARTS)}       # it also makes the whole bill count
        if doc["car_kwh"]:
            fixed |= {"car_from": 18.0, "car_kw": float(max(2.0, min(7.0, doc["car_kw"])))}
        fixed |= idea.get("fixed", {})
        if "painted" in idea:
            fixed["hours"] = painted(prices, *idea["painted"])
        one = {"id": self.mission["id"], "house": self.doc["id"], "doc": doc, "own": True, "days": 2, "month": self.month, "controls": {}, "limits": [{}], "fixed": fixed}
        if doc["car_kwh"]:
            one["trip_kwh"] = round(min(TRIP_KWH, .45 * doc["car_kwh"]), 1)
        return game.live(one, fixed, clk, self.lang)

    def begin(self, clk, tell=lambda n, of: None):
        key = json.dumps([self.doc, self.month, self.lang], sort_keys=True)
        if key in KEPT:
            self.house, self.gain, self.cold = KEPT[key]
            return
        of = 1 + len(self.ideas)
        self.house = self._live({}, clk)
        zero, prices = self.house.score(), self.house.day_prices()
        tell(1, of)
        for n, (name, idea) in enumerate(self.ideas.items()):
            score = self._live(idea, clk, prices).score()
            self.cold[name] = round(max(0.0, score["cold_h"] - zero["cold_h"]), 1)
            self.gain[name] = round((zero["cost"] - score["cost"]) / 2, 2)
            tell(n + 2, of)
        if len(KEPT) >= len(SEASONS):
            KEPT.clear()
        KEPT[key] = self.house, self.gain, self.cold

    def worth(self, name):
        """What an idea brings per day; nothing when the cat puts his foot down."""
        return 0.0 if self.cold[name] > VETO_H else self.gain[name]

    def order_of(self):
        return sorted(self.ideas, key=lambda name: -self.worth(name))

    def order(self, what):
        """try:idea, or idea: on the podium, and off it again."""
        if self.done:
            raise game.GameError("the bet is over")
        verb, _, name = what.rpartition(":")
        if name not in self.ideas or verb not in ("", "try"):
            raise game.GameError("there is no such idea")
        if verb == "try":
            if name in self.tried:
                return
            if len(self.tried) >= self.mission["quest"]["tries"]:
                raise game.GameError("you have no trials left")
            self.tried.append(name)
        elif name in self.podium:
            self.podium.remove(name)
        elif len(self.podium) >= 3:
            raise game.GameError("the podium is full")
        else:
            self.podium.append(name)

    def go(self, clk=None, tell=None):
        if len(self.podium) != 3:
            raise game.GameError("bet on three ideas first")
        self.done = True

    def score(self):
        best, bets = self.order_of(), self.podium
        right = sum(name in best[:3] for name in bets)
        out = {"on": int(best[0] in bets), "first": int(bets[:1] == best[:1]), "right": right, "best_eur": self.worth(best[0])}
        return {**out, "saved_pct": right + 3 * out["first"] + 2 * out["on"], "saved_eur": self.worth(best[0])}

    def cats_bet(self):
        """He likes what is warm to lie on or against."""
        return [name for name in ("walls", "panels", "price", "store", "battery", "glass", "car", "night") if name in self.ideas][:3]

    def status(self):
        known = self.ideas if self.done else self.tried
        return {"ideas": list(self.ideas), "tried": self.tried, "left": self.mission["quest"]["tries"] - len(self.tried), "podium": self.podium, "month": self.month, "name": self.doc["name"], "mine": self.mine,
                "known": {name: {"eur": self.gain[name], "cold_h": self.cold[name], "veto": self.cold[name] > VETO_H} for name in known if name in self.gain}, "order": self.order_of() if self.done else None, "cat": self.cats_bet() if self.done else None}

    def extra(self):
        """What the board and the clock below it need: the two days of the house as it is."""
        h = self.house
        return {"t": h.start + h.first * game.STEP_S + 12 * 3600, "begin": h.start + h.first * game.STEP_S, "rows": h.rows, "weather": h.weather(), "sun": h.sun(), "prices": h.day_prices(), "outside": h.weather()[12]}

    def files(self):
        self.house.unseen = False
        if not hasattr(self, "seen"):
            self.house.plan()
            self.seen = {**self.house.files(), "review.json": {}}
            self.seen["mpc.json"] = self.house.review()["doc"]
        return self.seen


def play(one, plan, lang="en", own=None, turn=0):
    """One attempt at 8.1: {"try": [...], "bet": [...]}, in which "best", "second", "third" and "worst" are what they turn out to be."""
    with game.R.sim_clock() as clk:
        quest = Quest(one, own, lang, turn)
        quest.begin(clk)
    real = quest.order_of()
    name = lambda what: {"best": real[0], "second": real[1], "third": real[2], "worst": real[-1], "fourth": real[3]}.get(what, what)
    for what in plan.get("try", []):
        quest.order("try:" + name(what))
    for what in plan.get("bet", []):
        quest.order(name(what))
    if len(quest.podium) == 3:
        quest.go()
    score = quest.score()
    return score, game.stars(one, score), quest


