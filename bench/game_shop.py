"""Chapter 7 of the game: what to buy first? A house, a purse and a shop; a year passes at a time.

A year is four pairs of typical days, one per season, each played by the ordinary house of the game (``game.GameHouse``)
with an ordinary thermostat. What was bought changes the house itself, so a purchase saves what it saves in this house and
next to what is already there. The same year in the house as it was is what the neighbours pay. Nothing is written down
beforehand: the prices in the shop are data of the mission, the savings come out of the simulation."""
import copy

import numpy as np

from bench import game, houses

SEASONS = ((1, "winter"), (4, "spring"), (7, "summer"), (10, "autumn"))      # month, name
DAYS = 2                                # typical days of every season
WEIGHT = 365 / (len(SEASONS) * DAYS)     # how many days of a year one of them stands for
# g CO2 per kWh over the day, an EXAMPLE and not a measurement: a line drawn by hand through what Electricity Maps tells of the
# Netherlands in 2025 (winter 267 around noon and 371 around five, summer down to 92 in the afternoon, 274 over the year)
CO2 = {1: ((0, 300), (5, 305), (8, 335), (12, 267), (17, 371), (21, 335)), 4: ((0, 285), (6, 305), (13, 140), (20, 345)),
       7: ((0, 300), (6, 285), (13, 92), (21, 340)), 10: ((0, 290), (7, 325), (12, 200), (18, 365))}
# what a purchase does to the house: a factor on what is there, or a new value
WORKS = {"walls": {"facade": .75}, "glass": {"facade": .81}, "floor": {"ground_w_k": .5}, "vent": {"vent_m3h": .25}}


def gram(month, hour):
    """g CO2 per kWh from the grid at this hour of a day in this season."""
    line = (*CO2[month], (24, CO2[month][0][1]))
    return float(np.interp(hour, [h for h, _ in line], [g for _, g in line]))


def equip(house, owned, broken=()):
    """The house with these purchases in it, and without what is broken."""
    house = copy.deepcopy(house)
    for what in owned:
        for key, factor in WORKS.get(what, {}).items():
            if key == "facade":
                for room in house["rooms"]:
                    room["loss_w_k"] = round(room["loss_w_k"] * factor, 2)
            else:
                house[key] = round(house[key] * factor, 2)
    if "panels" in owned and "inverter" not in broken:
        house["pv_kwp"] = 4.3
    if "battery" in owned:
        house |= {"battery_kwh": 5.0, "battery_kw": 2.5}
    if "pump" in broken:
        house["heat_pump_kw"] = 2.0                         # it hums, and it does what it can
    return houses.normalize(house)


def season(one, owned, broken, month, clk, lang="en", picture=False):
    """Two days of one season: {"cost", "kg", "cold_h", "kwh"} per year, and the picture of it for the board."""
    std = next(h for h in houses.standard(lang) if h["id"] == one["house"])
    empty = houses.normalize({**std, "pv_kwp": 0, "battery_kwh": 0, "battery_kw": 0, "car_kwh": 0})
    rule = {"battery": ["use"] * len(game.PARTS)}            # own use, all day: nobody has to steer it here. It also makes the whole bill count, and not the heating alone
    house = game.live({"id": one["id"], "house": one["house"], "doc": equip(empty, owned, broken), "days": DAYS, "month": month, "controls": {}, "limits": [{}], "fixed": rule}, rule, clk, lang)
    score, col = house.score(), [house.ROWS.index(key) for key in ("grid", "hour", "hp")]
    kwh = [r[col[0]] * game.STEP_S / 3.6e6 for r in house.rows]                      # what is sold spares somebody else the same power
    left = (house.mpc.soc - house.mpc.begin[0]) * house.mpc.bat_kwh
    mean = np.mean([gram(month, h) for h in range(24)])
    out = {"month": month, "cost": score["cost"] * WEIGHT, "kg": (sum(k * gram(month, r[col[1]]) for k, r in zip(kwh, house.rows)) - left * mean) / 1000 * WEIGHT,
           "cold_h": score["cold_h"] * WEIGHT, "kwh": sum(kwh) * WEIGHT}
    if picture:
        house.unseen = False
        house.plan()
        files = house.files()
        files["mpc.json"] = house.review()["doc"]
        out["seen"] = {"month": month, "files": files, "begin": house.start + house.first * game.STEP_S, "rows": house.rows, "weather": house.weather(), "sun": house.sun(), "prices": house.day_prices(), "gram": [round(gram(month, h)) for h in range(24)]}
    return out


KEPT = {}                               # seasons that were already played: the same house in the same weather gives the same year


def kept_season(one, owned, broken, month, clk, lang="en", picture=False):
    if "inverter" in broken:                                    # panels without an inverter are a roof
        owned, broken = [w for w in owned if w != "panels"], [w for w in broken if w != "inverter"]
    key = one["house"], lang, tuple(sorted(set(owned))), tuple(sorted(broken)), month
    if key not in KEPT or picture and "seen" not in KEPT[key]:
        KEPT[key] = season(one, key[2], key[3], month, clk, lang, picture)
    return KEPT[key]


class Shop:
    """One attempt: a purse, a basket, and a house that gets better (or breaks) year after year."""

    def __init__(self, one, lang="en", pictures=False):
        self.mission, self.lang, self.pictures, self.deal = one, lang, pictures, one["shop"]
        self.offers = {o["id"]: o for o in self.deal["offers"]}
        self.years, self.year, self.money = self.deal["years"], 1, float(self.deal["money"])
        self.owned, self.basket, self.broken, self.ledger, self.shown, self.before = {}, [], {}, [], [], []
        self.debt, self.fed, self.passing = 0.0, False, False

    @property
    def done(self):
        return self.year > self.years

    def begin(self, clk, tell=lambda: None):
        """The year before, in the house as it is: what the neighbours will keep paying."""
        self._seasons(clk, tell)
        self.before = [{k: v for k, v in s.items() if k != "seen"} for s in self.shown]
        self._mishaps()

    def _seasons(self, clk, tell):
        self.shown, self.passing = [], True
        for month, _ in SEASONS:
            self.shown.append(kept_season(self.mission, [w for w in self.owned if w in self.offers and not self.offers[w].get("yearly")], self.broken, month, clk, self.lang, self.pictures))
            tell()
        self.passing = False

    def _mishaps(self):
        """What breaks at the beginning of this year."""
        for m in self.deal.get("mishaps", []):
            if self._breaks(m) == self.year:
                self.broken[m["what"]] = m["eur"]

    def _breaks(self, m):
        """The year in which this breaks. None: nobody bought it, so it cannot break."""
        return m["year"] if m.get("needs") is None or m["needs"] in self.owned else None

    def _price(self, what):
        return self.broken[what[4:]] if what.startswith("fix:") else self.offers[what]["eur"]

    def left(self, basket=None):
        return self.money - sum(self._price(w) for w in (self.basket if basket is None else basket))

    def order(self, what):
        """Put something in the basket, or back. Repairs may be paid with a loan, purchases may not."""
        if self.done:
            raise game.GameError("the years are over")
        if what in self.basket:
            self.basket.remove(what)
            return
        fix = what.startswith("fix:")
        if (what[4:] not in self.broken) if fix else (what not in self.offers or what in self.owned):
            raise game.GameError("that is not for sale")
        if self.left([*self.basket, what]) < 0 and (not fix or any(not w.startswith("fix:") for w in self.basket)):
            raise game.GameError("there is not enough money for that")
        self.basket.append(what)

    def go(self, clk, tell=lambda: None):
        """Pay what is in the basket and let the year pass."""
        if self.done:
            raise game.GameError("the years are over")
        paid, bought, self.basket = self.money - self.left(), list(self.basket), []
        self.money -= paid
        self.fed = "tuna" in bought
        for what in bought:
            if what.startswith("fix:"):
                del self.broken[what[4:]]
            elif not self.offers[what].get("yearly"):
                self.owned[what] = self.year
        interest = -min(self.money, 0.0) * self.deal.get("interest", 0.0)
        self.debt = max(self.debt, -self.money)
        self._seasons(clk, tell)
        rise = (1 + self.deal.get("rise", 0.0)) ** (self.year - 1)
        total = lambda seasons, key: sum(s[key] for s in seasons)
        cost, ref = total(self.shown, "cost") * rise, total(self.before, "cost") * rise
        self.money += self.deal.get("allowance", 0.0) + ref - cost - interest
        self.ledger.append({"year": self.year, "bought": bought, "paid": round(paid), "cost": round(cost, 2), "cost_ref": round(ref, 2), "kg": round(total(self.shown, "kg")), "kg_ref": round(total(self.before, "kg")),
                            "cold_h": round(total(self.shown, "cold_h")), "interest": round(interest), "money": round(self.money), "broken": sorted(self.broken)})
        self.year += 1
        self.ledger[-1]["ahead"] = round(self.ahead())
        if not self.done:
            self._mishaps()

    def ahead(self):
        """Money and purchases, less what is still broken, against the sock of the neighbours. They mend their heat pump, and put the rest in the sock."""
        lived = self.year - 1
        sock = self.deal["money"] + self.deal.get("allowance", 0.0) * lived - sum(m["eur"] for m in self.deal.get("mishaps", []) if not m.get("needs") and m["year"] <= lived)
        return self.money + self.worth() - sum(self.broken.values()) - sock

    def worth(self):
        """What the purchases are still worth: their price, less by the same part every year of their life."""
        age = self.year                                      # the year that begins now
        return sum(self.offers[w]["eur"] * max(0.0, 1 - (age - year) / self.offers[w]["life"]) for w, year in self.owned.items())

    def score(self):
        """The last year next to the neighbours; over more years also what the whole plan brought."""
        last = self.ledger[-1] if self.ledger else {"cost": 0.0, "cost_ref": 0.0, "kg": 0, "kg_ref": 0}
        saved, spent = last["cost_ref"] - last["cost"], sum(e["paid"] for e in self.ledger)
        out = {"cost": round(last["cost"], 2), "cost_ref": round(last["cost_ref"], 2), "saved_eur": round(saved, 2), "kg": last["kg"], "kg_less": last["kg_ref"] - last["kg"], "spent_eur": round(spent),
               "cold_h": sum(e["cold_h"] for e in self.ledger), "ahead_eur": round(self.ahead()), "debt_eur": round(self.debt), "money_eur": round(self.money), "worth_eur": round(self.worth()), "owned": len(self.owned)}
        best = {"kg_less": out["kg_less"], "ahead_eur": out["ahead_eur"]}.get(self.deal.get("counts"), out["saved_eur"])
        return {**out, "saved_pct": round(best / 100, 2)}        # by which the app tells which of two attempts was better

    def status(self):
        """What the page shows of the shop."""
        cut = lambda seasons: [{k: round(v, 1) for k, v in s.items() if k != "seen"} for s in seasons]
        near = next((m for m in self.deal.get("mishaps", []) if 1 <= m["year"] - self.year <= 2), None)      # the cat hears it two years ahead, and tells it for tuna
        told = near and near["year"] - self.year == 1 and self.fed
        return {"year": min(self.year, self.years), "years": self.years, "money": round(self.money), "left": round(self.left()), "owned": self.owned, "basket": self.basket, "broken": self.broken, "ledger": self.ledger,
                "seasons": cut(self.shown), "before": cut(self.before), "passing": self.passing, "names": [name for _, name in SEASONS],
                "hum": near and {"what": near["what"] if told else None, "eur": near["eur"] if told else None}}

    def files(self):
        """The board of the last season, and all seasons of this year to look back on."""
        seen = [s["seen"] for s in self.shown]
        return {**seen[-1]["files"], "review.json": {"year": len(self.ledger), "seasons": [{**{k: v for k, v in s.items() if k != "files"}, "doc": s["files"]["mpc.json"]} for s in seen]}}


def play(one, plan, lang="en"):
    """One attempt from start to end: {"1": ["walls"], "4": ["fix:pump"]}. (score, stars, shop)"""
    with game.R.sim_clock() as clk:
        shop = Shop(one, lang)
        shop.begin(clk)
        while not shop.done:
            for what in plan.get(str(shop.year), []):
                shop.order(what)
            shop.go(clk)
    score = shop.score()
    return score, game.stars(one, score), shop
