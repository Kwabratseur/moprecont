"""What each use paid for its electricity against the average price, with the battery and solar power counted."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from moprecont import energyflow as ef, health  # noqa: E402

NOW = 1798650000 // 900 * 900


def day(use, price, n=96, soc=0.0):
    """``use(i)``: {grid, solar, battery, heat_pump, car} (W) of quarter i; the rest follows from the balance."""
    hist = {k: [] for k in ("t", *ef.HIST_KEYS)}
    for i in range(n):
        u = use(i)
        f = ef.flows(u.get("grid", 0), u.get("battery", 0), u.get("solar", 0), u.get("heat_pump", 0), u.get("car", 0))
        hist["t"].append(NOW - (n - i) * 900)
        for k in ef.HIST_KEYS:
            hist[k].append(soc if k == "soc" else f.get(k))
    return hist, [[t, price(i)] for i, t in enumerate(hist["t"])]


CHEAP = lambda i: 0.10 if i < 48 else 0.30           # the first half of the day is cheap, 0.20 on average


def test_straight_from_the_grid_is_the_price_of_that_moment():
    hist, prices = day(lambda i: {"grid": 3000, "heat_pump": 2000 if i < 48 else 0, "car": 0 if i < 48 else 3000}, CHEAP)
    got = ef.bought(hist, prices, NOW)
    assert got["price"] == 0.2 and got["hours"] == 24
    assert got["uses"]["heat_pump"]["ratio"] == got["uses"]["heat_pump"]["moment"] == 0.5 and got["uses"]["car"]["ratio"] == 1.5
    assert got["uses"]["heat_pump"]["kwh"] == 24 and got["uses"]["total"]["kwh"] == 72
    assert got["uses"]["total"]["ratio"] == 1.0


def test_electricity_from_the_battery_costs_what_was_paid_when_it_was_charged():
    """The case of the report: the heat pump runs in the dear hours, on a battery that was filled in the cheap ones."""
    hist, prices = day(lambda i: {"grid": 2000, "battery": 2000} if i < 48 else {"battery": -1500, "heat_pump": 1500}, CHEAP)
    x = ef.bought(hist, prices, NOW, cap_kwh=32, eta=0.95)["uses"]["heat_pump"]
    assert x["moment"] == 1.5, "without the battery it would have been dear"
    assert x["ratio"] == pytest.approx(0.5 / 0.95 ** 2, abs=0.002), "the cheap price, with the losses of the battery"
    assert x["battery_kwh"] == x["bought_kwh"] == 18


def test_solar_power_is_not_bought_also_not_by_way_of_the_battery():
    hist, prices = day(lambda i: {"solar": 2000, "battery": 1000, "heat_pump": 1000} if i < 48 else {"battery": -800, "heat_pump": 800}, CHEAP)
    got = ef.bought(hist, prices, NOW, cap_kwh=20)["uses"]
    assert got["heat_pump"]["ratio"] is None and got["heat_pump"]["solar_kwh"] == pytest.approx(21.6, abs=0.05)
    assert health.bought_check({"24": {"price": .2, "uses": got}}) is None


def test_what_was_in_the_battery_before_counts_at_the_average_price():
    hist, prices = day(lambda i: {"battery": -500, "heat_pump": 500}, CHEAP, soc=80.0)
    assert ef.bought(hist, prices, NOW, cap_kwh=32, eta=1.0)["uses"]["heat_pump"]["ratio"] == 1.0


def test_nothing_is_told_without_a_meter_prices_or_when_power_is_free():
    hist, prices = day(lambda i: {"grid": 1000}, CHEAP)
    assert ef.bought(None, prices, NOW) is None and ef.bought(hist, None, NOW) is None
    assert ef.bought(hist, [[t, 0.0] for t, _ in prices], NOW) is None
    hist["grid"] = [None] * 96
    assert ef.bought(hist, prices, NOW) is None


def test_the_check_tells_every_use_and_blames_the_right_one():
    use = lambda kwh, ratio: {"kwh": kwh, "bought_kwh": kwh, "ratio": ratio}
    got = health.bought_check({"24": {"price": .222, "uses": {"heat_pump": use(17, .9), "car": use(20, 1.2), "rest": use(8, 1.3), "total": use(45, 1.1)}},
                               "48": {"hours": 47, "uses": {"total": use(90, 1.02)}}})
    assert got["title"] == "Stroom ingekocht tegen 1.10× de gemiddelde prijs" and got["status"] == "warn"
    assert got["detail"] == "afgelopen 24 u, gemiddelde prijs € 0.222/kWh: warmtepomp 0.90×, auto 1.20×, huishouden 1.30×; 48 u: 1.02×"
    assert got["advice"].startswith("De auto betaalt")
    good = health.bought_check({"24": {"price": .222, "uses": {"rest": use(8, .8), "total": use(8, .8)}}})
    assert good["status"] == "ok" and not good.get("advice")


def test_a_simulated_house_has_it_in_its_plan():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bench import local_house, replay
    h = local_house.LocalHouse(days=6, history=8)
    with replay.sim_clock() as clk:
        h.warm_up(clk)
        for _ in range(44):
            clk["t"] = h.now()
            h.plan()
            h.record()
            h.advance()
        clk["t"] = h.now()
        h.plan()
    bought = h.out["energy"]["bought"]
    check = next(c for c in h.out["health"]["checks"] if c["id"] == "price_timing")
    day = bought["24"]["uses"]
    assert {"heat_pump", "rest", "total"} <= set(day) and day["total"]["kwh"] > 5 and "huishouden" in check["detail"]
    assert day["total"]["kwh"] == pytest.approx(sum(day[u]["kwh"] for u in ef.BUYERS), abs=0.05)
    assert all(0 <= x["battery_kwh"] <= x["kwh"] and x["bought_kwh"] + x["solar_kwh"] == pytest.approx(x["kwh"], abs=0.03) for x in day.values())
