"""What if: a copy that follows the real house, changes that are checked, a longer past, and the queue of variants."""
import json
import os
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import houses, local_house as lh, real_house as rh, replay, what_if as W  # noqa: E402
from bench.boptest_env import TESTCASES  # noqa: E402
from bench.ha_source import HAError, HomeAssistant  # noqa: E402
from bench.library import Library  # noqa: E402
from bench.scenarios import list_scenarios  # noqa: E402
from bench.what_if_ui import WhatIfs  # noqa: E402
from moprecont import __version__  # noqa: E402
from moprecont.publish import model_json_payload  # noqa: E402

plain = lambda o: json.loads(json.dumps(o))


@pytest.fixture(scope="module")
def lived():
    """A HeatMind that ran for two days in the example house: what it publishes, and how warm the house really is."""
    house = lh.LocalHouse(4, lang="en", days=12, history=192)
    with replay.sim_clock() as clk:
        house.warm_up(clk)
        clk["t"] = house.now()
        house.plan()
        house.record()
        files = house.files()
        return {"mpc": plain(files["mpc.json"]), "states": plain(files["states.json"]), "model": plain(model_json_payload(house.eng, house.now())),
                "x": np.array(house.thermal.x["mpc"])}


@pytest.fixture(scope="module")
def start(lived):
    return plain(rh.start_point(lived["mpc"], lived["states"], lived["model"]))


# ------------------------------------------------------------------ the copy
def test_the_copy_finds_what_nobody_measured(lived, start):
    past = W.Past(start)
    assert np.abs(past.x[-1] - lived["x"]).max() < .15                       # rooms, and the floors and walls behind them
    trust = past.trust()
    assert trust["runs"] >= 2 and trust["off_k"] < .3 and set(trust["rooms"]) == {r["name"] for r in start["house"]["rooms"]}
    measured, simulated = trust["heat_pump_kwh"]
    assert simulated == pytest.approx(measured, rel=.15)


def test_without_a_meter_on_the_heat_pump_it_still_holds_the_temperature(start):
    trust = W.Past({**start, "seen": {}}).trust()
    assert trust["off_k"] < .5 and "heat_pump_kwh" not in trust


def test_too_short_a_past_gives_no_verdict(start):
    short = plain(start)
    cut = short["now"] - 60
    short["now"] = 60
    short["t0"] += 900 * cut
    short["series"] = {k: v[cut:] for k, v in short["series"].items()}
    short["seen"] = {k: v[cut:] for k, v in short["seen"].items()}
    short["supply"] = short["supply"][cut:]
    for room in short["rooms"].values():
        room.update({k: v[cut:] for k, v in room.items()})
    assert W.Past(short).trust() is None
    with pytest.raises(W.WhatIfError):
        W.prepare(W.check({"way": "back", "days": 1}), short)


@pytest.mark.parametrize("order", [
    {"way": "sideways"}, {"days": 0}, {"days": 8}, {"days": True}, {"way": "free", "scenario": "none"}, {"scenario": "official_constant"}, {"change": []},
    {"change": {"colour": 1}}, {"change": {"engine": "../x"}}, {"change": {"engine": 3}}, {"change": {"house": {"rooms": []}}}, {"change": {"wish_k": 9}}, {"change": {"controls": {"select.mpc_heating_profiel": "Nope"}}},
    {"change": {"controls": {"switch.kitchen": "on"}}}, {"change": {"contract": {"kind": "free"}}}, {"change": {"contract": {"kind": "fixed", "buy": .3}}},
    {"change": {"contract": {"kind": "same", "net": 1}}}, {"way": "free", "month": 13}, {"way": "free", "month": 7, "spell": "rain"}, {"way": "ahead", "month": 7}])
def test_an_order_that_makes_no_sense_is_refused(order):
    with pytest.raises(W.WhatIfError):
        W.check(order)


def test_the_app_house_can_start_in_another_month():
    spec = W.check({"way": "free", "days": 1, "month": 7, "spell": "heat", "change": {"controls": {"number.mpc_heating_tapwater_douches": 2}}})
    assert (spec["month"], spec["spell"]) == (7, "heat")
    assert "month" not in W.check({"way": "free", "days": 1})


def test_contracts():
    t = time.mktime((2026, 1, 5, 0, 0, 0, 0, 0, -1)) + 900.0 * np.arange(7 * 96)              # a week from Monday
    buy, sell = .3 + .1 * np.sin(np.arange(len(t)) / 15), np.full(len(t), .06)
    same = W.prices(t, buy, sell, {"kind": "same"})
    assert (same[0] == buy).all() and (same[1] == sell).all()
    assert (W.prices(t, buy, sell, {"kind": "same", "net": True})[1] == buy).all()                 # net metering: a kWh back is worth a kWh
    fixed = W.prices(t, buy, sell, {"kind": "fixed", "buy": .28, "sell": .04})
    assert set(fixed[0]) == {.28} and set(fixed[1]) == {.04}
    two = W.prices(t, buy, sell, {"kind": "day_night", "buy": .3, "low": .2, "sell": .05})[0]
    assert two[8 * 4] == .3 and two[3 * 4] == .2 and set(two[5 * 96:]) == {.2}                     # the weekend is cheap all day
    market = W.prices(t, buy, sell, {"kind": "dynamic"})
    assert market[0].std() > .01 and np.allclose(market[0], (market[1] + W.MARKUP) * W.TAX)


def test_what_changes_in_a_house(start):
    house = start["house"]
    assert W.changed_house(house, {"battery_kwh": house["battery_kwh"] * 2})["battery_kw"] == house["battery_kw"] * 2
    bare = houses.normalize({**house, "battery_kwh": 0, "battery_kw": 0})
    assert W.changed_house(bare, {"battery_kwh": 8})["battery_kw"] == 4
    better = W.changed_house(house, {"insulation": 4})
    assert better["rooms"][0]["loss_w_k"] < house["rooms"][0]["loss_w_k"] and better["battery_kwh"] == house["battery_kwh"]
    with pytest.raises(ValueError):
        W.changed_house(house, {"battery_kwh": 900})


def test_panels_on_a_house_that_had_none(start):
    without = plain(start)
    without["house"] = houses.normalize({**start["house"], "pv_kwp": 0})
    without["series"]["pv"] = [0.0] * len(start["series"]["pv"])
    copied = W.Copy(W.Past(without), W.check_change({"house": {"pv_kwp": 5}}), without["now"], 1)
    best = 5 * 850 * W.CLOUDY                                               # what five kWp give on an average day with the sun square on them
    assert .1 * best < copied.Y["solar"].max() < best and copied.Y["solar"].min() == 0 and copied.Y["window_sun"].max() == 0
    assert copied.shown["window_sun_w"] == without["house"]["window_sun_w"]                        # still the same building in the library


def test_the_car_drives_what_its_battery_meter_says(start):
    doc = plain(start)
    n = doc["now"]
    soc = [80.0] * (n - 20) + [70.0] * 10 + [75.0] * 11                                     # ten per cent on the road, then five at the charger
    doc["seen"]["car_soc"] = soc
    copied = W.Copy(W.Past(doc), W.check_change({}), n - 40, 40 / 96)
    assert copied.driven(n - 21, True) == pytest.approx(.1) and not copied.car_home(n - 21)
    assert copied.driven(n - 11, True) == 0 and copied.car_home(n - 11)
    assert copied.full[1] == pytest.approx(.8)
    seen = copied.measured()
    assert seen["kept"] < 0 and seen["cost"] is not None
    doc["seen"].pop("car_soc")
    assert "kept" not in W.Copy(W.Past(doc), W.check_change({}), n - 40, 40 / 96).measured()             # unknown is not zero


# ------------------------------------------------------------------ further back than two days
def rows_of(start, model, days=4):
    """The history Home Assistant would have: the days before the two that HeatMind kept."""
    end = start["t0"] + 900 * start["now"]
    begin, history = end - days * 86400, {}
    for key, (entity, attribute) in rh.wanted(model).items():
        value = {"T": 20.0, "sp": 20.5}.get(key.split("|")[-1], {"To": 4.0, "P": 400.0, "price": .31, "sup": 34.0, "outlet": 34.0, "dhw": 0.0, "bat_soc": 50.0, "ev": 0.0,
                                                                 "ev_soc": 60.0, "grid_power": 900.0, "pv_actual": 0.0, "battery_actual": 200.0}.get(key, 0.0))
        have = history.setdefault(entity, [(begin, {} if attribute else value)])
        if attribute:
            have[0][1][attribute] = value
    return begin, end, history


def test_the_history_of_home_assistant_makes_the_past_longer(lived, start):
    begin, _, history = rows_of(start, lived["model"])
    # what the sensors said in the two days that HeatMind knows as well shows which way the battery meter counts
    seen, t2 = start["series"], start["t0"] + 900.0 * np.arange(start["now"] + 1)
    grid, base = np.array([v or 0.0 for v in start["seen"]["grid"]]), np.array(seen["base"][:len(t2)])
    pump = np.array([v or 0.0 for v in start["seen"]["heat_pump"]])
    entity = {k: v[0] for k, v in rh.wanted(lived["model"]).items()}
    for key, a in {"grid_power": grid, "P": pump, "pv_actual": np.zeros(len(t2)), "ev": np.zeros(len(t2)), "battery_actual": base + pump - grid}.items():
        history[entity[key]] += list(zip(t2, a))                             # here a battery that charges counts negative
    doc = rh.start_point(lived["mpc"], lived["states"], lived["model"], history=history)
    extra = doc["now"] - start["now"]
    assert extra == round((start["t0"] - begin) / 900) and doc["t0"] == pytest.approx(begin, abs=900)
    name = doc["house"]["rooms"][0]["name"]
    assert doc["rooms"][name]["T"][5] == 20.0 and doc["rooms"][name]["T"][extra:] == start["rooms"][name]["T"]
    assert doc["series"]["base"][5] == pytest.approx(900 - 400 + 200, abs=1)      # grid - heat pump + what the battery gave
    assert doc["series"]["t_out"][5] == 4.0 and doc["series"]["price"][extra:] == start["series"]["price"]
    assert rh.start_point(lived["mpc"], lived["states"], lived["model"], history={})["now"] == start["now"]


def test_a_quarter_is_the_mean_of_what_happened_in_it():
    t = 1.8e9 + 900.0 * np.arange(4)
    rows = [(t[0] - 50, 100.0), (t[1] + 450, 300.0), (t[2] + 10, None)]
    assert rh.on_grid(rows, None, t, mean=True)[:2].tolist() == [100, 200] and np.isnan(rh.on_grid(rows, None, t, mean=True)[2:]).all()
    assert rh.on_grid([(t[1], {"temperature": 21})], "temperature", t)[1:].tolist() == [21, 21, 21]


def test_history_is_asked_day_by_day_and_only_read(tmp_path):
    asked, end = [], 1.8e9

    class FakeHA(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url, body = urlsplit(self.path), {}
            if url.path == "/local/house/mpc.json":
                body = {"zones": [1]}
            elif url.path.startswith("/api/history/period/"):
                begin, query = datetime.fromisoformat(unquote(url.path.rsplit("/", 1)[1])).timestamp(), parse_qs(url.query, keep_blank_values=True)
                asked.append((self.command, begin, query))
                stamp = lambda s: datetime.fromtimestamp(begin + s).astimezone().isoformat()
                fresh = begin >= end - 3 * 86400 - 1                          # it remembers three days
                body = [[{"entity_id": e, "state": "1.5", "attributes": {"unit_of_measurement": "kW", "current_temperature": 20.5}, "last_updated": stamp(0)},
                         *([{"state": "unavailable", "last_changed": stamp(60)}, {"state": "2", "last_changed": stamp(120)}] if fresh else [])]
                        for e in query["filter_entity_id"][0].split(",")]
            self.send_response(200 if self.headers.get("Authorization") in (None, "Bearer key") else 401)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())
        do_POST = do_GET

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHA)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ha = HomeAssistant(str(tmp_path))
        address = f"http://127.0.0.1:{server.server_address[1]}"
        ha.connect({"url": address})
        assert ha.history({"sensor.a"}, end, 8) == {} and not asked            # without a token there is nothing to ask
        assert ha.model() is None                                             # an older HeatMind
        ha.connect({"url": address, "token": "key"})
        out = ha.history({"sensor.a", "climate.b"}, end, 8)
    finally:
        server.shutdown()
        server.server_close()
    assert {m for m, _, _ in asked} == {"GET"} and len({b for _, b, _ in asked}) == 4                  # three days, and one with nothing new
    assert [v for _, v in out["sensor.a"]][-3:] == [1500.0, None, 2000.0]                              # kW become W, a gap stays a gap
    assert out["climate.b"][0][1]["current_temperature"] == 20.5
    assert all(("minimal_response" in q) == (q["filter_entity_id"] == ["sensor.a"]) for _, _, q in asked)
    assert [t for t, _ in out["sensor.a"]] == sorted(t for t, _ in out["sensor.a"])


# ------------------------------------------------------------------ the queue
class Published:
    """The connected house, without a network."""

    def __init__(self, lived, broken=False):
        self.lived, self.broken = lived, broken

    def file(self, name):
        if self.broken:
            raise HAError("Home Assistant cannot be reached")
        return self.lived[name.split(".")[0]]

    def model(self):
        return self.lived["model"]

    def status(self):
        return {"token": False}


@pytest.fixture
def desk(tmp_path):
    ended = []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.path.join(ROOT, "src")]))
    desk = WhatIfs(str(tmp_path), Library(str(tmp_path / "lib")), env, lambda *a: ended.append(a), slots=3)
    desk.ended = ended
    yield desk
    desk.close()


def until(look, seconds=120):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if look():
            return look()
        time.sleep(.1)
    raise AssertionError("not in time")


def test_variants_next_to_the_house_as_it_is(desk, lived):
    with pytest.raises(W.WhatIfError):
        desk.order({"way": "ahead", "days": 1, "variants": []})                # there is no starting point yet
    desk.make(Published(lived, broken=True))
    until(lambda: desk.making["state"] == "failed")
    assert "cannot be reached" in desk.making["error"] and desk.start() is None
    desk.make(Published(lived))
    until(lambda: desk.making["state"] != "busy")
    first = desk.start()
    assert desk.making["state"] == "done" and first["trust"]["off_k"] < .3 and first["back_days"] == 1.5 and first["exact"]
    if os.name != "nt":
        assert os.stat(desk.start_path).st_mode & 0o777 == 0o600                # it is somebody's house
    for raw in ({"variants": [{}] * 25}, {"way": "back", "days": 3, "variants": []}, {"variants": [{"change": {"house": {"battery_kwh": 900}}}]}, {"variants": "all"}):
        with pytest.raises(ValueError):
            desk.order(raw)
    assert not desk.queue()
    group = desk.order({"name": " Two  ideas ", "way": "back", "days": .25, "variants": [
        {"label": "Warmer", "change": {"wish_k": 1}}, {"label": "Nothing", "change": {}}, {"label": "Fixed", "change": {"contract": {"kind": "fixed", "buy": .4, "sell": .02}}}]})
    assert [j["label"] for j in desk.queue()] == ["", "Warmer", "Fixed"] and desk.busy()["count"] == 3          # nothing changed is the reference
    until(lambda: desk.ended)
    assert desk.ended[0][0] == group and [j["state"] for j in desk.queue()] == ["complete"] * 3 and desk.busy() is None
    runs = {r["what_if"]["label"]: r for r in desk.library.list()["runs"]}
    ref, warm, fixed = runs[""], runs["Warmer"], runs["Fixed"]
    assert ref["what_if"]["reference"] and ref["what_if"]["group_name"] == "Two ideas" and ref["days"] == .25 and ref["kind"] == "twin"
    assert ref["metrics"]["measured"]["hp_kwh"] > 0 and warm["metrics"]["mpc"]["hp"] > ref["metrics"]["mpc"]["hp"]
    real, copied = ref["metrics"]["measured"], ref["metrics"]["mpc"]
    assert copied["cost"] - copied["kept"] == pytest.approx(real["cost"] - real["kept"], abs=.6)              # as it is, it costs what it did cost
    assert desk.library.compare([r["id"] for r in (ref, warm, fixed)])["unfair"] == [[], ["wishes"], ["prices"]]
    assert ref["metrics"]["mpc"]["cost"] - ref["metrics"]["base"]["cost"] == pytest.approx(ref["metrics"]["stored"] - desk_saving(desk, ref), abs=.01)
    assert sorted(os.listdir(desk.dir)) == ["start.json", "trust.json"]                                   # the queue leaves nothing behind


def desk_saving(desk, run):
    return desk.library.get(run["id"])["report"]["saved_eur"]


def test_two_versions_of_the_controller_next_to_each_other(desk):
    """The simulation is the same; only what plans differs. Here the other version is one of your own that never plans."""
    own = os.path.join(desk.engines.dir, "never-plans", "moprecont")
    shutil.copytree(os.path.join(ROOT, "src", "moprecont"), own, ignore=shutil.ignore_patterns("__pycache__"))
    for name, old, new in (("__init__.py", f'__version__ = "{__version__}"', '__version__ = "0.0.7"'),
                           ("plan.py", "        opt = mc.optimise(", "        raise RuntimeError('no plan today')\n        opt = mc.optimise(")):
        with open(os.path.join(own, name), encoding="utf-8") as fh:
            text = fh.read()
        assert text.count(old) == 1
        with open(os.path.join(own, name), "w", encoding="utf-8") as fh:
            fh.write(text.replace(old, new))
    desk.order({"way": "free", "days": .25, "variants": [{"label": "Never plans", "change": {"engine": "never-plans"}}, {"label": "This one", "change": {"engine": __version__}}]}, houses.example("en"))
    assert [j["label"] for j in desk.queue()] == ["", "Never plans"]            # the version of the app is no change
    until(lambda: desk.ended)
    assert [(j["state"], j["error"]) for j in desk.queue()] == [("complete", None)] * 2
    runs = {r["what_if"]["label"]: r for r in desk.library.list()["runs"]}
    mine, other = runs[""], runs["Never plans"]
    assert (mine["version"], other["version"]) == (__version__, "never-plans (0.0.7)")
    assert mine["metrics"]["base"]["cost"] == pytest.approx(other["metrics"]["base"]["cost"], abs=.01) and mine["metrics"]["mpc"] != other["metrics"]["mpc"]
    assert "version" in desk.library.compare([mine["id"], other["id"]])["unfair"][1]
    with pytest.raises(ValueError):
        desk.order({"way": "free", "days": .25, "variants": [{"change": {"engine": "1.19.0"}}]}, houses.example("en"))


def test_stopping_and_closing(desk):
    house = houses.example("en")
    group = desk.order({"way": "free", "days": 30, "variants": [{"label": str(n), "change": {"wish_k": n / 10}} for n in range(1, 6)]}, house)
    until(lambda: sum(j["state"] == "running" for j in desk.queue()) == 3)
    procs = [j["proc"] for j in desk.jobs if j["proc"]]
    waiting = next(j["id"] for j in desk.queue() if j["state"] == "queued")
    assert desk.stop(job=waiting) == 1 and desk.stop(group="other") == 0 and desk.stop(group=group) == 5
    until(lambda: all(p.poll() is not None for p in procs) and desk.ended)
    assert len(desk.ended) == 1                                                  # one message, not one for every process that stops
    assert {j["state"] for j in desk.queue()} == {"stopped"} and not desk.library.list()["runs"] and not os.listdir(desk.dir)


def test_a_run_that_breaks_says_why(desk, monkeypatch):
    monkeypatch.setattr("bench.what_if_ui.what_if_command", lambda args: [sys.executable, "-c", "raise ValueError('no such house')"])
    desk.order({"way": "free", "days": 1, "variants": []}, houses.example("en"))
    until(lambda: desk.ended)
    assert desk.queue()[0]["state"] == "failed" and "no such house" in desk.queue()[0]["error"] and "no such house" in desk.ended[0][2]


def test_the_page_is_valid_and_knows_every_field():
    with open(os.path.join(ROOT, "bench", "whatif.html"), encoding="utf-8") as fh:
        page = fh.read()
    for key in ("battery_kwh", "pv_kwp", "heat_pump_kw", "insulation"):
        assert f'key: "{key}"' in page and key in W.FIELDS
    for name in lh.CONTROLS["select.mpc_heating_profiel"][1]["options"]:
        assert name == "Eigen" or name in page
    for name in lh.CONTROLS["select.mpc_heating_battery_mode"][1]["options"]:
        assert name + ":" in page
    for kind in W.CONTRACTS:
        assert kind + ":" in page
    entity = re.search(r'const AHEAD = "(.*?)"', page)[1]
    low, high = re.search(r'key: "ahead".*?lo: (\d+), hi: (\d+)', page).groups()
    assert (lh.CONTROLS[entity][1]["min"], lh.CONTROLS[entity][1]["max"]) == (int(low), int(high))
    assert W.check_change({"controls": {entity: 12}})["controls"] == {entity: 12}


def test_the_examples_of_the_app_ask_what_exists():
    """The guide starts tests with one click: every field, contract and profile in it must be one the program takes."""
    with open(os.path.join(ROOT, "bench", "app.html"), encoding="utf-8") as fh:
        page = fh.read()
    part = page[page.index("const EXAMPLES = ["):page.index("const takes =")]
    fields = set(re.findall(r"[{,] (\w+): (?:\[|known|real|h\.)", part.replace("({", "{")))
    assert fields == {"battery_kwh", "contract", "pv_kwp", "insulation", "wish_k", "profile", "engine"}
    with open(os.path.join(ROOT, "bench", "whatif.html"), encoding="utf-8") as fh:
        form = fh.read()
    for key in fields:
        assert f'key: "{key}"' in form
    kinds = [k.replace('"', "").split(", ") for k in re.findall(r"contract: real\(\) \? \[(.*?)\] : \[(.*?)\]", part)[0]]
    assert "dynamic" not in kinds[1]                                     # the house in the app has market prices already
    for kind in kinds[0] + kinds[1]:
        assert kind in W.CONTRACTS
    for name in re.findall(r"profile: \[(.*?)\]", part)[0].replace('"', "").split(", "):
        assert name in lh.CONTROLS["select.mpc_heating_profiel"][1]["options"]
    building = re.search(r'testcase: "(\w+)", scenario: "(\w+)"', page)
    assert building[2] in list_scenarios() and building[1] in TESTCASES
