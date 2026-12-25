"""The library: every test is kept, can be managed and run again, and is only compared fairly."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import houses  # noqa: E402
from bench.library import Library, LibraryError, broken, flatten, reason, unfair  # noqa: E402
from moprecont import simcase  # noqa: E402

HOUSE = houses.normalize({"name": "Test house", "battery_kwh": 10, "battery_kw": 5, "rooms": [
    {"name": "One", "floor": 0, "area": 20}, {"name": "Two", "floor": 0, "area": 10, "neighbours": ["One"]}]})


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Two real replays: plan figures over 27 hours, and two houses with real costs over three."""
    folder = tmp_path_factory.mktemp("replays")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT]))
    kinds = {"plan": ["--days", "1.125", "--step-s", "3600"], "real": ["--days", "0.125", "--step-s", "900", "--thermal"]}
    runs = [subprocess.Popen([sys.executable, "-m", "bench.replay", *more, "--live", str(folder / f"{k}.jsonl"), "--out", str(folder / f"{k}.json")],
                             env=env, cwd=folder, stdout=open(folder / f"{k}.log", "w")) for k, more in kinds.items()]
    assert [r.wait(timeout=100) for r in runs] == [0, 0]
    return folder


SETTINGS = {"plan": {"days": 1.125, "step_s": 3600.0, "seed": 20261213, "scenario": None, "workers": 1},
            "real": {"days": 0.125, "step_s": 900.0, "seed": 20261213, "scenario": None, "workers": 1, "thermal": True}}


def keep(lib, replays, kind="plan", status="complete", house=None, name="", live=None):
    return lib.keep_replay(str(live or replays / f"{kind}.jsonl"), str(replays / f"{kind}.json"), str(replays / f"{kind}.log"), SETTINGS[kind],
                           simcase.default_case(), house, status, name=name)


def boptest(lib, run_id, scenario="boptest_typical_heat_day_dynamic", case="bestest_hydronic", **manifest):
    """A stored BOPTEST test, as the MCP server leaves it."""
    folder = lib.registry.runs / run_id
    folder.mkdir()
    config = {"testcase": case, "scenario": scenario, "start_day": 7.0, "eval_days": 14.0, "ident_days": 7.0, "step": 900}
    report = {"testcase": case, "ok": True, "baseline": {"cost_eur": 40.0, "energy_kwh": 300.0, "kwh": 90.0, "kh_under": 5.0, "kh_over": 0.0},
              "mpc": {"cost_eur": 37.0, "energy_kwh": 290.0, "kwh": 95.0, "kh_under": 4.0, "kh_over": 1.0}}
    (folder / "run.json").write_text(json.dumps({"manifest_version": 1, "run_id": run_id, "kind": "boptest", "status": "complete", "case_name": case,
                                                 "engine_version": "1.0.0", "created_at": "2026-01-02T03:04:05+00:00", "config": config, **manifest}))
    if manifest.get("status", "complete") == "complete":
        (folder / "report.json").write_text(json.dumps(report))
        (folder / "contract.jsonl").write_text("{}\n")
    return run_id


def test_a_replay_is_kept_with_everything_to_see_and_repeat_it(tmp_path, replays):
    lib = Library(tmp_path)
    plan, real = keep(lib, replays, house=HOUSE, name="First"), keep(lib, replays, "real")
    cards = {c["id"]: c for c in lib.list()["runs"]}
    assert set(cards) == {plan, real} and lib.list()["size"] > 0
    a, b = cards[plan], cards[real]
    assert (a["kind"], a["status"], a["name"], a["house"], a["days_done"]) == ("replay", "complete", "First", "Test house", 1.125)
    assert not a["realized"] and a["metrics"]["mpc"]["cost"] > 0 and "cold" not in a["metrics"]["mpc"]      # plan figures say nothing about comfort
    assert b["realized"] and b["metrics"]["mpc"]["cold"] is not None and b["house"] is None
    assert a["feed"] and a["contract"] and a["version"]
    whole = lib.get(plan)
    assert whole["settings"]["house.battery_kwh"] == 10 and whole["settings"]["days"] == 1.125 and whole["log"]
    kind, config, case, house = lib.again(plan)
    assert (kind, house, config["step_s"]) == ("replay", HOUSE, 3600.0) and simcase.normalize_case(case) == case
    curves = lib.series([plan, real], 10)["series"]
    assert len(curves[plan]["h"]) <= 10 and curves[plan]["h"][-1] == pytest.approx(26.0) and curves[plan]["cost_mpc"][-1] > 0
    assert curves[real]["temp_base"] and len({len(v) for v in curves[real].values()}) == 1


def test_a_stopped_replay_is_kept_from_one_simulated_day_on(tmp_path, replays):
    lib, short = Library(tmp_path / "lib"), tmp_path / "short.jsonl"
    lines = (replays / "plan.jsonl").read_text().splitlines()
    short.write_text("\n".join(lines[:20]) + "\n")
    assert keep(lib, replays, status="stopped", live=short) is None and not lib.list()["runs"]
    short.write_text("\n".join(lines[:25]) + '\n{"k": 25, "n"')                                       # killed in the middle of a line
    card = lib.card(keep(lib, replays, status="stopped", live=short))
    assert card["status"] == "stopped" and card["days"] == 1.125 and card["days_done"] == pytest.approx(25 / 24, abs=.001)
    assert card["metrics"]["mpc"]["cost"] == pytest.approx(json.loads(lines[24])["cost_plan"])
    assert lib.series([card["id"]])["series"][card["id"]]["cost_mpc"][-1] == pytest.approx(card["metrics"]["mpc"]["cost"], abs=.001)


def test_a_test_is_in_the_list_once_all_of_it_is_stored(tmp_path, replays, monkeypatch):
    """The page asked for the list while a finished replay was being stored, and showed it as failed."""
    from bench import library, share
    lib, seen = Library(tmp_path / "lib"), []

    def looked(real):
        def step(*args, **kwargs):
            seen.append([c["status"] for c in lib.list()["runs"]])
            return real(*args, **kwargs)
        return step
    monkeypatch.setattr(library, "write_json", looked(library.write_json))
    monkeypatch.setattr(share, "write_json", looked(share.write_json))
    run_id = keep(lib, replays, name="Kept")
    assert len(seen) >= 3 and not any(seen[:-1]) and [c["status"] for c in lib.list()["runs"]] == ["complete"]     # the last one is its name
    packed = share.pack(lib, [run_id], "Room")
    seen.clear()
    share.unpack(lib, packed)
    assert len(seen) >= 2 and all(s == ["complete"] for s in seen) and len(lib.list()["runs"]) == 2 and not lib.half
    # storing goes wrong: what is there is shown, as failed
    monkeypatch.setattr(library, "write_json", lambda *a: (_ for _ in ()).throw(RuntimeError("no space left")))
    with pytest.raises(RuntimeError):
        keep(lib, replays)
    assert not lib.half and sorted(c["status"] for c in lib.list()["runs"]) == ["complete", "complete", "failed"]


def test_a_failed_replay_says_why(tmp_path, replays):
    lib, log = Library(tmp_path / "lib"), tmp_path / "replay.log"
    log.write_text("starting\nTraceback (most recent call last):\n  File \"x.py\", line 1, in <module>\nValueError: the house has no roof\n")
    run_id = lib.keep_replay(str(tmp_path / "none.jsonl"), str(tmp_path / "none.json"), str(log), SETTINGS["plan"], simcase.default_case(), None, "failed")
    card = lib.card(run_id)
    assert card["status"] == "failed" and "the house has no roof" in card["error"] and card["metrics"] is None and not card["contract"]
    with pytest.raises(LibraryError):
        lib.series([run_id])


def test_a_replay_that_broke_a_limit_names_it_and_keeps_its_figures(tmp_path, replays):
    report = json.loads((replays / "real.json").read_text())
    out = tmp_path / "real.json"
    out.write_text(json.dumps({**report, "ok": False, "violations": {"errors": [], "fuse": [], "comfort_hi": [0, 3, 5, 7, 9]}}))
    lib = Library(tmp_path / "lib")
    run_id = lib.keep_replay(str(replays / "real.jsonl"), str(out), str(replays / "real.log"), SETTINGS["real"], simcase.default_case(), None, "failed")
    card = lib.card(run_id)
    assert (card["status"], card["error"]) == ("failed", "limit not kept: a thermostat above what is allowed (cycle 0, 3, 5, 7, ...)")
    assert lib.get(run_id)["report"]["mpc"] == report["mpc"] and not lib.get(run_id)["report"].get("stopped")
    assert broken(None) is None and broken(report) is None
    assert broken({"violations": {"errors": [[4, "ValueError: no roof"]], "fuse": [4]}}) == "ValueError: no roof"
    assert broken({"violations": {"backup": [{"kind": "doubt"}], "fuse": [2]}}) == "limit not kept: a battery without its reserve; more power than the main fuse allows (cycle 2)"


def test_the_reason_is_one_line():
    trace = """boptest 12 failed: ^^^^^
  File "fmi1.py", line 200, in __init__
    raise Exception(f"Failed to load {path}")
Exception: Failed to load wrapped.so. libgfortran.so.4: cannot open shared object file
\"\"\"

The above exception was the direct cause of the following exception:

Traceback (most recent call"""
    assert reason(trace) == "Exception: Failed to load wrapped.so. libgfortran.so.4: cannot open shared object file"
    assert reason("boptest 12 was stopped") == "boptest 12 was stopped" and reason(None) == "it stopped without a message"
    assert reason("a.b.HouseDocError: no roof\nbye") == "a.b.HouseDocError: no roof"


def test_name_note_and_trash(tmp_path):
    lib = Library(tmp_path)
    run_id = boptest(lib, "a" * 16)
    assert lib.describe({"id": run_id, "name": "  Cold weeks ", "note": "two\nlines"})["run"]["name"] == "Cold weeks"
    assert Library(tmp_path).card(run_id)["note"] == "two\nlines"                                      # also after a restart
    for wrong in ({"id": run_id}, {"id": run_id, "name": "x" * 81}, {"id": run_id, "name": 5}, {"id": "../" + run_id, "name": "x"}, {"id": "b" * 16, "name": "x"},
                  {"name": "x"}, {"id": [run_id], "name": "x"}, {"id": run_id, "name": "\x00"}):
        with pytest.raises(LibraryError):
            lib.describe(wrong)
    with pytest.raises(LibraryError, match="trash"):
        lib.delete({"ids": [run_id]})
    lib.trash({"ids": [run_id]})
    assert lib.card(run_id)["trashed"]
    lib.trash({"ids": [run_id]}, away=False)
    assert not lib.card(run_id)["trashed"] and lib.card(run_id)["name"] == "Cold weeks"
    lib.trash({"ids": [run_id]})
    assert lib.delete({"ids": [run_id]}) == {"ids": [run_id]} and not (tmp_path / "runs" / run_id).exists()
    for wrong in ({}, {"ids": []}, {"ids": run_id}, {"ids": [None]}, {"ids": ["b" * 16] * 2}):
        with pytest.raises(LibraryError):
            lib.trash(wrong)


def test_a_test_that_runs_cannot_be_thrown_away(tmp_path):
    lib = Library(tmp_path)
    old, busy = boptest(lib, "a" * 16, status="running"), boptest(lib, "b" * 16, status="running", created_at="2999-01-01T00:00:00+00:00")
    assert lib.card(old)["status"] == "stopped" and "closed" in lib.card(old)["error"]                 # left behind by an earlier session
    assert lib.card(busy)["status"] == "running"
    with pytest.raises(LibraryError):
        lib.trash({"ids": [busy]})
    lib.busy = lambda: {old}
    assert lib.card(old)["status"] == "running"


def test_a_damaged_or_foreign_folder_is_skipped(tmp_path):
    lib = Library(tmp_path)
    good = boptest(lib, "a" * 16)
    (tmp_path / "runs" / "notes").mkdir()
    (tmp_path / "runs" / ("b" * 16)).mkdir()
    (tmp_path / "runs" / ("b" * 16) / "run.json").write_text("{not json")
    if hasattr(os, "symlink") and os.name != "nt":
        (tmp_path / "runs" / ("c" * 16)).symlink_to(tmp_path / "runs" / good, target_is_directory=True)
    ids = [c["id"] for c in lib.list()["runs"]]
    assert good in ids and "c" * 16 not in ids and "notes" not in ids


def test_what_makes_two_tests_incomparable():
    card = dict(kind="replay", case="synthetic_year", days_done=7.0, start_day=None, scenario=None, seed=1, realized=True, version="1")
    base = (card, HOUSE, {"step_s": 900.0, "goals.mode": "comfort"})

    def why(house=HOUSE, settings=None, **change):
        return unfair(base, ({**card, **change}, house, {**base[2], **(settings or {})}))
    assert why() == []
    assert why(house=houses.normalize({**HOUSE, "battery_kwh": 20})) == ["equipment"]
    assert why(house=houses.renovate(HOUSE, 4, None)) == ["insulation"]                                # still the same house, better insulated
    assert why(house=houses.normalize({**HOUSE, "rooms": [{**HOUSE["rooms"][0], "area": 30}, HOUSE["rooms"][1]]}))[0] == "building"
    assert why(house=None) == ["building"]
    assert why(days_done=6.0) == ["period"] and why(seed=2) == ["weather"] and why(realized=False) == ["basis"]
    assert why(scenario="official_winter_peak", version="2", settings={"goals.mode": "eco", "step_s": 1800.0}) == ["step", "prices", "wishes", "version"]
    plan = ({**card, "realized": False}, HOUSE, base[2])
    assert unfair(plan, plan) == ["plan"]
    assert why(settings={"weather.month": 7}) == ["weather"] and why(settings={"weather.month": 1, "weather.spell": "cold"}) == ["weather"]
    showers = {"devices.dhw.enabled": True, "devices.dhw.showers": 2, "devices.dhw.legionella_day": 6}
    assert why(settings=showers) == ["devices"]                                                        # one house showers and the other does not
    base[2].update(showers)
    assert why(settings={"devices.dhw.showers": 4}) == ["devices"]
    assert why(settings={"devices.dhw.legionella_day": 3}) == ["wishes"]


def test_a_comparison_names_what_differs(tmp_path):
    lib = Library(tmp_path)
    a = boptest(lib, "a" * 16)
    b = boptest(lib, "b" * 16, scenario="boptest_typical_heat_day_constant")
    c = boptest(lib, "c" * 16, scenario="boptest_peak_heat_day_dynamic")
    out = lib.compare([a, b, c])
    assert [r["id"] for r in out["runs"]] == [a, b, c]
    assert {d["key"]: d["values"] for d in out["differs"]} == {"scenario": ["boptest_typical_heat_day_dynamic", "boptest_typical_heat_day_constant",
                                                                           "boptest_peak_heat_day_dynamic"]}
    assert out["unfair"] == [[], ["prices"], ["period"]]                                             # other weeks, the same kind of prices
    assert len(lib.compare([a, a])["runs"]) == 1
    for wrong in ([], [format(i, "016x") for i in range(7)], ["x"]):
        with pytest.raises(LibraryError):
            lib.compare(wrong)
    assert flatten({"a": {"b": [1]}, "c": None}) == {"a.b": [1], "c": None}


def test_a_period_of_the_twin_counts_from_the_start_of_the_house(tmp_path):
    lib = Library(tmp_path)
    keys = ["t", "price", "t_out"] + [f"{k}_{s}" for k in ("cost", "grid", "hp", "soc", "ev", "temp") for s in ("with", "without")]
    since = 1_000_000.0
    rows = [[since + 86400.0 * 9 + 900 * i, .2, 3.0, *([5.0 + i] * 12)] for i in range(1, 97)]            # the last day of ten
    status = {"step_s": 900, "seed": 3, "scenario": None, "t": rows[-1][0], "twin": {
        "since": since, "with": {"cost": 90.0, "kwh": 300.0, "hp_kwh": 100.0, "cold_kh": 1.0}, "without": {"cost": 100.0, "kwh": 310.0, "hp_kwh": 110.0, "cold_kh": 0.0},
        "stored_eur": 2.0, "saved_eur": 12.0}}
    run_id = lib.keep_twin({"keys": keys, "rows": rows}, status, HOUSE, {"select.mpc_heating_profiel": "Zuinig"})
    card = lib.card(run_id)
    assert (card["kind"], card["days"], card["metrics"]["stored"], card["metrics"]["base"]["cost"]) == ("twin", 10.0, 2.0, 100.0) and card["realized"]
    assert lib.series([run_id])["series"][run_id]["h"][0] == pytest.approx(216.25)
    assert lib.get(run_id)["settings"]["controls.select.mpc_heating_profiel"] == "Zuinig"
    with pytest.raises(LibraryError):
        lib.keep_twin({"keys": keys, "rows": rows[:1]}, status, HOUSE)
    # a house with a hot-water tank, in a July with a heatwave
    warm = {**status, "month": 7, "spell": "heat", "twin": {**status["twin"], **{k: {**status["twin"][k], "devices": {"dhw": {"tank_c": 50.0}}} for k in ("with", "without")}}}
    other = lib.keep_twin({"keys": keys, "rows": rows}, warm, houses.normalize({**HOUSE, "devices": {"hot_water": True}}))
    kept = lib.get(other)
    assert (kept["settings"]["weather.month"], kept["settings"]["weather.spell"], kept["settings"]["house.devices.hot_water"]) == (7, "heat", True)
    assert {"weather", "devices"} <= set(lib.compare([run_id, other])["unfair"][1])


# ------------------------------------------------------------------ through the server
@pytest.fixture
def server(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.path.join(ROOT, "src")]))
    proc = subprocess.Popen([sys.executable, "-u", "-m", "bench.serve", "--port", "0", "--no-start", "--workers", "1", "--data", str(tmp_path / "d"),
                             "--mcp-data", str(tmp_path / "mcp")], env=env, stdout=subprocess.PIPE, text=True)
    base = next(line.split()[1] for line in proc.stdout if line.startswith("[serve] http"))
    yield base[:-len("/bench/replay_live.html")]
    proc.terminate()
    proc.stdout.close()
    proc.wait(timeout=20)


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urlopen(Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=20) as r:
            return r.status, r.read()
    except HTTPError as exc:
        with exc:
            return exc.code, exc.read()


def get(url, body=None):
    code, answer = call(url, body)
    assert code in (200, 202), answer
    return json.loads(answer)


def until(look, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = look()
        if found:
            return found
        time.sleep(.15)
    raise AssertionError("not in time")


def test_a_replay_is_followed_kept_and_repeated_with_a_change(server):
    api = server + "/api/library"
    assert get(api)["runs"] == [] and get(server + "/api/activity") == {"running": [], "waiting": [], "ended": [], "seq": 0}
    assert b"window.BIEB" in call(server + "/app/library")[1]
    get(server + "/api/restart?days=0.125&step_s=3600&workers=1", {})
    until(lambda: get(server + "/api/activity")["running"] or get(server + "/api/activity")["ended"])
    first = until(lambda: get(server + "/api/activity")["ended"])[0]
    assert (first["seq"], first["kind"], first["status"], first["run"]["days"]) == (1, "replay", "complete", 0.125)
    assert get(f"{api}/run?id={first['id']}")["run"]["id"] == first["id"]
    assert call(f"{api}/feed?id={first['id']}")[1].count(b"\n") == 4                                  # three hours and the closing line

    seen = get(server + "/api/moments")                                                               # HeatMind's own pages, of the run and of the test
    assert seen["moments"] and seen["running"] is False and [m["k"] for m in seen["moments"]] == [0, 1, 2]
    assert get(f"{server}/api/moments?test={first['id']}")["moments"] == seen["moments"]
    for where in ("now", first["id"]):
        assert get(f"{server}/moments/{where}/2/mpc.json")["source"] == "moprecont (replay)"
    for path in ("now/2/run.json", "now/7/mpc.json", "now/x/mpc.json", "now/2", "../now/2/mpc.json", "0" * 16 + "/2/mpc.json"):
        assert call(f"{server}/moments/{path}")[0] == 404, path
    assert call(server + "/api/moments?test=../x")[0] == 404 and b"window.MOMENTS" in call(server + "/app/moments")[1]

    house = get(server + "/api/houses")["standard"][0]["house"]
    get(server + "/api/houses/use", {"house": house})
    assert get(api + "/again", {"id": first["id"], "name": "Dearer", "changes": {"scenario": "official_winter_peak"}}) == {"ok": True, "kind": "replay"}
    second = until(lambda: get(server + "/api/activity")["ended"][1:])[0]
    assert second["name"] == "Dearer" and second["run"]["house"] is None                               # its own four rooms, not the house of today
    both = get(f"{api}/compare?ids={first['id']},{second['id']}")
    assert "scenario" in {d["key"] for d in both["differs"]} and both["unfair"][1] == ["plan", "prices"]
    assert set(get(f"{api}/series?points=50&ids={first['id']},{second['id']}")["series"]) == {first["id"], second["id"]}

    assert get(api + "/again", {"id": first["id"], "name": "Summer", "changes": {"month": 7, "spell": "heat"}})["kind"] == "replay"
    third = until(lambda: get(server + "/api/activity")["ended"][2:])[0]
    summer = get(f"{api}/run?id={third['id']}")
    assert summer["settings"]["weather.month"] == 7 and summer["settings"]["weather.spell"] == "heat"
    assert get(f"{api}/compare?ids={first['id']},{third['id']}")["unfair"][1] == ["weather", "plan"]
    assert get(server + "/api/case")["case"]["weather"] == {"month": 7, "spell": "heat"}               # as with every test that runs again: the page shows its case

    for changes in ({"month": 13}, {"spell": "snow"}, {"house": {"battery_kwh": 5}}, {"days": 0}, {"colour": 1}, {"scenario": "none"}, []):
        assert call(api + "/again", {"id": first["id"], "changes": changes})[0] == 400
    for path in ("/run?id=../../etc", "/run", "/series?ids=x", "/other", "/compare"):
        assert call(api + path)[0] in (400, 404)
    assert call(api + "/feed?id=" + "0" * 16)[0] == 404
    assert call(api + "/keep-twin", {})[0] == 400                                                      # no simulated house is running
    assert call(api + "/colour", {})[0] in (400, 404)
    get(server + "/api/restart?days=300&step_s=3600&workers=1", {})
    until(lambda: get(server + "/api/activity")["running"])
    get(server + "/api/stop", {})
    gone = get(server + "/api/activity")["ended"][-1]
    assert (gone["id"], gone["status"], gone["run"]) == (None, "stopped", None) or gone["run"]["days_done"] >= 1
    assert len(get(api)["runs"]) == (3 if gone["id"] is None else 4)


def test_a_stored_test_can_only_be_looked_at():
    """?test=<id> on the replay page: nothing there may steer or start the simulation that runs meanwhile."""
    with open(os.path.join(ROOT, "bench", "replay_live.html"), encoding="utf-8") as fh:
        page = fh.read()
    assert 'if (TEST) openTest();\nelse { poll(); pollStatus(); loadGoals();' in page
    assert "if (controlled && !TEST)" in page and "if (!TEST) loadGoals()" in page
    assert '!TEST || !["outlook", "goals", "experiments"].includes(tab)' in page


def test_the_page_is_valid_and_knows_every_reason():
    with open(os.path.join(ROOT, "bench", "library.html"), encoding="utf-8") as fh:
        page = fh.read()
    with open(os.path.join(ROOT, "bench", "library.py"), encoding="utf-8") as fh:
        codes = set(re.findall(r'out\.append\("(\w+)"\)', fh.read()))
    known = re.search(r"const WHY = \{(.*?)\};", page, re.S).group(1)
    assert codes and all(re.search(rf"\b{code}: T\(", known) for code in codes), codes
    assert not re.search(r"""(?:src|href)=["']https?:""", page)
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is only needed for the inline UI checks")
    share = re.search(r"^  const shareable = (.*);$", page, re.M).group(1)                            # an export leaves out the house and its rooms
    subprocess.run([node, "-e", f"""const LABEL = {{ "house.battery_kwh": 1, "house.name": 1 }}, f = {share};
const out = JSON.stringify(f({{ runs: [{{ id: "a", house: "My house" }}], unfair: [[]], differs: ["house.battery_kwh", "house.name", "house.Parlour.area", "goals.setpoints.Parlour"].map(key => ({{ key, values: [1, 2] }})) }}, {{ series: {{}} }}));
if (/Parlour|My house|house.name/.test(out) || !out.includes("battery_kwh")) throw new Error(out);"""], check=True, timeout=30)
    for script in re.findall(r"<script>(.*?)</script>", page, re.S):
        subprocess.run([node, "-e", f"new Function({json.dumps(script)})"], check=True, timeout=30)
