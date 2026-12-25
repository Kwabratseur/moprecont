"""HeatMind's own pages for a moment of a replay: what is kept, that it changes nothing, and learning in a run."""
import gzip
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay, run_pages, serve  # noqa: E402
from bench.library import Library  # noqa: E402

LEARN = {"goals": {"learn_days": 1, "controls": {"switch.mpc_heating_nachtverlaging": "on"}}}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The same two days on one core and on two, and six days in which HeatMind learns."""
    folder = tmp_path_factory.mktemp("runs")
    (folder / "learn_goals.json").write_text(json.dumps(LEARN))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ROOT]))
    kinds = {"one": ["--days", "2"], "two": ["--days", "2", "--workers", "2"], "learn": ["--days", "6.25", "--thermal"]}
    procs = {k: subprocess.Popen([sys.executable, "-m", "bench.replay", *more, "--live", str(folder / f"{k}.jsonl"), "--out", str(folder / f"{k}.json")],
                                 env={**env, "MOPRECONT_REPLAY_GOALS": str(folder / f"{k}_goals.json")}, cwd=folder, stdout=open(folder / f"{k}.log", "w"))
             for k, more in kinds.items()}
    assert {k: p.wait(timeout=170) for k, p in procs.items()} == {k: 0 for k in kinds}
    return folder


def rows(folder, kind):
    return [r for r in map(json.loads, (folder / f"{kind}.jsonl").read_text().splitlines()) if not r.get("done")]


def page(folder, kind, i, name):
    where = str(folder / f"{kind}.jsonl.pages")
    return json.loads(run_pages.read(where, run_pages.kept(where)[i][0], name))


def test_moments_are_spread_over_the_run_and_bounded():
    for n in (1, 5, 40, 41, 192, 8760, 35040):
        ks = [k for k in range(n) if run_pages.moment(k, n)]
        assert ks[-1] == n - 1 and len(ks) <= run_pages.MOMENTS + 1 and len(ks) >= min(n, 20)


def test_a_run_keeps_what_the_pages_read(runs):
    kept = run_pages.kept(str(runs / "one.jsonl.pages"))
    assert kept[-1] == (47, replay.START + 47 * 3600) and len(kept) <= run_pages.MOMENTS + 1
    assert all(os.path.getsize(runs / "one.jsonl.pages" / f"{k}_{t}.json.gz") < 80_000 for k, t in kept)
    mpc, states = page(runs, "one", -1, "mpc.json"), page(runs, "one", -1, "states.json")
    assert mpc["source"] == "moprecont (replay)" and mpc["network"]["nodes"] and mpc["health"] and mpc["model"]
    assert len(mpc["past"]["price"]) and states["climate.kitchen"]["attributes"]["temperature"] == 21.0
    assert page(runs, "one", -1, "live.json")
    assert mpc["incidents"]["open"] == []                                             # the plan is carried out: no banner that says otherwise


def test_the_pages_do_not_change_the_run_whatever_the_number_of_cores(runs):
    a, b = rows(runs, "one"), rows(runs, "two")
    for x, y in zip(a, b, strict=True):
        assert {k: v for k, v in x.items() if k not in ("elapsed_s", "cycle_s")} == {k: v for k, v in y.items() if k not in ("elapsed_s", "cycle_s")}
    assert run_pages.kept(str(runs / "one.jsonl.pages")) == run_pages.kept(str(runs / "two.jsonl.pages"))


def test_heatmind_learns_the_building_in_a_run(runs):
    report, last = json.loads((runs / "learn.json").read_text()), rows(runs, "learn")[-1]
    assert report["fits"] and all("error" not in fit for fit in report["fits"])
    first = report["fits"][0]
    assert first["accepted"] and first["val_new"] < first["val_old"]                # better than the model the run began with
    assert last["learning"]["fits"] == len(report["fits"]) and last["goals"]["controls"] == LEARN["goals"]["controls"]
    mpc = page(runs, "learn", -1, "mpc.json")
    assert mpc["model"]["last_attempt"]["reason"] == "nacht" and mpc["learning"]["fits"] and mpc["sources"]["loaded"] and mpc["level"]["caps"]["valves"] == 4
    assert page(runs, "learn", 0, "mpc.json")["learning"]["fits"] == []


def test_a_kept_test_has_them_in_the_library_and_an_old_one_does_not(runs, tmp_path):
    lib, settings = Library(tmp_path), {"days": 2, "step_s": 3600.0, "seed": 20261213, "scenario": None, "workers": 1}
    from moprecont import simcase
    run_id = lib.keep_replay(str(runs / "one.jsonl"), str(runs / "one.json"), str(runs / "one.log"), settings, simcase.default_case(), None, "complete")
    assert run_pages.kept(lib.pages(run_id)) == run_pages.kept(str(runs / "one.jsonl.pages"))
    shutil.copyfile(runs / "one.jsonl", tmp_path / "old.jsonl")
    old = lib.keep_replay(str(tmp_path / "old.jsonl"), str(runs / "one.json"), str(runs / "one.log"), settings, simcase.default_case(), None, "complete")
    assert run_pages.kept(lib.pages(old)) == [] and lib.get(old)


def test_reading_never_leaves_the_folder(tmp_path):
    folder = str(tmp_path / "pages")
    run_pages.keep(folder, 3, 1767225600, run_pages.pack({"mpc.json": {"a": 1}, "live.json": {}, "states.json": {}}))
    assert run_pages.read(folder, 3, "mpc.json") == b'{"a": 1}'
    assert run_pages.read(folder, 3, "../run.json") is None and run_pages.read(folder, 4, "mpc.json") is None
    (tmp_path / "pages" / "5_1767225600.json.gz").write_bytes(b"damaged")
    (tmp_path / "pages" / "note.txt").write_text("mine")
    assert run_pages.read(folder, 5, "mpc.json") is None
    run_pages.clear(folder)
    assert os.listdir(folder) == ["note.txt"]


def test_the_page_is_valid_and_only_looks():
    node = shutil.which("node")
    with open(os.path.join(ROOT, "bench", "moments.html"), encoding="utf-8") as fh:
        html = fh.read()
    assert "method" not in html and "POST" not in html                               # it has no way to change anything
    if node is None:
        pytest.skip("node is only needed to check the script")
    script = html.split("\n<script>\n", 1)[1].rsplit("</script>", 1)[0]
    result = subprocess.run([node, "--check", "-"], input=script, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_a_server_without_a_run_says_so(tmp_path):
    assert run_pages.kept(str(tmp_path / "none")) == [] and serve.MOMENTS_UI.endswith("moments.html")
    assert gzip.decompress(run_pages.pack({"mpc.json": {}})) == b'{"mpc.json":{}}'
