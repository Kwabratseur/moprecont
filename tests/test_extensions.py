"""Tabs from another package: found when it is installed, left out when something is wrong with it, and otherwise not there."""
import json
import os
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import desktop_app, extensions, runtime  # noqa: E402

GOOD = '''
import os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
class Lab:
    api = 1
    name = {"nl": "Proefje", "en": "Trial</script>"}
    note = about = {"nl": "een tekst.", "en": "a text."}
    page, help, rests = os.path.join(HERE, "page.html"), os.path.join(HERE, "help.js"), True
    def __init__(self, data_dir, env, houses):
        self.data, self.env, self.houses = data_dir, env, houses
    def get(self, path):
        if path: raise ValueError("unknown endpoint")
        return {"houses": self.houses is not None}
    def post(self, path, body):
        if path == "worker":
            from bench.runtime import extension_command
            return {"said": subprocess.run(extension_command("trial_pack.work", ["a", "b"]), env=self.env, capture_output=True, text=True).stdout.strip()}
        raise ValueError("not that")
    def file(self, path):
        return os.path.join(HERE, "some.json") if path == "some.json" else None
    def stop(self):
        open(os.path.join(self.data, "stopped"), "w").close()
'''


def install(folder, name, entry, files):
    """A package as pip leaves it behind."""
    info = folder / f"{name}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[{extensions.GROUP}]\n{entry}\n")
    for path, text in files.items():
        (folder / path).parent.mkdir(exist_ok=True)
        (folder / path).write_text(text)


def ask(url, body=None):
    try:
        with urlopen(Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=20) as r:
            return r.status, r.read().decode()
    except HTTPError as exc:
        with exc:
            return exc.code, exc.read().decode()


def run(tmp_path, *more):
    pages = tmp_path / "pages.js"
    pages.write_text("window.__HEATMAMD_PAGES = {};")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.path.join(ROOT, "src"), *map(str, more)]), MOPRECONT_DASHBOARD=str(pages))
    proc = subprocess.Popen([sys.executable, "-m", "bench.desktop_app", "--no-browser", "--with-parent", "--data", str(tmp_path / "d")],
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc, next(json.loads(line[6:]) for line in proc.stdout if line.startswith("[app] "))["url"][:-4]


@pytest.fixture
def packs(tmp_path):
    folder = tmp_path / "packs"
    install(folder, "trial-pack", "trial = trial_pack:Lab", {
        "trial_pack/__init__.py": GOOD, "trial_pack/work.py": "import sys\ndef main():\n    print('+'.join(sys.argv[1:]))\nif __name__ == '__main__':\n    main()\n",
        "trial_pack/page.html": "<p>hello</p>", "trial_pack/help.js": "// help of the trial", "trial_pack/some.json": '{"a": 1}'})
    install(folder, "broken-pack", "broken = broken_pack:Lab", {"broken_pack.py": "raise RuntimeError('ouch')"})
    install(folder, "old-pack", "old = old_pack:Lab", {"old_pack.py": "class Lab:\n    api = 0\n"})
    install(folder, "rude-pack", "library = trial_pack:Lab", {"rude_pack.py": ""})
    return folder


def test_a_package_brings_its_tab(tmp_path, packs):
    proc, base = run(tmp_path, packs)
    try:
        page = ask(base + "/app")[1]
        assert '"id": "trial"' in page and "Trial\\u003c/script>" in page and "/*EXTENSIONS*/" not in page
        assert "broken" not in page.split("EXTRAS = ")[1].split(";")[0]
        assert ask(base + "/app/trial?lang=nl") == (200, "<p>hello</p>")
        assert ask(base + "/app/help.js")[1].endswith("// help of the trial")
        assert json.loads(ask(base + "/api/trial")[1]) == {"houses": True} and ask(base + "/api/trial/else")[0] == 404
        assert ask(base + "/trial/some.json") == (200, '{"a": 1}') and ask(base + "/trial/../secret")[0] == 404 and ask(base + "/trial/")[0] == 404
        assert ask(base + "/api/trial/worker", {})[1] == json.dumps({"ok": True, "said": "a+b"})
        code, body = ask(base + "/api/trial/else", {})
        assert code == 400 and json.loads(body) == {"ok": False, "error": "not that"}
        assert ask(base + "/api/library")[0] == 200 and "runs" in ask(base + "/api/library")[1]              # nobody takes the place of a tab
        with pytest.raises(HTTPError, match="403"):
            urlopen(Request(base + "/api/trial/worker", data=b"{}", headers={"Origin": "https://example.com"}), timeout=10)
    finally:
        said = proc.communicate(timeout=20)[1]
    assert (tmp_path / "d" / "stopped").exists()
    assert "broken: ouch" in said and "old: it is made for version 0" in said and "library: its name cannot be used" in said


def test_without_a_package_nothing_is_there(tmp_path, monkeypatch):
    monkeypatch.setattr(extensions.metadata, "entry_points", lambda group: [])
    assert extensions.start(str(tmp_path), {}, None) == {} and extensions.described({}) == [] and extensions.helps({}) == "" and extensions.packages() == []
    with open(os.path.join(ROOT, "bench", "app.html"), encoding="utf-8") as fh:
        assert fh.read().count("/*EXTENSIONS*/[]") == 1


def test_a_worker_in_the_packaged_app(monkeypatch):
    """There is no Python there: the app itself runs the module, but only one of an extension."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "argv", ["app"])
    assert runtime.extension_command("json.tool", ["x"]) == [sys.executable, runtime.INTERNAL_EXTENSION, "json.tool", "x"]
    monkeypatch.setattr(extensions, "packages", lambda: [("trial", "trial-pack", "trial_pack")])
    with pytest.raises(SystemExit, match="not part of an extension"):
        desktop_app.worker([runtime.INTERNAL_EXTENSION, "json.tool", "x"])
    called = type(sys)("trial_pack")
    called.main = lambda: called.__dict__.update(seen=sys.argv[1:])
    monkeypatch.setitem(sys.modules, "trial_pack", called)
    assert desktop_app.worker([runtime.INTERNAL_EXTENSION, "trial_pack", "x"]) == 0 and called.seen == ["x"]
