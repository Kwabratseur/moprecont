"""Another version of the controller: fetched, checked, and never mixed with the one in the app."""
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import engines  # noqa: E402


def wheel(version, extra=()):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("moprecont/__init__.py", f'__version__ = "{version}"\n')
        z.writestr("moprecont/core/__init__.py", "")
        z.writestr("moprecont/core/only_there.py", "X = 1\n")
        z.writestr(f"moprecont-{version}.dist-info/METADATA", "x")
        for name in extra:
            z.writestr(name, "bad = 1\n")
    return out.getvalue()


@pytest.fixture
def store(tmp_path):
    files = {v: wheel(v, ("moprecont/../../out.py", "other/x.py", "/abs.py")) for v in ("1.19.0", "1.20.0", "1.22.0", "1.9.0")}
    asked = []

    def fetch(url):
        asked.append(url)
        if url == engines.INDEX:
            entry = lambda v, host="files.pythonhosted.org": {"filename": f"moprecont-{v}-py3-none-any.whl", "url": f"https://{host}/{v}", "digests": {"sha256": hashlib.sha256(files.get(v, b"")).hexdigest()}, "upload_time": "2026-12-01T00:00:00"}
            return json.dumps({"releases": {**{v: [entry(v), {"filename": "x.tar.gz"}] for v in files}, "1.23.0": [entry("1.23.0", "elsewhere.example")], "1.24.0": [{**entry("1.24.0"), "yanked": True}], "2.0.0rc1": [entry("2.0.0rc1")], "1.25.0": []}}).encode()
        return files[url.rsplit("/", 1)[1]]
    e = engines.Engines(str(tmp_path), fetch)
    e.files, e.asked = files, asked
    return e


def test_only_versions_that_can_run_from_the_official_place(store):
    assert list(store.published()) == ["1.22.0", "1.20.0"] and store.published()["1.22.0"]["date"] == "2026-12-01"
    assert store.here() == []


def test_a_version_is_fetched_once_and_holds_only_the_package(store, tmp_path):
    home = store.folder("1.20.0")
    assert store.here() == ["1.20.0"] and open(os.path.join(home, "moprecont", "__init__.py")).read() == '__version__ = "1.20.0"\n'
    found = sorted(os.path.relpath(os.path.join(d, f), tmp_path) for d, _, fs in os.walk(tmp_path) for f in fs)
    assert found == [f"engines/1.20.0/moprecont/{f}".replace("/", os.sep) for f in ("__init__.py", "core/__init__.py", "core/only_there.py")]
    n = len(store.asked)
    assert store.folder("1.20.0") == home and len(store.asked) == n


def test_what_is_refused(store, tmp_path):
    store.published()
    store.files["1.22.0"] = wheel("1.22.1")                             # not what the list said
    for version, why in (("1.22.0", "checksum"), ("1.19.0", "before"), ("1.23.0", "not published"), ("../x", "unknown"), (None, "unknown"), ("latest", "unknown")):
        with pytest.raises(engines.EngineError, match=why):
            store.folder(version)
    assert store.here() == [] and not [n for n in os.listdir(tmp_path) if n != "engines"]

    def away(url):
        raise OSError("no network")
    with pytest.raises(engines.EngineError, match="no network"):
        engines.Engines(str(tmp_path / "b"), away).published()


def test_a_version_of_your_own(store, tmp_path):
    own = tmp_path / "engines" / "my-idea" / "moprecont"
    own.mkdir(parents=True)
    (own / "__init__.py").write_text("")
    store.folder("1.20.0")
    assert store.here() == ["my-idea", "1.20.0"] and store.folder("my-idea") == str(own.parent)


def test_a_worker_uses_that_version_and_never_a_mix(store):
    home = store.folder("1.20.0")
    code = ("from bench import engines; engines.from_environment()\n"
            "import moprecont, moprecont.core.only_there as o; print(moprecont.__version__, o.X)\n"
            "try:\n    import moprecont.engine\nexcept ModuleNotFoundError as e:\n    print('no engine')")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([ROOT, os.path.join(ROOT, "src")]), engines.VARIABLE: home}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.stdout.split() == ["1.20.0", "1", "no", "engine"], out.stderr
    late = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'src'); import moprecont; from bench import engines; engines.from_environment()"], env=env, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert "already loaded" in late.stderr
