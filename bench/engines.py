"""Another version of the controller, to put next to the one in this app.

Every release of moprecont is a wheel on PyPI: plain Python that needs numpy only. ``Engines`` lists them, fetches one
when it is asked for (its checksum has to match) and unpacks the package ``moprecont`` in the data folder. A run that
gets ``MOPRECONT_ENGINE=<folder>`` then plans with that version, while the simulation around it stays that of the app.
Nothing is sent but the request for the list and the file. A version of your own works too: put its package in
``engines/<name>/moprecont``."""
import hashlib
import importlib.abc
import importlib.machinery
import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from urllib.parse import urlsplit
from urllib.request import urlopen

INDEX = "https://pypi.org/pypi/moprecont/json"
HOSTS = {"files.pythonhosted.org"}
OLDEST = (1, 20, 0)                       # before this a plan takes ten times as long, and the simulated house misses a part
VERSION = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}")
OWN = re.compile(r"[A-Za-z0-9][\w.-]{0,39}")         # a folder somebody put here: their own version, by its own name
LARGEST = 20_000_000
VARIABLE = "MOPRECONT_ENGINE"


class EngineError(ValueError):
    pass


def number(version):
    if not isinstance(version, str) or not VERSION.fullmatch(version):
        raise EngineError("unknown version of the controller")
    return tuple(int(p) for p in version.split("."))


class Only(importlib.abc.MetaPathFinder):
    """Finds the package moprecont in one folder and nowhere else: never a mix of two versions."""

    def __init__(self, folder):
        self.folder = folder

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] != "moprecont":
            return None
        for folder in path or [self.folder]:
            spec = importlib.machinery.FileFinder(folder, (importlib.machinery.SourceFileLoader, [".py"])).find_spec(name)
            if spec:
                return spec
        raise ModuleNotFoundError(f"version {os.path.basename(self.folder)} of the controller has no {name}", name=name)


def from_environment():
    """Called by a worker before it imports anything of moprecont."""
    folder = os.environ.get(VARIABLE)
    if not folder:
        return
    if any(m.split(".")[0] == "moprecont" for m in sys.modules):
        raise RuntimeError("the controller was already loaded")
    sys.meta_path.insert(0, Only(folder))


class Engines:
    def __init__(self, data_dir, fetch=None):
        self.dir, self.listed = os.path.join(data_dir, "engines"), {}
        self.fetch = fetch or self._fetch

    @staticmethod
    def _fetch(url):
        with urlopen(url, timeout=30) as r:
            data = r.read(LARGEST + 1)
        if len(data) > LARGEST:
            raise EngineError("this download is larger than expected")
        return data

    def here(self):
        """The versions that are on this computer: own ones first, then the published ones, newest first."""
        names = os.listdir(self.dir) if os.path.isdir(self.dir) else []
        names = sorted(n for n in names if OWN.fullmatch(n) and os.path.isfile(os.path.join(self.dir, n, "moprecont", "__init__.py")) and not n.startswith("new-"))
        return [n for n in names if not VERSION.fullmatch(n)] + sorted((n for n in names if VERSION.fullmatch(n)), key=number, reverse=True)

    def published(self):
        """{version: {url, sha256, date}} of what PyPI has, newest first."""
        try:
            releases = json.loads(self.fetch(INDEX))["releases"]
            found = {}
            for version, files in releases.items():
                if VERSION.fullmatch(version) and number(version) >= OLDEST:
                    wheel = next((f for f in files if f["filename"] == f"moprecont-{version}-py3-none-any.whl" and not f.get("yanked")), None)
                    if wheel and urlsplit(wheel["url"]).scheme == "https" and urlsplit(wheel["url"]).hostname in HOSTS:
                        found[version] = {"url": wheel["url"], "sha256": wheel["digests"]["sha256"], "date": str(wheel.get("upload_time") or "")[:10]}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise EngineError(f"the list of versions cannot be read: {exc}") from None
        self.listed = {v: found[v] for v in sorted(found, key=number, reverse=True)}
        return self.listed

    def folder(self, version):
        """Where a version is; it is fetched when it is not here yet."""
        if version in self.here():
            return os.path.join(self.dir, version)
        if number(version) < OLDEST:
            raise EngineError("versions before %d.%d.%d cannot run here" % OLDEST)
        home = os.path.join(self.dir, version)
        about = (self.listed or self.published()).get(version) or self.published().get(version)
        if not about:
            raise EngineError(f"version {version} is not published")
        try:
            data = self.fetch(about["url"])
        except OSError as exc:
            raise EngineError(f"version {version} cannot be fetched: {exc}") from None
        if hashlib.sha256(data).hexdigest() != about["sha256"]:
            raise EngineError(f"version {version} arrived damaged: its checksum does not match")
        os.makedirs(self.dir, exist_ok=True)
        fresh = tempfile.mkdtemp(prefix="new-", dir=self.dir)
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as wheel:
                for item in wheel.infolist():                    # only the package itself, and only below its own folder
                    parts = item.filename.split("/")
                    if parts[0] == "moprecont" and not item.is_dir() and all(re.fullmatch(r"\w[\w.-]*", p) for p in parts):
                        if item.file_size > LARGEST:
                            raise EngineError("this download is larger than expected")
                        path = os.path.join(fresh, *parts)
                        os.makedirs(os.path.dirname(path), exist_ok=True)
                        with wheel.open(item) as src, open(path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            shutil.rmtree(home, ignore_errors=True)
            os.replace(fresh, home)
        except (OSError, zipfile.BadZipFile) as exc:
            raise EngineError(f"version {version} cannot be unpacked: {exc}") from None
        finally:
            shutil.rmtree(fresh, ignore_errors=True)
        return home
