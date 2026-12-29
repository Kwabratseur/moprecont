import os
import ssl
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import app, boptest_env, mcp_app, mcp_server, replay, run_boptest, runtime, serve
from tools import smoke_executable


def test_replay_command_from_python(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert runtime.replay_command(["--days", "1"]) == [
        sys.executable, "-m", "bench.replay", "--days", "1",
    ]


def test_replay_command_from_frozen_executable(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert runtime.replay_command(["--days", "1"]) == [
        sys.executable, "--internal-replay", "--days", "1",
    ]


def test_boptest_command_from_frozen_executable(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert runtime.boptest_command(["--testcase", "bestest_air"]) == [
        sys.executable, "--internal-boptest", "--testcase", "bestest_air",
    ]


def test_app_dispatches_internal_replay_and_cleans_argv(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["moprecont-replay", "--internal-replay", "--days", "1"])
    monkeypatch.setattr(replay, "main", lambda: calls.append(list(sys.argv)) or 7)
    monkeypatch.setattr(serve, "main", lambda: calls.append("serve") or 8)
    assert app.main() == 7
    assert calls == [["moprecont-replay", "--days", "1"]]


def test_app_dispatches_ui_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["moprecont-replay", "--no-start"])
    monkeypatch.setattr(replay, "main", lambda: calls.append("replay") or 7)
    monkeypatch.setattr(serve, "main", lambda: calls.append(list(sys.argv)) or 8)
    assert app.main() == 8
    assert calls == [["moprecont-replay", "--no-start"]]


def test_mcp_app_dispatches_internal_boptest_and_cleans_argv(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["moprecont-mcp", "--internal-boptest", "--testcase", "bestest_air"])
    monkeypatch.setattr(run_boptest, "main", lambda: calls.append(list(sys.argv)) or 7)
    monkeypatch.setattr(mcp_server, "main", lambda: calls.append("server") or 8)
    assert mcp_app.main() == 7
    assert calls == [["moprecont-mcp", "--testcase", "bestest_air"]]


def test_mcp_app_dispatches_server_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["moprecont-mcp", "--data", "/tmp/runs"])
    monkeypatch.setattr(mcp_server, "main", lambda: calls.append(list(sys.argv)) or 8)
    assert mcp_app.main() == 8
    assert calls == [["moprecont-mcp", "--data", "/tmp/runs"]]


def test_smoke_stop_process_kills_windows_tree(monkeypatch):
    calls = []

    class Process:
        pid = 123

        def wait(self, timeout):
            calls.append(("wait", timeout))
            return 0

    monkeypatch.setattr(smoke_executable.os, "name", "nt")
    monkeypatch.setattr(smoke_executable.subprocess, "run",
                        lambda command, **kwargs: calls.append((command, kwargs)))
    smoke_executable.stop_process(Process())
    assert calls[0][0] == ["taskkill", "/F", "/T", "/PID", "123"]
    assert calls[0][1]["check"] is False
    assert calls[1] == ("wait", 10)


@pytest.fixture
def frozen_elsewhere(monkeypatch, tmp_path):
    """A program frozen on another distribution: Python looks for certificates in folders that are not here."""
    monkeypatch.setenv("SSL_CERT_FILE", "")
    paths = SimpleNamespace(cafile=None, capath=None)
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths)
    monkeypatch.setattr(runtime.os, "name", "posix")
    return paths


def test_https_uses_the_certificates_of_this_computer(frozen_elsewhere, tmp_path):
    fedora = tmp_path / "tls-ca-bundle.pem"
    fedora.write_text("")
    assert runtime.find_certificates([str(tmp_path / "ubuntu.crt"), str(fedora)]) == str(fedora) == os.environ["SSL_CERT_FILE"]


def test_https_falls_back_on_the_list_in_the_package(frozen_elsewhere, monkeypatch):
    monkeypatch.setitem(sys.modules, "certifi", SimpleNamespace(where=lambda: "/app/cacert.pem"))
    assert runtime.find_certificates([]) == "/app/cacert.pem" == os.environ["SSL_CERT_FILE"]
    monkeypatch.setitem(sys.modules, "certifi", None)                                         # not installed
    assert runtime.find_certificates([]) is None


def test_https_that_works_is_left_alone(frozen_elsewhere, tmp_path):
    here = tmp_path / "own.pem"
    here.write_text("")
    frozen_elsewhere.capath = str(tmp_path)
    assert runtime.find_certificates([str(here)]) == str(here)                                # a folder without certificates
    (tmp_path / "0a1b2c3d.0").write_text("")
    assert runtime.find_certificates([str(here)]) is None
    frozen_elsewhere.capath, frozen_elsewhere.cafile = None, "/etc/ssl/cert.pem"
    assert runtime.find_certificates([str(here)]) is None


def test_a_failed_download_says_what_and_where_from(monkeypatch, tmp_path):
    def refuse(url, target):
        raise urllib.error.URLError("certificate verify failed")
    monkeypatch.setattr(boptest_env.urllib.request, "urlretrieve", refuse)
    with pytest.raises(RuntimeError, match="the building bestest_air from raw.githubusercontent.com: certificate verify failed"):
        boptest_env.ensure_fmu("bestest_air", tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]                                # nothing half-done stays behind


def test_every_page_and_script_goes_into_the_packages():
    """A file that is only in the checkout is missing in the installed app, and the page that asks for it stops half way."""
    root = Path(__file__).resolve().parent.parent
    build = (root / "tools" / "build_executable.py").read_text(encoding="utf-8")
    files = [path.name for path in (root / "bench").iterdir() if path.suffix in (".html", ".js")]
    assert "answers.js" in files and [name for name in files if f"'{name}'" not in build] == []


def test_the_packaged_app_takes_the_installed_extensions_along(monkeypatch, tmp_path):
    from bench import extensions
    from tools import build_executable

    def build(command):
        seen.extend(command)
        made = tmp_path / command[command.index("--name") + 1]
        made.mkdir()
        (made / (made.name + (".exe" if os.name == "nt" else ""))).touch()

    seen = []
    pages = Path(build_executable.__file__).resolve().parents[1] / "bench" / "web" / "heatmind-dashboard.js"
    there = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: self == pages or there(self))
    monkeypatch.setitem(sys.modules, "PyInstaller", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "PyInstaller.__main__", SimpleNamespace(run=build))
    monkeypatch.setitem(sys.modules, "fmpy", SimpleNamespace())
    monkeypatch.setattr(extensions, "packages", lambda: [("trial", "trial-pack", "trial_pack")])
    monkeypatch.setattr(sys, "argv", ["build", "--kind", "app", "--dist", str(tmp_path), "--work", str(tmp_path / "work")])
    assert build_executable.main() == 0
    at = seen.index("trial_pack")
    assert seen[at - 1:at + 3] == ["--collect-all", "trial_pack", "--copy-metadata", "trial-pack"]
