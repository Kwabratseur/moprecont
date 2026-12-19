import sys

from bench import app, replay, runtime, serve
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
