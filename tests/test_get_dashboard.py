"""Fetching the HeatMind pages and the buildings: a busy server gets another try, a wrong file never gets in."""
import io
import os
import sys
from urllib.error import HTTPError, URLError

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import boptest_env, fetch, get_dashboard  # noqa: E402

BODY = b"window.__HEATMAMD_PAGES = {}"


@pytest.fixture
def server(monkeypatch):
    """What the server answers, one by one, and how long was waited in between."""
    answers, waited = [], []

    def urlopen(url, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)
    monkeypatch.setattr(get_dashboard, "urlopen", urlopen)
    monkeypatch.setattr(get_dashboard, "SHA256", get_dashboard.digest(BODY))
    monkeypatch.setattr(fetch.time, "sleep", waited.append)
    return answers, waited


def error(code):
    return HTTPError("https://example.org", code, "message", {}, None)


def test_a_busy_server_gets_another_try(server, tmp_path):
    answers, waited = server
    answers += [error(503), error(429), error(500), BODY]
    assert get_dashboard.main(["--target", str(tmp_path / "web" / "pages.js")]) == 0
    assert (tmp_path / "web" / "pages.js").read_bytes() == BODY and waited == [2, 5, 15]


def test_it_gives_up(server, tmp_path):
    answers, waited = server
    answers += [error(503)] * 9
    with pytest.raises(HTTPError):
        get_dashboard.main(["--target", str(tmp_path / "pages.js")])
    assert len(waited) == 4 and not (tmp_path / "pages.js").exists()
    for useless in (error(404), URLError("no connection")):
        answers[:] = [useless, BODY]
        with pytest.raises(URLError):
            get_dashboard.main(["--target", str(tmp_path / "pages.js")])
    assert len(waited) == 4


def test_another_file_does_not_get_in(server, tmp_path):
    server[0].append(b"something else")
    with pytest.raises(SystemExit, match="not heatmind-dashboard"):
        get_dashboard.main(["--target", str(tmp_path / "pages.js")])
    assert not (tmp_path / "pages.js").exists()


def test_a_building_of_boptest_gets_another_try_too(server, monkeypatch, tmp_path):
    answers = [error(503), error(503), None]

    def urlretrieve(url, target):
        answer = answers.pop(0)
        if answer:
            raise answer
    monkeypatch.setattr(boptest_env.urllib.request, "urlretrieve", urlretrieve)
    boptest_env._download("https://example.org/a.fmu", tmp_path / "a.fmu", "the building a")
    assert not answers and server[1] == [2, 5]
