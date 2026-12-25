import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay, serve  # noqa: E402
from moprecont import simcase  # noqa: E402


def _env():
    env = dict(os.environ)
    entries = [ROOT, os.path.join(ROOT, "src")]
    if env.get("PYTHONPATH"):
        entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(entries)
    return env


def _call(url, method="GET", payload=None, origin=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if origin:
        headers["Origin"] = origin
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=3) as response:
            return response.status, response.read(), response.headers
    except HTTPError as exc:
        return exc.code, exc.read(), exc.headers


def _json_call(url, method="GET", payload=None, origin=None):
    code, body, _headers = _call(url, method, payload, origin)
    return code, json.loads(body)


@contextmanager
def _server(runtime, *extra):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log_path = runtime / "server.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "bench.serve", "--port", str(port),
             "--data", str(runtime), *extra],
            cwd=runtime, env=_env(), stdout=log, stderr=subprocess.STDOUT,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 15
            while True:
                if proc.poll() is not None:
                    raise AssertionError(log_path.read_text())
                try:
                    code, _ = _json_call(base + "/api/status")
                    if code == 200:
                        break
                except (URLError, ConnectionError, json.JSONDecodeError):
                    pass
                if time.monotonic() > deadline:
                    raise AssertionError("server did not start\n" + log_path.read_text())
                time.sleep(0.1)
            yield base, proc
        finally:
            try:
                _call(base + "/api/stop", "POST")
            except (URLError, ConnectionError):
                pass
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def test_goals_environment_override(tmp_path, monkeypatch):
    path = tmp_path / "goals.json"
    path.write_text(json.dumps({"setpoints": {"Living room": 22.5}, "battery_mode": "own_use"}))
    monkeypatch.setenv("MOPRECONT_REPLAY_GOALS", str(path))
    goals = replay.load_goals()
    assert goals["setpoints"]["Living room"] == 22.5
    assert goals["setpoints"]["kitchen"] == replay.DEFAULT_GOALS["setpoints"]["kitchen"]
    assert goals["battery_mode"] == "own_use"


def test_restart_settings_preserve_unspecified_values(monkeypatch):
    monkeypatch.setattr(serve.CTL, "workers", 2)
    monkeypatch.setattr(serve.CTL, "days", 7.0)
    monkeypatch.setattr(serve.CTL, "step_s", 1800.0)
    monkeypatch.setattr(serve.CTL, "seed", 123)
    monkeypatch.setattr(serve.CTL, "outlook", False)
    monkeypatch.setattr(serve.CTL, "thermal", False)
    assert serve.restart_settings({"outlook": ["true"]}) == {
        "workers": 2, "days": 7.0, "step_s": 1800.0, "seed": 123, "outlook": True, "thermal": False,
    }


def test_status_preserves_large_seed_text(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "LIVE", str(tmp_path / "live.jsonl"))
    monkeypatch.setattr(serve, "OUT", str(tmp_path / "report.json"))
    monkeypatch.setattr(serve.CTL, "proc", None)
    monkeypatch.setattr(serve.CTL, "seed", 2**63 - 1)
    state = serve.status()
    assert state["seed"] == 2**63 - 1
    assert state["seed_text"] == str(2**63 - 1)


def test_feed_sends_only_new_complete_lines(tmp_path):
    live = tmp_path / "live.jsonl"
    live.write_text('{"k": 0, "n": 3}\n{"k": 1, "n": 3}\n{"k": 2, "n"')
    with _server(tmp_path, "--no-start") as (base, _proc):
        def feed(run, start):
            code, body, headers = _call(f"{base}/bench/live.jsonl?x=1&run={run}&from={start}")
            assert code == 200
            return body.decode(), headers["X-Feed-Run"], int(headers["X-Feed-From"]), int(headers["X-Feed-Next"])

        body, run, start, following = feed("", 0)
        assert body == '{"k": 0, "n": 3}\n{"k": 1, "n": 3}\n' and start == 0 and following == len(body)
        assert feed(run, following) == ("", run, following, following)
        code, state = _json_call(base + "/api/status")       # the half-written line does not count yet
        assert code == 200 and (state["k"], state["n"], state["done"]) == (1, 3, False)
        with open(live, "a") as f:
            f.write(': 3}\n{"k": 3, "n": 3, "done": true, "report": {"ok": true}}\n')
        body, _, start, _ = feed(run, following)
        assert start == following and [json.loads(line)["k"] for line in body.splitlines()] == [2, 3]
        code, state = _json_call(base + "/api/status")
        assert state["done"] is True and state["report"] == {"ok": True}
        for other in (feed("another", following), feed(run, 10 ** 9), feed(run, "x")):
            assert other[2] == 0 and len(other[0].splitlines()) == 4          # not this page's run: all of it
        assert len(_call(base + "/bench/live.jsonl")[1].splitlines()) == 4    # and without a position too
        live.unlink()
        assert feed(run, following)[0] == "" and _json_call(base + "/api/status")[1]["k"] is None


def test_server_routes_and_short_parallel_replay(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "goals.json").write_text(json.dumps({
        "setpoints": {"Living room": 22.5}, "battery_mode": "own_use",
    }))
    with _server(runtime, "--days", "0.125", "--step-s", "3600", "--workers", "2") as (base, proc):
        deadline = time.monotonic() + 180
        while True:
            code, state = _json_call(base + "/api/status")
            assert code == 200
            if state["done"]:
                break
            if proc.poll() is not None:
                raise AssertionError((runtime / "server.log").read_text())
            if time.monotonic() > deadline:
                raise AssertionError("replay did not finish\n" + (runtime / "server.log").read_text())
            time.sleep(0.25)

        assert state["report"]["cycles"] == 3
        assert state["report"]["workers"] == 2
        assert state["report"]["ok"] is True
        records = [json.loads(line) for line in (runtime / "live.jsonl").read_text().splitlines()]
        cycles = [rec for rec in records if not rec.get("done")]
        assert len(cycles) == 3
        assert all(rec["goals"]["battery_mode"] == "own_use" for rec in cycles)
        assert all(rec["goals"]["setpoints"]["Living room"] == 22.5 for rec in cycles)

        code, body, _ = _call(base + "/")
        assert code == 200
        assert b"HeatMind's own pages are on the HeatMind tab" in body
        assert _call(base + "/pyproject.toml")[0] == 404
        assert _call(base + "/bench/serve.py")[0] == 404
        assert _call(base + "/api/pause")[0] == 405

        code, result = _json_call(base + "/api/goals", "POST",
                                  {"setpoints": {"Living room": 23.0}, "battery_mode": "bill"}, base)
        assert code == 200 and result["ok"] is True
        code, _ = _json_call(base + "/api/goals", "POST", {"battery_mode": "arbitrage"},
                             "http://evil.example")
        assert code == 403
        _code, goals = _json_call(base + "/api/goals")
        assert goals["battery_mode"] == "bill"
        assert goals["setpoints"]["Living room"] == 23.0
        stored = simcase.normalize_case(json.loads((runtime / "goals.json").read_text()))
        assert simcase.legacy_goals(stored) == goals


def test_case_api_validation_persistence_and_legacy_adapter(tmp_path):
    with _server(tmp_path, "--no-start", "--outlook") as (base, _proc):
        _code, status = _json_call(base + "/api/status")
        assert status["outlook"] is True
        code, result = _json_call(base + "/api/case")
        assert code == 200 and result["ok"] is True
        assert result["case"]["schema_version"] == 1
        assert result["profiles"]["deye_sun"]["driver"] == "slots"
        assert "official_constant" in result["scenarios"]

        code, result = _json_call(base + "/api/case", "POST", {
            "devices": {"battery": {"safety_pct": 101}},
        }, base)
        assert code == 400 and result["ok"] is False
        _code, unchanged = _json_call(base + "/api/case")
        assert unchanged["case"]["devices"]["battery"]["safety_pct"] == 10.0
        code, result = _json_call(base + "/api/case", "POST", {
            "devices": {"cooling": {"supply_min": 21}},
        }, base)
        assert code == 400 and result["ok"] is False

        code, result = _json_call(base + "/api/case", "POST", {
            "case_id": "research.a",
            "scenario": "custom_cold_week",
            "goals": {"setpoints": {"Living room": 22.5}},
            "devices": {
                "battery": {
                    "profile": "deye_sun", "mode": "arbitrage", "safety_pct": 25,
                    "reserve_ev_kwh": 1.5, "reserve_flex_kwh": 0.5,
                    "backup_hours": 2, "grid_cap_w": 7000,
                },
                "dhw": {"enabled": True, "ready_by": "19:00"},
                "ventilation": {"enabled": True, "co2_guard_ppm": 900},
                "cooling": {"enabled": True, "cv_mode": "Koelen"},
                "blinds": {"enabled": True, "zone": "bedroom"},
            },
        }, base)
        assert code == 200 and result["ok"] is True, result
        assert result["case"]["case_id"] == "research.a"
        assert result["goals"]["battery_profile"] == "deye_sun"
        stored = json.loads((tmp_path / "goals.json").read_text())
        assert stored["schema_version"] == 1
        assert stored["devices"]["battery"]["profile"] == "deye_sun"
        assert stored["devices"]["dhw"]["ready_by"] == "19:00"
        assert stored["devices"]["ventilation"]["co2_guard_ppm"] == 900.0
        assert stored["devices"]["cooling"]["cv_mode"] == "Koelen"
        assert stored["devices"]["blinds"]["zone"] == "bedroom"

        _code, goals = _json_call(base + "/api/goals")
        assert goals["battery_mode"] == "arbitrage"
        assert goals["battery_reserve_ev"] == 1.5
        assert goals["setpoints"]["Living room"] == 22.5

        code, result = _json_call(base + "/api/goals", "POST", {"battery_mode": "own_use"}, base)
        assert code == 200 and result["ok"] is True
        _code, case = _json_call(base + "/api/case")
        assert case["case"]["case_id"] == "research.a"
        assert case["case"]["devices"]["battery"]["profile"] == "deye_sun"
        assert case["case"]["devices"]["battery"]["mode"] == "own_use"


def test_restart_run_controls_validation_and_seeded_replay(tmp_path):
    with _server(tmp_path, "--no-start", "--days", "0.125", "--step-s", "3600",
                 "--seed", "7", "--workers", "1") as (base, proc):
        code, state = _json_call(base + "/api/status")
        assert code == 200
        assert {key: state[key] for key in ("days", "step_s", "seed", "workers", "outlook", "thermal")} == {
            "days": 0.125, "step_s": 3600.0, "seed": 7, "workers": 1, "outlook": False, "thermal": False,
        }
        assert state["seed_text"] == "7"

        for query in ("workers=nope", "days=", "days=0", "days=nan", "step_s=inf", "seed=-1",
                      "seed=1.5", "outlook=perhaps", "thermal=perhaps", "thermal=true&workers=2",
                      "thermal=true&step_s=1000", "days=0.00001&step_s=3600"):
            code, result = _json_call(base + "/api/restart?" + query, "POST", origin=base)
            assert code == 400 and result["ok"] is False, (query, result)
            _code, unchanged = _json_call(base + "/api/status")
            assert unchanged["running"] is False
            assert unchanged["seed"] == 7 and unchanged["days"] == 0.125

        code, result = _json_call(
            base + "/api/restart?days=0.125&step_s=3600&seed=42&workers=1&outlook=false",
            "POST", origin=base,
        )
        assert code == 200 and result == {
            "ok": True, "days": 0.125, "step_s": 3600.0, "seed": 42, "seed_text": "42",
            "workers": 1, "outlook": False, "thermal": False,
        }
        deadline = time.monotonic() + 180
        while True:
            code, state = _json_call(base + "/api/status")
            assert code == 200
            if state["done"]:
                break
            if proc.poll() is not None:
                raise AssertionError((tmp_path / "server.log").read_text())
            if time.monotonic() > deadline:
                raise AssertionError("restarted replay did not finish\n" + (tmp_path / "server.log").read_text())
            time.sleep(0.25)

        assert state["report"]["cycles"] == 3
        assert state["report"]["seed"] == 42
        assert state["report"]["ok"] is True
        assert state["seed_text"] == "42"
        assert {key: state[key] for key in ("days", "step_s", "seed", "workers", "outlook", "thermal")} == {
            "days": 0.125, "step_s": 3600.0, "seed": 42, "workers": 1, "outlook": False, "thermal": False,
        }
        records = [json.loads(line) for line in (tmp_path / "live.jsonl").read_text().splitlines()]
        cycles = [rec for rec in records if not rec.get("done")]
        expected = replay.synthetic_year(0.125, 3600, 42)
        assert [rec["t_out"] for rec in cycles] == [round(float(v), 2) for v in expected["t_out"]]


def test_thermal_restart_run_control(tmp_path):
    with _server(tmp_path, "--no-start", "--workers", "1") as (base, proc):
        code, result = _json_call(
            base + "/api/restart?days=0.0416666666667&step_s=3600&seed=7&workers=1&thermal=true",
            "POST", origin=base,
        )
        assert code == 200 and result["thermal"] is True and result["workers"] == 1
        deadline = time.monotonic() + 90
        while True:
            code, state = _json_call(base + "/api/status")
            if state["done"]:
                break
            if proc.poll() is not None or time.monotonic() > deadline:
                raise AssertionError((tmp_path / "server.log").read_text())
            time.sleep(0.25)
        assert state["thermal"] is True
        assert state["report"]["thermal"]["mode"] == "independent"
        rec = json.loads((tmp_path / "live.jsonl").read_text().splitlines()[0])
        assert rec["thermal_mode"] == "independent" and rec["realized"]["mpc"]["cost_cum"] == rec["cost_plan"]


def test_boptest_routes_validate_and_report_missing_mcp(tmp_path):
    with _server(tmp_path, "--no-start", "--mcp-data", str(tmp_path / "missing-mcp")) as (base, _proc):
        code, result = _json_call(base + "/api/boptest/options")
        assert code == 503 and result["ok"] is False
        assert "token file is missing" in result["error"]
        assert "Bearer" not in result["error"]

        code, result = _json_call(base + "/api/boptest/runs?limit=nope")
        assert code == 400 and result["ok"] is False
        code, result = _json_call(base + "/api/boptest/run?id=invalid")
        assert code == 400 and result["ok"] is False

        payload = {
            "testcase": "twozone_apartment_hydronic", "scenario": "custom_cold_week",
            "start_day": 0, "ident_days": 0.5, "eval_days": 0.25,
            "gate": False, "no_fit": True,
        }
        code, result = _json_call(base + "/api/boptest/run", "POST", {}, base)
        assert code == 400 and result["ok"] is False
        code, result = _json_call(base + "/api/boptest/run", "POST", payload, base)
        assert code == 202 and result["ok"] is True
        job_id = result["job"]["job_id"]
        deadline = time.monotonic() + 5
        while True:
            code, result = _json_call(base + "/api/boptest/job?id=" + job_id)
            assert code == 200
            if result["job"]["status"] != "running":
                break
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert result["job"]["status"] == "failed"
        assert "token file is missing" in result["job"]["error"]
        assert "Bearer" not in result["job"]["error"]

        code, result = _json_call(base + "/api/boptest/run", "POST", payload, "http://evil.example")
        assert code == 403 and "error" in result


def test_port_conflict_does_not_start_replay(tmp_path):
    runtime = tmp_path / "runtime"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        result = subprocess.run(
            [sys.executable, "-m", "bench.serve", "--port", str(port),
             "--data", str(runtime), "--days", "0.125"],
            cwd=tmp_path, env=_env(), capture_output=True, text=True, timeout=15,
        )
    assert result.returncode != 0
    assert not (runtime / "replay_year.log").exists()
    assert not (runtime / "live.jsonl").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX host-header smoke test")
def test_server_rejects_foreign_host_header(tmp_path):
    import http.client

    with _server(tmp_path, "--no-start") as (base, _proc):
        port = int(base.rsplit(":", 1)[1])
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        connection.putrequest("GET", "/api/status", skip_host=True)
        connection.putheader("Host", "evil.example")
        connection.endheaders()
        response = connection.getresponse()
        assert response.status == 403
        response.read()
        connection.close()
