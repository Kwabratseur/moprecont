"""Smoke-test the frozen app: the simulated house, a replay and (on Linux) a BOPTEST building, then a clean end."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

ENGINE = Path(__file__).resolve().parents[1] / "src" / "moprecont"
BUILDING = {"testcase": "bestest_hydronic", "ident_days": 0.5, "eval_days": 0.25, "no_fit": True, "gate": False}


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/smoke_app.py /path/to/moprecont-app")
    executable = Path(sys.argv[1]).resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "MOPRECONT", "SSL_CERT"))}      # as on a clean computer
    with tempfile.TemporaryDirectory(prefix="heatmind-lab-", ignore_cleanup_errors=True) as data:
        subprocess.run([str(executable), "--get-pages", "--data", data], env=env, check=True, timeout=120)
        print("[smoke] https works", flush=True)                  # the certificates of this computer are found
        app = subprocess.Popen([str(executable), "--no-browser", "--with-parent", "--data", data], env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            info = next((json.loads(line[6:]) for line in app.stdout if line.startswith("[app] ")), None)
            assert info and info["boptest"], f"the app did not start: {info}"
            base = info["url"][:-len("/app")]

            def call(path, body=None):
                data = None if body is None else json.dumps(body).encode()
                with urlopen(Request(base + path, data=data, headers={"Content-Type": "application/json"}), timeout=30) as r:
                    return r.read() if path.startswith("/app") else json.load(r)

            def until(what, look, seconds):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    result = look()
                    if result:
                        print(f"[smoke] {what}", flush=True)
                        return result
                    time.sleep(.5)
                raise AssertionError(f"not in time: {what}")

            assert b"HeatMind Lab" in call("/app") and b"__HEATMAMD_PAGES" in call("/app/heatmind-dashboard.js")
            call("/api/house/start", {"lang": "en", "speed": 3600})
            until("the simulated house runs", lambda: (call("/api/house").get("twin") or {}).get("with", {}).get("kwh"), 120)
            assert b"HUIZEN" in call("/app/houses")
            other = call("/api/houses")["standard"][-1]["house"]
            call("/api/houses/use", {"house": other})
            names = {r["name"] for r in other["rooms"]}
            until("and moves to another house", lambda: call("/api/house").get("born") == 2 and call("/api/house")["state"] == "running"
                  and {z["name"] for k in ("zones", "uncontrolled") for z in call("/local/house/mpc.json")[k]} == names, 120)
            call("/api/house/stop", {})
            assert b"poes" in call("/app/game")
            call("/api/game/start", {"mission": "1.1", "lang": "en"})
            until("a mission of the game is ready", lambda: call("/api/game/status").get("state") == "ready", 120)
            call("/api/game/set", {"values": {"night_to": 3}})
            call("/api/game/speed", {"x": 14400})
            assert until("and can be won", lambda: (s := call("/api/game/status")).get("state") == "done" and s, 180)["stars"] == 3
            call("/api/restart?days=0.25&step_s=3600&workers=2", {})
            report = until("a replay on two cores finishes", lambda: call("/api/status")["done"] and call("/api/status")["report"], 120)
            assert report["ok"] is True and report["house"]["name"] == other["name"], report
            assert b"BIEB" in call("/app/library")
            kept = until("and is in the library", lambda: [r for r in call("/api/library")["runs"] if r["kind"] == "replay"], 10)[0]
            assert kept["status"] == "complete" and kept["house"] == other["name"], kept
            call("/api/library/again", {"id": kept["id"], "name": "Better insulated", "changes": {"house": {"insulation": 4}}})
            again = until("runs again with a change", lambda: [r for r in call("/api/library")["runs"] if r["name"] == "Better insulated"], 120)[0]
            assert call(f"/api/library/compare?ids={kept['id']},{again['id']}")["unfair"][1] == ["plan", "insulation"]
            for days in (0.125, 0.25):
                call("/api/queue/add", {"kind": "replay", "query": f"days={days}&step_s=3600&workers=1", "name": "Waited"})
            until("two that waited start by themselves", lambda: len([r for r in call("/api/library")["runs"] if r["name"] == "Waited"]) == 2, 120)
            shared = call(f"/api/library/share?ids={kept['id']},{again['id']}")
            assert not [n for n in names if json.dumps(n) in json.dumps(shared)], names
            made = call("/api/library/import", shared)["ids"]
            assert [r["shared"] for r in call("/api/library")["runs"] if r["id"] in made] == [True, True]
            print("[smoke] a test is shared without names and opened again", flush=True)
            assert b"WATALS" in call("/app/whatif")
            shutil.copytree(ENGINE, os.path.join(data, "engines", "smoke", "moprecont"), ignore=shutil.ignore_patterns("__pycache__"))
            order = {"way": "free", "days": 0.25, "variants": [{"label": "Warmer", "change": {"wish_k": 1}}, {"label": "Other version", "change": {"engine": "smoke"}}]}
            group = call("/api/whatif/run", order)["group"]
            until("variants of a house are calculated, one with another version of the controller", lambda: not [j for j in call("/api/whatif")["queue"] if j["state"] in ("queued", "running")], 120)
            both = [r["what_if"] for r in call("/api/library")["runs"] if (r.get("what_if") or {}).get("group") == group]
            assert sorted(w["label"] for w in both) == ["", "Other version", "Warmer"], call("/api/whatif")["queue"]
            assert b"INSTEL" in call("/app/settings")
            assert call("/api/settings/ai", {"on": True})["ai"]["running"], call("/api/settings")
            ask = [{"method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "1"}}},
                   {"method": "tools/call", "params": {"name": "house_get", "arguments": {}}}]
            assistant = subprocess.run([str(executable), "--data", data, "--mcp"], env=env, capture_output=True, text=True, timeout=60,
                                       input="".join(json.dumps({"jsonrpc": "2.0", "id": i, **message}) + "\n" for i, message in enumerate(ask)))
            answers = {a["id"]: a for a in map(json.loads, assistant.stdout.splitlines())}
            assert answers[0]["result"]["serverInfo"]["title"] == "HeatMind Lab", (assistant.stdout, assistant.stderr)
            rooms = answers[1]["result"]["structuredContent"]["app"]["rooms"]
            assert len(rooms) == len(names) and rooms[0]["name"] == "Room 1" and call("/api/settings")["ai"]["last"]["who"] == "smoke", rooms
            print("[smoke] an AI program that starts the server itself sees the house, without names", flush=True)
            if sys.platform == "linux":
                job = call("/api/boptest/run", BUILDING)["job"]["job_id"]
                done = until("a BOPTEST building finishes", lambda: (j := call("/api/boptest/job?id=" + job)["job"])["status"] != "running" and j, 300)
                assert done["status"] == "complete", done
                assert next(r for r in call("/api/library")["runs"] if r["kind"] == "boptest")["metrics"]["mpc"]["energy"] is not None
                official = {"testcase": "bestest_hydronic", "scenario": "boptest_typical_heat_day_dynamic"}
                job = call("/api/boptest/run", official)["job"]["job_id"]
                until("an official test is busy", lambda: call("/api/boptest/progress").get("running"), 30)
                call("/api/boptest/stop", {})
                stopped = until("and stops on request", lambda: (j := call("/api/boptest/job?id=" + job)["job"])["status"] != "running" and j, 30)
                assert "was stopped" in stopped["error"], stopped
                told = until("which every page hears", lambda: [e for e in call("/api/activity")["ended"] if e["kind"] == "boptest"][1:], 10)[0]
                assert told["status"] == "stopped" and told["run"]["scenario"] == official["scenario"], told
                call("/api/boptest/run", official)
                until("another one is busy when the app closes", lambda: call("/api/boptest/progress").get("running"), 30)
        except BaseException:
            for log in sorted(Path(data).rglob("*.log")):
                print(f"--- {log.name}\n{log.read_text(errors='replace')[-3000:]}", flush=True)
            raise
        finally:
            app.stdin.close()
            code = app.wait(timeout=30)
        if sys.platform == "linux":
            time.sleep(1)
            left = [p.parent.name for p in Path("/proc").glob("[0-9]*/cmdline") if data.encode() in p.read_bytes()]
            assert not left, f"still running after the app closed: {left}"
    assert code == 0, f"exit code {code}"
    print(f"App smoke passed: {executable}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
