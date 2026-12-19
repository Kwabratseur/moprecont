"""Tests voor bench/replay_to_contract.py (contract-v1.1 adapter voor de replay live-feed,
zie bench/contract.md).

Draait op een kleine synthetische live-feed die de test zelf bouwt (incl. error/done-regels,
een extra measured-sleutel 'bathroom' en een None-meting) en daarnaast op een echte korte
replay (--days 3, ~1 minuut) die als subprocess draait.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import replay_to_contract as ad  # noqa: E402

STEP = 3600.0
T0 = 1767225600.0                      # START uit bench/replay.py (2026-01-01T00:00:00Z)
ZONES = ["Living room", "kitchen", "bedroom", "study"]
META_KEYS = {"contract_version", "case", "source", "step_s", "zones",
             "cost_basis", "thermal_trajectories"}


def _assert_meta(meta):
    assert set(meta) == META_KEYS
    assert meta["contract_version"] == "1.1"
    assert meta["cost_basis"] == "plan_horizon_kpi"
    assert meta["thermal_trajectories"] == "shared_measured"


GOALS = {"setpoints": {"Living room": 21.0, "kitchen": 21.0, "bedroom": 21.0, "study": 20.8},
         "presence": "home", "away_k": 2.0, "away_hours": 8, "preheat": False, "precool": False,
         "ev_target": 90, "ev_min": 35, "ev_ready": "07:30:00",
         "battery_mode": "bill", "battery_safety": 10, "hp_supply": 35}


def _rec(k, **over):
    """Eén live-feed rec zoals bench/replay.py die schrijft (alle velden die de adapter leest)."""
    r = {"k": k, "n": 99, "t": round(T0 + k * STEP), "step_s": STEP,
         "t_out": round(5.0 - 0.1 * k, 2), "price": round(0.30 - 0.01 * k, 4),
         "solar": round(100.0 * k, 0), "base": 400.0, "ev": 0.0,
         "measured": {"Living room": 21.0, "kitchen": 20.5, "bedroom": 20.8, "study": 20.2,
                      "bathroom": 20.2},                       # extra niet-geregelde ruimte
         "setpoints": {"Living room": 19.22, "kitchen": 19.22, "bedroom": 19.22, "study": 19.02},
         "sp_plan": [19.22, 19.22, 19.22, 19.02],
         "sup_plan": 35.0 + k, "P_plan": 50.0,
         "soc_pct": 55.0, "ev_w": 0.0, "hp_meas_w": 1276.0,
         "bat_p": -100.0 * k, "battery_w": 0, "grid_w": 1800.0 + k, "fuse_w": 17250.0,
         "cost_plan": round(4.4 + 5.5 * k, 2), "cost_base": round(4.98 + 6.0 * k, 2),
         "hp_el_w": 50.0, "cop_now": 3.64, "hp_th_w": 182.0,
         "hp_base_w": 60.0, "grid_base_w": 465.0 + k,
         "goals": GOALS}
    r.update(over)
    return r


def _write_feed(path, recs, with_error=True, with_done=True):
    lines = [json.dumps(r) for r in recs]
    if with_error:
        lines.insert(1, json.dumps({"k": 0, "n": 99, "t": round(T0), "error": "boom"}))
    if with_done:
        lines.append(json.dumps({"k": 99, "n": 99, "t": round(T0 + 99 * STEP),
                                 "done": True, "report": {"ok": True}}))
    path.write_text("\n".join(lines) + "\n")


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f.read().splitlines() if line.strip()]


# ---------- synthetische feed ----------

def test_synthetic_meta_en_stappen(tmp_path):
    src = tmp_path / "live.jsonl"
    _write_feed(src, [_rec(k) for k in range(4)])
    out = tmp_path / "out.jsonl"
    info = ad.convert(str(src), str(out), case="syn")
    lines = _read_jsonl(out)

    assert lines[0] == {"meta": {"contract_version": "1.1", "case": "syn", "source": "replay",
                                 "step_s": 3600, "zones": ZONES,
                                 "cost_basis": "plan_horizon_kpi",
                                 "thermal_trajectories": "shared_measured"}}
    assert set(lines[0]["meta"]) == META_KEYS
    assert info["n_steps"] == 4 and info["n_error"] == 1 and info["n_done"] == 1
    steps = lines[1:]
    assert [l["t"] for l in steps] == [0, 3600, 7200, 10800]   # eerste stap op t=0
    assert all("base" in l and "mpc" in l for l in steps)


def test_synthetic_veld_mapping(tmp_path):
    src = tmp_path / "live.jsonl"
    _write_feed(src, [_rec(k) for k in range(3)])
    out = tmp_path / "out.jsonl"
    ad.convert(str(src), str(out))
    steps = _read_jsonl(out)[1:]
    recs = [_rec(k) for k in range(3)]

    for l, r in zip(steps, recs):
        b, m = l["base"], l["mpc"]
        # T: measured gefilterd op de vier zones — 'bathroom' valt weg
        assert b["T"] == m["T"] == {z: r["measured"][z] for z in ZONES}
        assert "bathroom" not in m["T"]
        # P/q/sup-rolverdeling
        assert m["P"] == r["grid_w"] and b["P"] == r["grid_base_w"]
        assert m["q"] == r["hp_th_w"] and "q" not in b
        assert m["sup"] == r["sup_plan"] and "sup" not in b
        # sp uit setpoints (niet uit goals.setpoints)
        assert m["sp"] == b["sp"] == r["setpoints"]
        assert m["sp"] != r["goals"]["setpoints"]
        # price en cost_cum: pass-through van de al cumulatieve rec-velden
        assert m["price"] == b["price"] == r["price"]
        assert m["cost_cum"] == r["cost_plan"] and b["cost_cum"] == r["cost_base"]
        # stored_j nergens (geen eerlijke bron)
        assert "stored_j" not in m and "stored_j" not in b
        # optionele velden
        for s in (b, m):
            assert s["t_out"] == r["t_out"] and s["solar_w"] == r["solar"] and s["ev_w"] == r["ev_w"]
        assert b["hp_el_w"] == r["hp_base_w"] and m["hp_el_w"] == r["hp_el_w"]
        assert m["hp_meas_w"] == r["hp_meas_w"] and m["cop"] == r["cop_now"]
        assert m["soc_pct"] == r["soc_pct"] and m["bat_w"] == r["bat_p"]
        assert m["sp_plan"] == dict(zip(ZONES, r["sp_plan"]))
        assert m["goals"] == r["goals"]
        assert "soc_pct" not in b and "bat_w" not in b and "goals" not in b


def test_synthetic_cost_cum_monotoon_en_celsius(tmp_path):
    src = tmp_path / "live.jsonl"
    _write_feed(src, [_rec(k) for k in range(6)])
    out = tmp_path / "out.jsonl"
    ad.convert(str(src), str(out))
    steps = _read_jsonl(out)[1:]
    for key in ("base", "mpc"):
        cums = [l[key]["cost_cum"] for l in steps]
        assert all(b >= a for a, b in zip(cums, cums[1:]))       # niet-dalend
    for l in steps:
        for s in (l["base"], l["mpc"]):
            assert all(-50.0 < v < 60.0 for v in s["T"].values())
            assert all(-50.0 < v < 60.0 for v in s["sp"].values())
        assert 0.0 < l["mpc"]["sup"] < 100.0


def test_none_meting_en_bat_fallback(tmp_path):
    """None measured-waarden vallen weg uit T; bat_w valt terug op battery_w zonder bat_p."""
    src = tmp_path / "live.jsonl"
    recs = [_rec(0), _rec(1, measured={"Living room": 21.0, "kitchen": None, "bedroom": 20.8,
                                       "study": 20.2, "bathroom": 20.2}),
            _rec(2, bat_p=None, battery_w=1234.0)]
    _write_feed(src, recs)
    out = tmp_path / "out.jsonl"
    ad.convert(str(src), str(out))
    steps = _read_jsonl(out)[1:]
    assert steps[1]["mpc"]["T"] == {"Living room": 21.0, "bedroom": 20.8, "study": 20.2}
    assert "kitchen" not in steps[1]["mpc"]["T"]
    assert steps[2]["mpc"]["bat_w"] == 1234.0                    # fallback battery_w
    assert steps[0]["mpc"]["bat_w"] == 0.0                       # bat_p van rec 0 is -0.0 → 0.0


def test_t0_override(tmp_path):
    src = tmp_path / "live.jsonl"
    _write_feed(src, [_rec(k) for k in range(3)])
    out = tmp_path / "out.jsonl"
    ad.convert(str(src), str(out), t0=T0 - STEP)
    steps = _read_jsonl(out)[1:]
    assert [l["t"] for l in steps] == [3600, 7200, 10800]


def test_rapport_json_geeft_duidelijke_fout(tmp_path):
    src = tmp_path / "report.json"
    src.write_text(json.dumps({"days": 3.0, "cycles": 72, "cost_plan": 1.0, "ok": True}, indent=1))
    with pytest.raises(ValueError, match="live-feed"):
        ad.convert(str(src), str(tmp_path / "out.jsonl"))


def test_dubbele_timestamp_geeft_fout(tmp_path):
    src = tmp_path / "live.jsonl"
    _write_feed(src, [_rec(0), _rec(0)], with_error=False, with_done=False)
    with pytest.raises(ValueError, match="dubbele"):
        ad.convert(str(src), str(tmp_path / "out.jsonl"))


def test_onbekende_zone_of_sp_plan_lengte_geeft_fout(tmp_path):
    """Zones volgen de setpoints-sleutels van de eerste rec; een afwijkende latere rec is een fout."""
    src = tmp_path / "live.jsonl"
    _write_feed(src, [_rec(0), _rec(1, setpoints={**_rec(1)["setpoints"], "zolder": 18.0})],
                with_error=False, with_done=False)
    with pytest.raises(ValueError, match="onbekende zones"):
        ad.convert(str(src), str(tmp_path / "out.jsonl"))
    src2 = tmp_path / "live2.jsonl"
    _write_feed(src2, [_rec(0, sp_plan=[1.0, 2.0])], with_error=False, with_done=False)
    with pytest.raises(ValueError, match="sp_plan"):
        ad.convert(str(src2), str(tmp_path / "out2.jsonl"))


def test_cli(tmp_path):
    src = tmp_path / "live.jsonl"
    _write_feed(src, [_rec(k) for k in range(3)])
    out = tmp_path / "cli.jsonl"
    r = subprocess.run([sys.executable, "-m", "bench.replay_to_contract",
                        str(src), str(out), "--case", "cli_case"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = _read_jsonl(out)
    assert lines[0]["meta"]["case"] == "cli_case"
    assert lines[0]["meta"]["source"] == "replay"
    assert len(lines) == 4
    assert "3 stappen" in r.stdout


def test_thermal_mode_cannot_be_mixed_or_lack_realized_series(tmp_path):
    src = tmp_path / "mixed.jsonl"
    _write_feed(src, [_rec(0), _rec(1, thermal_mode="independent")], with_error=False, with_done=False)
    with pytest.raises(ValueError, match="gemengde|ontbrekende"):
        ad.convert(str(src), str(tmp_path / "mixed-out.jsonl"))
    src = tmp_path / "missing.jsonl"
    _write_feed(src, [_rec(0, thermal_mode="independent")], with_error=False, with_done=False)
    with pytest.raises(ValueError, match="complete realized"):
        ad.convert(str(src), str(tmp_path / "missing-out.jsonl"))


# ---------- echte korte replay ----------

@pytest.fixture(scope="module")
def echte_replay(tmp_path_factory):
    """Draai een echte 3-daagse replay met live-feed en converteer die eenmalig."""
    d = tmp_path_factory.mktemp("replay")
    live, rep, out = d / "live.jsonl", d / "report.json", d / "out.jsonl"
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-m", "bench.replay", "--days", "3", "--step-s", "3600",
                        "--live", str(live), "--out", str(rep)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    info = ad.convert(str(live), str(out), case="echte_3d")
    recs = [json.loads(l) for l in live.read_text().splitlines() if l.strip()]
    data = [x for x in recs if "t" in x and "error" not in x and not x.get("done")]
    return {"lines": _read_jsonl(out), "info": info, "recs": data,
            "report": json.loads(rep.read_text())}


def test_echte_replay_meta_en_tijdas(echte_replay):
    lines, info = echte_replay["lines"], echte_replay["info"]
    meta = lines[0]["meta"]
    _assert_meta(meta)
    assert meta["source"] == "replay" and meta["step_s"] == 3600
    assert meta["zones"] == ZONES                                # de vier geregelde zones
    steps = lines[1:]
    assert len(steps) == 72 == info["n_steps"]                   # 3 dagen × 24 uur
    assert [l["t"] for l in steps] == [k * 3600 for k in range(72)]
    assert all("base" in l and "mpc" in l for l in steps)


def test_echte_replay_mapping_klopt_met_feed(echte_replay):
    steps, recs = echte_replay["lines"][1:], echte_replay["recs"]
    assert len(steps) == len(recs)
    for l, r in zip(steps, recs):
        b, m = l["base"], l["mpc"]
        assert m["P"] == r["grid_w"] and b["P"] == r["grid_base_w"]
        assert m["cost_cum"] == r["cost_plan"] and b["cost_cum"] == r["cost_base"]
        assert m["price"] == b["price"] == r["price"]
        if r.get("hp_th_w") is not None:
            assert m["q"] == r["hp_th_w"]
        assert m["T"] == {z: r["measured"][z] for z in ZONES if r["measured"].get(z) is not None}
        assert "bathroom" not in m["T"]
        assert m["sp"] == {z: r["setpoints"][z] for z in ZONES if r["setpoints"].get(z) is not None}


def test_echte_replay_celsius_en_cost_cum_monotonie(echte_replay):
    steps = echte_replay["lines"][1:]
    for l in steps:
        for s in (l["base"], l["mpc"]):
            assert set(s["T"]) <= set(ZONES)
            assert all(-50.0 < v < 60.0 for v in s["T"].values())     # °C, geen Kelvin
            assert all(-50.0 < v < 60.0 for v in s["sp"].values())
        assert "stored_j" not in l["mpc"] and "stored_j" not in l["base"]
    for key in ("base", "mpc"):
        cums = [l[key]["cost_cum"] for l in steps]
        assert all(b >= a - 1e-9 for a, b in zip(cums, cums[1:]))     # niet-dalend
    # de laatste cost_cum is exact de eindstand uit het replay-rapport
    rep = echte_replay["report"]
    assert steps[-1]["mpc"]["cost_cum"] == pytest.approx(rep["cost_plan"], abs=1e-6)
    assert steps[-1]["base"]["cost_cum"] == pytest.approx(rep["cost_base"], abs=1e-6)


def test_echte_replay_batterij_en_ev_velden_aanwezig(echte_replay):
    steps = echte_replay["lines"][1:]
    for l in steps:
        m = l["mpc"]
        assert "soc_pct" in m and 0.0 <= m["soc_pct"] <= 100.0
        assert "bat_w" in m                                           # batterijvermogen (W)
        assert "ev_w" in m and m["ev_w"] >= 0.0                       # EV-laadvermogen (W)
        assert "solar_w" in m and "t_out" in m
        assert "goals" in m and m["goals"]["setpoints"]               # live goals per stap
        assert set(("presence", "ev_target", "ev_min", "ev_ready",
                    "battery_mode", "battery_safety", "hp_supply")) <= set(m["goals"])
    # de velden zijn echt gevuld (niet-vacuous): vaste seed → dag 0 heeft een EV-sessie (7200 W)
    assert any(l["mpc"]["ev_w"] > 0 for l in steps)
    assert all(isinstance(l["mpc"]["bat_w"], (int, float)) for l in steps)
    assert all("soc_pct" not in l["base"] for l in steps)


def test_meegeleverde_replay_voorbeeld_in_bench_out():
    """Het gecommitte replay-voorbeeld in bench/out/ voldoet aan het contract."""
    f = os.path.join(ROOT, "bench", "out", "replay_week.jsonl")
    if not os.path.exists(f):
        pytest.skip("bench/out/replay_week.jsonl nog niet gegenereerd")
    lines = _read_jsonl(f)
    meta = lines[0]["meta"]
    _assert_meta(meta)
    assert meta["source"] == "replay" and meta["zones"] == ZONES
    steps = lines[1:]
    ts = [l["t"] for l in steps]
    assert ts == sorted(ts) and len(set(ts)) == len(ts)
    assert all("base" in l and "mpc" in l for l in steps)
    for l in steps:
        assert "soc_pct" in l["mpc"] and "bat_w" in l["mpc"] and "ev_w" in l["mpc"]
