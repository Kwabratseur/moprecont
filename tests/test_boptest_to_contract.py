"""Tests voor bench/boptest_to_contract.py (contract-v1.1 adapter, zie bench/contract.md).

Draait op de echte /tmp/c0_*.json matrix-runs als die bestaan (anders overgeslagen) en
daarnaast op een kleine synthetische run_boptest-achtige input-JSON die de test zelf bouwt.
"""
import glob
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from bench import boptest_to_contract as ad  # noqa: E402

try:
    from bench.boptest_env import TESTCASES  # noqa: E402
except Exception:
    TESTCASES = {}

DAY = 86400.0
STEP = 3600.0
REAL_RUNS = sorted(glob.glob("/tmp/c0_*.json"))
OUT_DIR = os.path.join(ROOT, "bench", "out")
META_KEYS = {"contract_version", "case", "source", "step_s", "zones",
             "cost_basis", "thermal_trajectories"}


def _assert_meta(meta):
    assert set(meta) == META_KEYS
    assert meta["contract_version"] == "1.1"
    assert meta["cost_basis"] == "realized_electric"
    assert meta["thermal_trajectories"] == "independent"


def _synthetic(path, kelvin=False, with_mpc=True):
    """Kleine run_boptest-achtige input: 2 zones, 4 stappen van 3600 s, log ná elke stap."""
    off = 273.15 if kelvin else 0.0
    start_eval = (10.0 + 1.0) * DAY                     # start_day 10, ident_days 1
    ts = [start_eval + STEP * (i + 1) for i in range(4)]
    base = [{"t": t, "T": [20.0 + i + off, 19.0 + i + off], "P": 100.0 * (i + 1),
             "q": 500.0, "t_set": [21.0 + off, 21.0 + off], "price": 0.25}
            for i, t in enumerate(ts)]
    mpc = [{"t": t, "T": [20.5 + i + off, 19.5 + i + off], "P": 50.0 * (i + 1),
            "sp": [22.0 + off, 22.0 + off], "sup": 35.0 + off, "q": 400.0,
            "t_set": [21.0 + off, 21.0 + off], "price": 0.25,
            "stored_j": 1.0e6 * i, "term_eur": 0.01 * i}
           for i, t in enumerate(ts)]
    doc = {"testcase": "twozone_apartment_hydronic", "start_day": 10.0, "ident_days": 1.0,
           "eval_days": 4 * STEP / DAY, "step_s": STEP,
           "logs": {"baseline": base, "mpc": mpc if with_mpc else []}}
    path.write_text(json.dumps(doc))
    return doc


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f.read().splitlines() if line.strip()]


def test_synthetic_meta_and_steps(tmp_path):
    src = tmp_path / "in.json"
    _synthetic(src)
    out = tmp_path / "out.jsonl"
    info = ad.convert(str(src), str(out))
    lines = _read_jsonl(out)

    assert lines[0] == {"meta": {"contract_version": "1.1",
                                 "case": "twozone_apartment_hydronic", "source": "boptest",
                                 "step_s": 3600, "zones": ["dayZon", "nigZon"],
                                 "cost_basis": "realized_electric",
                                 "thermal_trajectories": "independent"}}
    assert set(lines[0]["meta"]) == META_KEYS
    assert info["n_steps"] == 4
    steps = lines[1:]
    assert [l["t"] for l in steps] == [3600, 7200, 10800, 14400]  # eerste sample op t=step_s
    assert all("base" in l and "mpc" in l for l in steps)


def test_synthetic_series_mapping(tmp_path):
    src = tmp_path / "in.json"
    _synthetic(src)
    out = tmp_path / "out.jsonl"
    ad.convert(str(src), str(out))
    steps = _read_jsonl(out)[1:]

    b0, m0 = steps[0]["base"], steps[0]["mpc"]
    # base: T/P/q/sp/price/cost_cum; geen sup, geen stored_j
    assert b0["T"] == {"dayZon": 20.0, "nigZon": 19.0}          # °C, per zone-naam
    assert b0["sp"] == {"dayZon": 21.0, "nigZon": 21.0}          # uit t_set
    assert b0["P"] == 100.0 and b0["q"] == 500.0 and b0["price"] == 0.25
    assert "sup" not in b0 and "stored_j" not in b0
    # mpc: sp uit het veld 'sp' (niet t_set), plus sup en stored_j
    assert m0["T"] == {"dayZon": 20.5, "nigZon": 19.5}
    assert m0["sp"] == {"dayZon": 22.0, "nigZon": 22.0}
    assert m0["sup"] == 35.0 and m0["stored_j"] == 0.0
    assert m0["P"] == 50.0 and m0["q"] == 400.0 and m0["price"] == 0.25
    assert "term_eur" not in m0                                   # niet in contract v1.1
    # temperaturen blijven in °C over alle stappen
    for l in steps:
        for s in (l["base"], l["mpc"]):
            assert all(-50.0 < v < 60.0 for v in s["T"].values())
            assert all(-50.0 < v < 60.0 for v in s["sp"].values())


def test_passive_zone_temperature_without_setpoint(tmp_path):
    """Multizone logs six measured zones but only five controlled setpoints."""
    src = tmp_path / "passive.json"
    t0 = (350.0 + 2.5) * DAY
    base = [{
        "t": t0 + STEP, "T": [19.0, 20.0, 21.0, 22.0, 23.0, 24.0],
        "P": 100.0, "q": 500.0, "t_set": [16.0] * 5, "price": 0.25,
    }]
    mpc = [{
        "t": t0 + STEP, "T": [19.5, 20.5, 21.5, 22.5, 23.5, 24.5],
        "P": 50.0, "q": 400.0, "sp": [17.0] * 5, "t_set": [16.0] * 5,
        "sup": 40.0, "price": 0.25,
    }]
    src.write_text(json.dumps({
        "testcase": "multizone_residential_hydronic", "start_day": 350.0,
        "ident_days": 2.5, "eval_days": 1.0, "step_s": STEP,
        "logs": {"baseline": base, "mpc": mpc},
    }))
    out = tmp_path / "passive.jsonl"
    ad.convert(str(src), str(out))
    lines = _read_jsonl(out)
    meta = lines[0]["meta"]
    assert meta["zones"] == ["bth", "liv", "ro1", "ro2", "ro3", "hal"]
    b, m = lines[1]["base"], lines[1]["mpc"]
    assert b["T"]["hal"] == 24.0 and m["T"]["hal"] == 24.5
    assert set(b["sp"]) == set(meta["zones"][:5])
    assert set(m["sp"]) == set(meta["zones"][:5])
    assert "hal" not in b["sp"] and "hal" not in m["sp"]
    assert b["sp"]["bth"] == 16.0 and m["sp"]["ro3"] == 17.0


def test_inconsistent_controlled_setpoint_lengths_still_fail():
    with pytest.raises(ValueError, match="t_set"):
        ad._validate({"baseline": [
            {"t": 1, "T": [20.0, 21.0, 22.0], "t_set": [16.0, 16.0]},
            {"t": 2, "T": [20.0, 21.0, 22.0], "t_set": [16.0]},
        ]})


def test_synthetic_cost_cum(tmp_path):
    src = tmp_path / "in.json"
    _synthetic(src)
    out = tmp_path / "out.jsonl"
    ad.convert(str(src), str(out))
    steps = _read_jsonl(out)[1:]

    base_cum = [l["base"]["cost_cum"] for l in steps]
    mpc_cum = [l["mpc"]["cost_cum"] for l in steps]
    # inc = price * P * dt / 3.6e6 = 0.25 * 100*(i+1) * 3600 / 3.6e6 = 0.025*(i+1)
    assert base_cum == pytest.approx([0.025, 0.075, 0.15, 0.25], abs=1e-9)
    assert mpc_cum == pytest.approx([0.0125, 0.0375, 0.075, 0.125], abs=1e-9)
    assert all(b > a for a, b in zip(base_cum, base_cum[1:]))     # strikt stijgend (P>0)
    assert all(b > a for a, b in zip(mpc_cum, mpc_cum[1:]))


def test_kelvin_wordt_omgerekend(tmp_path):
    """Defensieve K->°C: een Kelvin-log levert exact dezelfde output als de °C-variant."""
    src_c, src_k = tmp_path / "c.json", tmp_path / "k.json"
    _synthetic(src_c, kelvin=False)
    _synthetic(src_k, kelvin=True)
    out_c, out_k = tmp_path / "c.jsonl", tmp_path / "k.jsonl"
    ad.convert(str(src_c), str(out_c))
    info = ad.convert(str(src_k), str(out_k))
    assert info["kelvin"] is True
    assert _read_jsonl(out_k) == _read_jsonl(out_c)


def test_case_override_en_ontbrekende_mpc(tmp_path):
    src = tmp_path / "in.json"
    _synthetic(src, with_mpc=False)
    out = tmp_path / "out.jsonl"
    ad.convert(str(src), str(out), case="mijn_case")
    lines = _read_jsonl(out)
    assert lines[0]["meta"]["case"] == "mijn_case"
    assert len(lines) == 5
    assert all("base" in l and "mpc" not in l for l in lines[1:])   # weglaten mag


def test_cli(tmp_path):
    src = tmp_path / "in.json"
    _synthetic(src)
    out = tmp_path / "cli.jsonl"
    r = subprocess.run([sys.executable, "-m", "bench.boptest_to_contract",
                        str(src), str(out), "--case", "cli_case"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = _read_jsonl(out)
    assert lines[0]["meta"]["case"] == "cli_case"
    assert lines[0]["meta"]["source"] == "boptest"
    assert len(lines) == 5
    assert "4 stappen" in r.stdout


def test_zonder_logs_geeft_fout(tmp_path):
    src = tmp_path / "in.json"
    src.write_text(json.dumps({"testcase": "x", "logs": {}}))
    with pytest.raises(ValueError):
        ad.convert(str(src), str(tmp_path / "out.jsonl"))


@pytest.mark.skipif(not REAL_RUNS, reason="geen /tmp/c0_*.json matrix-runs aanwezig")
@pytest.mark.parametrize("src", REAL_RUNS, ids=[os.path.basename(p) for p in REAL_RUNS])
def test_echte_matrix_run(tmp_path, src):
    data = json.loads(open(src).read())
    out = tmp_path / "out.jsonl"
    ad.convert(src, str(out))
    lines = _read_jsonl(out)
    meta, steps = lines[0]["meta"], lines[1:]

    # meta-regel exact volgens contract
    _assert_meta(meta)
    assert meta["source"] == "boptest"
    assert meta["case"] == data["testcase"]
    assert meta["step_s"] == data["step_s"]
    n_zones = len(data["logs"]["baseline"][0]["T"])
    assert len(meta["zones"]) == n_zones and all(isinstance(z, str) for z in meta["zones"])
    if data["testcase"] in TESTCASES:
        spec = TESTCASES[data["testcase"]]
        expected_zones = list(spec["zones"]) + [p["id"] for p in spec.get("passive", [])]
        assert meta["zones"] == expected_zones

    # aantal stappen en één gedeelde tijdas
    base_log, mpc_log = data["logs"]["baseline"], data["logs"]["mpc"]
    t_start = (data["start_day"] + data["ident_days"]) * DAY
    expected_t = sorted({r["t"] - t_start for r in base_log + mpc_log})
    assert [l["t"] for l in steps] == expected_t
    assert len(steps) == len(base_log) == len(mpc_log)
    assert steps[0]["t"] == data["step_s"]                       # eerste sample op t=step_s
    assert all("base" in l and "mpc" in l for l in steps)         # beide series aanwezig

    # temperaturen in °C, setpoints en aanvoer ook
    for l in steps:
        for s in (l["base"], l["mpc"]):
            assert set(s["T"]) == set(meta["zones"])
            assert all(-50.0 < v < 60.0 for v in s["T"].values())
            assert all(-50.0 < v < 60.0 for v in s["sp"].values())
        assert -50.0 < l["mpc"]["sup"] < 100.0
        assert "sup" not in l["base"] and "stored_j" not in l["base"]
        assert "stored_j" in l["mpc"]                             # deze runs loggen stored_j

    # sp-mapping: base uit t_set, mpc uit sp
    for l, rb, rm in zip(steps, base_log, mpc_log):
        assert l["base"]["sp"] == {z: round(v, 3) for z, v in zip(meta["zones"], rb["t_set"])}
        assert l["mpc"]["sp"] == {z: round(v, 3) for z, v in zip(meta["zones"], rm["sp"])}

    # cost_cum: monotoon (niet-dalend) en exact de cumulatie van price*P*dt/3.6e6
    for key, log in (("base", base_log), ("mpc", mpc_log)):
        cums = [l[key]["cost_cum"] for l in steps]
        diffs = [b - a for a, b in zip(cums, cums[1:])]
        assert all(d >= -1e-9 for d in diffs)                     # monotoon niet-dalend
        cum, prev = 0.0, t_start
        incs = []
        for r in log:
            inc = r["price"] * r["P"] * (r["t"] - prev) / 3.6e6
            prev = r["t"]
            cum += inc
            incs.append(inc)
        for i, d in enumerate(diffs):          # diffs[i] = cums[i+1]-cums[i] hoort bij incs[i+1]
            if incs[i + 1] > 1e-4:
                assert d > 0                                      # stijgend bij positieve prijs*P
        assert cums[-1] == pytest.approx(cum, abs=1e-6)


def test_meegeleverde_voorbeelden_in_bench_out():
    """De gecommitte voorbeeld-JSONL in bench/out/ voldoen aan het contract."""
    files = sorted(glob.glob(os.path.join(OUT_DIR, "*.jsonl")))
    if not files:
        pytest.skip("geen gecommitte voorbeeld-JSONL in bench/out/")
    checked = 0
    for f in files:
        lines = _read_jsonl(f)
        if not lines or "meta" not in lines[0]:
            continue        # ruwe live-feed of worker-fragment (geen contract v1.1): niet valideren
        checked += 1
        meta = lines[0]["meta"]
        _assert_meta(meta)
        assert meta["source"] in {"boptest", "replay"} and meta["zones"]   # twee adapters (incr. 1 + 2a)
        ts = [l["t"] for l in lines[1:]]
        assert ts == sorted(ts) and len(set(ts)) == len(ts)
        assert all("base" in l or "mpc" in l for l in lines[1:])
    assert checked >= 1, "geen contract-v1.1 voorbeeldbestanden gevonden"
