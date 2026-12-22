"""Adapter: run_boptest.py output-JSON -> unified visualisatie-contract v1.1 (JSONL).

Leest de output-JSON van ``python3 -m bench.run_boptest --out <file>`` (die o.a.
``"logs": {"baseline": log_base, "mpc": log_mpc}`` wegschrijft, bench/run_boptest.py:416) en
schrijft contract-v1.1 JSONL zoals vastgepind in bench/contract.md:

    regel 1:  {"meta": {"contract_version": "1.1", "case": ..., "source": "boptest",
                        "step_s": ..., "zones": [...], "cost_basis": "realized_electric",
                        "thermal_trajectories": "independent"}}
    regel n:  {"t": <seconden sinds start>, "base": <series>, "mpc": <series>}

Bron-logs per stap (bench/run_boptest.py:213-214 baseline, :280-282 mpc):

    baseline: {t, T[], P, q, t_set[], price}
    mpc:      {t, T[], P, sp[], sup, q, t_set[], price, stored_j?, term_eur?}

``stored_j``/``term_eur`` zitten in nieuwere runs van run_boptest; de adapter leest ze
optioneel (ontbrekende velden worden weggelaten, zoals het contract voorschrijft).

Keuzes (ook gedocumenteerd in bench/contract.md):

- **°C**: de bron-logs zijn al °C, want ``BoptestEnv._obs()`` trekt 273.15 af
  (bench/boptest_env.py:253,260,266-267). Defensive detectie: liggen alle zone-``T``-waarden
  boven ``KELVIN_MIN`` (200), dan wordt het log als Kelvin gelezen en worden ``T``, ``sp``/
  ``t_set`` en ``sup`` omgerekend met -273.15.
- **t**: seconden sinds eval-start = ``(start_day + ident_days) * 86400`` uit de JSON-meta
  (fallback: eerste timestamp minus ``step_s``). run_boptest logt de observatie *ná* elke stap
  (bench/boptest_env.py:230), dus de eerste sample staat op ``t = step_s``, niet op 0.
- **sp**: de toegepaste setpoint van die stap — bij mpc het veld ``sp`` (fallback ``t_set``),
  bij base ``t_set`` (de baseline-log heeft geen apart ``sp``-veld).
- **cost_cum**: zit niet in de bron-logs; de adapter cumuleert zelf
  ``sum(price * P * dt / 3.6e6)`` per series over de stappen (dt = echte stapduur tussen
  opeenvolgende samples). Dit is de elektrische kost over de gelogde ``P`` (= p_hp + p_pump);
  de env-KPI ``cost_eur`` telt bij gas/boiler-cases ook een thermische q-term mee
  (bench/boptest_env.py:278-285) en is dus niet 1-op-1 gelijk aan ``cost_cum``.
- **stored_j**: alleen voor mpc. **term_eur** wordt in contract v1.1 niet overgenomen.
- **zone-namen**: (1) expliciete ``zones``/``meta.zones`` in de JSON, (2) ``TESTCASES[testcase]``
  uit bench/boptest_env.py, met geregelde zones gevolgd door passieve ruimten,
  (3) fallback ``z0..zN``. ``T`` bevat alle gemeten zones; ``sp``/``t_set`` alleen de
  geregelde zones als prefix, omdat passieve ruimten geen eigen thermostat hebben.
- **tijdas**: unie van de timestamps van beide logs; heeft een log een tijdstip niet, dan wordt
  die series op die regel weggelaten.

CLI (vanuit de repo-root):

    python3 -m bench.boptest_to_contract <input.json> <output.jsonl> [--case naam]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

DAY_S = 86400.0
J_PER_KWH = 3.6e6        # 1 kWh = 3.6e6 J
KELVIN_MIN = 200.0       # zone-T in K ligt altijd > 273; in °C ruim daaronder

# Afronding per veld bij het schrijven (contract v1.1 legt geen precisie vast; dit is de
# adapter-keuze, gedocumenteerd in bench/contract.md).
ROUND = {"t": 3, "T": 3, "sp": 3, "sup": 3, "P": 3, "q": 3,
         "price": 6, "stored_j": 1, "cost_cum": 6}

_TESTCASE_ZONES: dict | None = None


def _testcase_zones() -> dict:
    """{testcase: measured zone names} uit bench/boptest_env.TESTCASES.

    Geregelde zones staan eerst; passieve ruimten (met temperatuur maar zonder
    eigen thermostat) staan erachter, in dezelfde volgorde als ``temp``/``qrad``.
    """
    global _TESTCASE_ZONES
    if _TESTCASE_ZONES is None:
        try:
            from bench.boptest_env import TESTCASES
            _TESTCASE_ZONES = {
                k: list(v.get("zones") or []) + [p["id"] for p in v.get("passive") or []]
                for k, v in TESTCASES.items()
            }
        except Exception:
            _TESTCASE_ZONES = {}
    return _TESTCASE_ZONES


def _round(v, field):
    if v is None:
        return None
    v = round(float(v), ROUND[field])
    if v == 0:
        v = 0.0                       # weg met -0.0 in de JSON
    if field == "t" and float(v).is_integer():
        return int(v)
    return v


def _to_c(v, kelvin):
    return float(v) - 273.15 if kelvin else float(v)


def _zone_names(data, n_zones):
    """Zone-namen: expliciete JSON-meta > TESTCASES[testcase] > fallback z0..zN."""
    for cand in (data.get("zones"), (data.get("meta") or {}).get("zones")):
        if (isinstance(cand, list) and len(cand) == n_zones
                and all(isinstance(z, str) for z in cand)):
            return list(cand)
    spec = _testcase_zones().get(data.get("testcase"))
    if spec and len(spec) == n_zones:
        return list(spec)
    return [f"z{i}" for i in range(n_zones)]


def _detect_kelvin(logs):
    """True als alle zone-T-waarden in Kelvin lijken (defensief; bron is normaal al °C)."""
    vals = [float(v) for log in logs for rec in log for v in (rec.get("T") or [])]
    return bool(vals) and all(v > KELVIN_MIN for v in vals)


def _validate(logs):
    """Valideer timestamps en array-vormen.

    ``T`` bevat alle gemeten zones, inclusief passieve ruimten. ``sp`` en
    ``t_set`` bevatten alleen de geregelde zones en zijn dus een prefix van
    ``T``. De twee setpointvelden moeten onderling dezelfde lengte hebben.
    """
    n_zones = None
    control_n = None
    for name, log in logs.items():
        seen = set()
        for rec in log:
            if "t" not in rec:
                raise ValueError(f"logs.{name}: record zonder 't': {rec!r}")
            t = float(rec["t"])
            if t in seen:
                raise ValueError(f"logs.{name}: dubbele timestamp {t}")
            seen.add(t)
            for field in ("T", "sp", "t_set"):
                vals = rec.get(field)
                if vals is None:
                    continue
                n = len(vals)
                if field == "T":
                    if n_zones is None:
                        n_zones = n
                    elif n != n_zones:
                        raise ValueError(
                            f"logs.{name}: veld {field!r} heeft {n} waarden, "
                            f"verwacht {n_zones} (t={t})")
                else:
                    if control_n is None:
                        control_n = n
                    elif n != control_n:
                        raise ValueError(
                            f"logs.{name}: veld {field!r} heeft {n} waarden, "
                            f"verwacht {control_n} (t={t})")
    if n_zones is None:
        n_zones = control_n or 0
    elif control_n is not None and control_n > n_zones:
        raise ValueError(
            f"logs: setpointvelden hebben {control_n} waarden, "
            f"maar T heeft slechts {n_zones} zones")
    return n_zones


def _build_series(log, zones, kelvin, kind, t_start):
    """Log -> lijst van (t_abs, series-dict); cost_cum wordt in tijdvolgorde gecumuleerd."""
    out = []
    cum = 0.0
    has_cost = any(rec.get("price") is not None and rec.get("P") is not None for rec in log)
    prev_t = t_start
    for rec in sorted(log, key=lambda r: float(r["t"])):
        t = float(rec["t"])
        dt = t - prev_t                     # echte stapduur; eerste stap: t - t_start
        prev_t = t
        price, P = rec.get("price"), rec.get("P")
        if has_cost and price is not None and P is not None:
            cum += float(price) * float(P) * dt / J_PER_KWH
        s = {}
        if rec.get("T") is not None:
            s["T"] = {z: _round(_to_c(v, kelvin), "T") for z, v in zip(zones, rec["T"])}
        if P is not None:
            s["P"] = _round(P, "P")
        if rec.get("q") is not None:
            s["q"] = _round(rec["q"], "q")
        sp = rec.get("sp") if kind == "mpc" else None
        if sp is None:
            sp = rec.get("t_set")
        if sp is not None:
            s["sp"] = {z: _round(_to_c(v, kelvin), "sp") for z, v in zip(zones, sp)}
        if rec.get("sup") is not None:
            s["sup"] = _round(_to_c(rec["sup"], kelvin), "sup")
        if price is not None:
            s["price"] = _round(price, "price")
        if kind == "mpc" and rec.get("stored_j") is not None:
            s["stored_j"] = _round(rec["stored_j"], "stored_j")
        if has_cost:
            s["cost_cum"] = _round(cum, "cost_cum")
        out.append((t, s))
    return out


def convert(input_path, output_path, case=None):
    """Converteer een run_boptest output-JSON naar contract-v1.1 JSONL; geeft een samenvatting."""
    with open(input_path) as f:
        data = json.load(f)
    logs = data.get("logs") or {}
    base_log = logs.get("baseline") or []
    mpc_log = logs.get("mpc") or []
    if not base_log and not mpc_log:
        raise ValueError(f"{input_path}: geen logs.baseline/logs.mpc gevonden")

    step_s = float(data.get("step_s") or 3600.0)
    if data.get("start_day") is not None and data.get("ident_days") is not None:
        t_start = (float(data["start_day"]) + float(data["ident_days"])) * DAY_S
    else:
        t_start = min(float(r["t"]) for r in base_log + mpc_log) - step_s

    all_logs = [base_log, mpc_log]
    kelvin = _detect_kelvin(all_logs)
    n_zones = _validate({"baseline": base_log, "mpc": mpc_log})
    zones = _zone_names(data, n_zones)

    base_series = dict(_build_series(base_log, zones, kelvin, "base", t_start))
    mpc_series = dict(_build_series(mpc_log, zones, kelvin, "mpc", t_start))

    case_name = case or data.get("testcase") or os.path.splitext(os.path.basename(input_path))[0]
    meta = {"meta": {"contract_version": "1.1", "case": case_name, "source": "boptest",
                     "step_s": int(step_s) if float(step_s).is_integer() else step_s,
                     "zones": zones, "cost_basis": "realized_electric",
                     "thermal_trajectories": "independent"}}

    lines = [meta]
    for t in sorted(set(base_series) | set(mpc_series)):      # één tijdas: unie van timestamps
        line = {"t": _round(t - t_start, "t")}
        if t in base_series:
            line["base"] = base_series[t]
        if t in mpc_series:
            line["mpc"] = mpc_series[t]
        lines.append(line)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")

    return {"case": case_name, "zones": zones, "step_s": meta["meta"]["step_s"],
            "n_steps": len(lines) - 1, "kelvin": kelvin,
            "t_first": lines[1]["t"] if len(lines) > 1 else None,
            "t_last": lines[-1]["t"] if len(lines) > 1 else None}


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python3 -m bench.boptest_to_contract",
        description="Converteer een run_boptest.py output-JSON naar contract-v1.1 JSONL "
                    "(zie bench/contract.md).")
    ap.add_argument("input", help="run_boptest output-JSON (met logs.baseline/logs.mpc)")
    ap.add_argument("output", help="doel-JSONL in contract v1.1")
    ap.add_argument("--case", default=None,
                    help="case-naam in de meta-regel (default: 'testcase' uit de JSON)")
    args = ap.parse_args(argv)
    info = convert(args.input, args.output, case=args.case)
    print(f"{args.output}: {info['n_steps']} stappen, case={info['case']!r}, "
          f"step_s={info['step_s']}, zones={info['zones']}"
          + (" (Kelvin -> °C omgerekend)" if info["kelvin"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
