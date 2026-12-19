"""Adapter: bench/replay.py live-feed (JSONL) -> unified visualisatie-contract v1.1 (JSONL).

Leest de live-feed van ``python3 -m bench.replay --days N --step-s S --live <feed.jsonl>
--out <rapport.json>`` (één ``rec``-regel per cyclus, bench/replay.py:526-605) en schrijft
contract-v1.1 JSONL zoals vastgepind in bench/contract.md:

    regel 1:  {"meta": {"contract_version": "1.1", "case": ..., "source": "replay",
                        "step_s": ..., "zones": [...], "cost_basis": "plan_horizon_kpi",
                        "thermal_trajectories": "shared_measured"}}
    regel n:  {"t": <seconden sinds start>, "base": <series>, "mpc": <series>}

Default replay gebruikt bovenstaande meta. `--thermal` zet `realized_electric`/`independent` en leest
de afzonderlijke realized.base/realized.mpc-series; zie bench/contract.md.

De --out van replay.py is alleen een samenvattend rapport (geen per-stap series); de
live-feed is de series-bron. Error-regels (``{"error": ...}``) en de afsluitende
``{"done": true, "report": ...}``-regel worden overgeslagen (en geteld in de samenvatting).

Veld-mapping (geverifieerd tegen de echte rec-velden; afwijkingen gedocumenteerd in
bench/contract.md):

- **zones**: de sleutels van ``setpoints`` — de geregelde zones
  (``Living room``, ``kitchen``, ``bedroom``, ``study``). ``measured`` bevat daarnaast ook
  niet-geregelde ruimten (``bathroom``); die vallen buiten de zone-lijst en worden uit ``T``
  gefilterd. ``sp_plan`` is een positionele lijst in dezelfde zone-volgorde.
- **t**: ``rec.t - t0``; standaard is ``t0`` de t van de eerste data-regel (bij een volledige
  replay is dat START = 2026-01-01T00:00:00Z, dus t = 0, 3600, ...). De rec beschrijft het
  tijdstip waarop de cyclus start, dus de eerste stap staat op t=0 (bij BOPTEST staat de
  eerste sample op t=step_s, omdat die ná de stap gelogd wordt).
- **mpc** (de MPC-gestuurde run): ``T`` ← ``measured``, ``P`` ← ``grid_w`` (netto net-import
  W van de synthetische plant), ``q`` ← ``hp_th_w`` (thermisch W volgens het plan: P×cop),
  ``sp`` ← ``setpoints``, ``sup`` ← ``sup_plan``, ``price`` ← ``price``,
  ``cost_cum`` ← ``cost_plan``.
- **base** (de baseline-tegenfactual van de optimizer): ``T`` ← ``measured`` (de replay kent
  één gemeten werkelijkheid — fixed readings — dus base en mpc delen T en sp; het verschil
  zit in P/q/sup/cost_cum), ``P`` ← ``grid_base_w``, ``sp`` ← ``setpoints``,
  ``price`` ← ``price``, ``cost_cum`` ← ``cost_base``. ``q`` en ``sup`` hebben geen eerlijke
  baseline-bron en worden weggelaten.
- **cost_cum**: de rec bevat ``cost_plan``/``cost_base`` al cumulatief (de som van de
  per-cyclus KPI-energietermen ``kpi.cost_plan``/``kpi.cost_base`` = de energieterm EUR van
  het optimizer-plan resp. de baseline-simulatie over de planhorizon, zoals replay.py die
  zelf accumuleert en rapporteert). De adapter cumuleert dus niets zelf, maar geeft door.
  Het is een plan-vs-baseline KPI, geen gerealiseerde energierekening (niet 1-op-1
  price×P×dt zoals bij de BOPTEST-adapter).
- **stored_j**: overal weggelaten — de feed heeft geen eerlijke bron voor opgeslagen
  thermische energie (``soc_pct`` is de elektrische batterij-SoC, geen warmte).
- **Optionele velden** (nieuwer in contract.md, sectie "Optionele velden"): in beide series
  ``t_out`` (°C), ``solar_w`` (W), ``ev_w`` (W); in base daarnaast ``hp_el_w`` ← ``hp_base_w``;
  in mpc daarnaast ``hp_el_w`` ← ``hp_el_w``, ``hp_meas_w`` (W, gemeten), ``cop`` ← ``cop_now``,
  ``soc_pct`` (%, batterij-SoC), ``bat_w`` ← ``bat_p`` (W, positief = laden; fallback
  ``battery_w`` als ``bat_p`` ontbreekt), ``sp_plan`` ({zone: °C} uit de positionele lijst) en
  ``goals`` (de actieve goals van die cyclus, zie "Live goals" in contract.md).

CLI (vanuit de repo-root, met PYTHONPATH=src voor de replay zelf):

    python3 -m bench.replay --days 7 --step-s 3600 --live /tmp/live.jsonl --out /tmp/rep.json
    python3 -m bench.replay_to_contract /tmp/live.jsonl bench/out/replay_week.jsonl [--case naam] [--t0 epoch]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Afronding per veld bij het schrijven (contract v1.1 legt geen precisie vast; dit is de
# adapter-keuze, gedocumenteerd in bench/contract.md). Kernvelden volgen de BOPTEST-adapter.
ROUND = {"t": 3, "T": 3, "sp": 3, "sup": 3, "P": 3, "q": 3, "price": 6, "cost_cum": 6,
         "t_out": 2, "solar_w": 1, "ev_w": 1, "hp_el_w": 1, "hp_meas_w": 1, "cop": 3,
         "soc_pct": 2, "bat_w": 1, "sp_plan": 3, "energy_kwh_cum": 6, "hp_kwh_cum": 6,
         "under_kh_cum": 6, "over_kh_cum": 6}


def _round(v, field):
    if v is None:
        return None
    v = round(float(v), ROUND[field])
    if v == 0:
        v = 0.0                       # weg met -0.0 in de JSON
    if field == "t" and float(v).is_integer():
        return int(v)
    return v


def _zone_dict(d, zones, field):
    """Filter een {naam: waarde}-dict op de canonieke zones; None-waarden vallen weg."""
    if not isinstance(d, dict):
        return None
    out = {z: _round(d[z], field) for z in zones if d.get(z) is not None}
    return out or None


def _load_recs(path):
    """Lees de live-feed; geef (data-recs, n_error, n_done). Elke regel moet JSON zijn."""
    recs, n_error, n_done = [], 0, 0
    with open(path) as f:
        raw = f.read()
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            # Hele bestand is misschien één JSON-document (het --out rapport): duidelijke fout.
            try:
                doc = json.loads(raw)
            except json.JSONDecodeError:
                doc = None
            if isinstance(doc, dict) and ("cycles" in doc or "report" in doc or "days" in doc):
                raise ValueError(
                    f"{path}: dit is een replay-rapport (--out), geen live-feed met series; "
                    f"gebruik het bestand dat je met --live hebt laten schrijven")
            raise ValueError(f"{path}: ongeldige JSON-regel: {ln[:120]!r}")
        if not isinstance(r, dict):
            raise ValueError(f"{path}: regel is geen JSON-object: {ln[:120]!r}")
        if r.get("done"):
            n_done += 1
            continue
        if "error" in r:
            n_error += 1
            continue
        if "t" not in r:
            raise ValueError(f"{path}: data-regel zonder 't': {ln[:120]!r}")
        recs.append(r)
    if not recs:
        raise ValueError(f"{path}: geen data-regels gevonden (alleen error/done-regels?)")
    return recs, n_error, n_done


def _zones_of(recs):
    """Canonieke zones = sleutels van 'setpoints' (de geregelde zones), in volgorder van
    eerste voorkomen; fallback: sleutels van 'measured'."""
    zones = []
    for r in recs:
        sp = r.get("setpoints")
        if isinstance(sp, dict) and sp:
            for z in sp:
                if z not in zones:
                    zones.append(z)
            if zones:
                break
    if not zones:
        for r in recs:
            m = r.get("measured")
            if isinstance(m, dict) and m:
                zones = list(m)
                break
    if not zones:
        raise ValueError("geen setpoints/measured gevonden; kan de zones niet bepalen")
    return zones


def _build_realized_series(rec, zones, kind):
    r = rec["realized"][kind]
    s = {
        "T": _zone_dict(r.get("T"), zones, "T"),
        "P": _round(r["P"], "P"),
        "q": _round(r["q"], "q"),
        "sp": _zone_dict(r.get("sp"), zones, "sp"),
        "sup": _round(r["sup"], "sup"),
        "price": _round(rec["price"], "price"),
        "cost_cum": _round(r["cost_cum"], "cost_cum"),
        "hp_el_w": _round(r["hp_el_w"], "hp_el_w"),
        "energy_kwh_cum": _round(r["energy_kwh_cum"], "energy_kwh_cum"),
        "hp_kwh_cum": _round(r["hp_kwh_cum"], "hp_kwh_cum"),
        "under_kh_cum": _round(r["under_kh_cum"], "under_kh_cum"),
        "over_kh_cum": _round(r["over_kh_cum"], "over_kh_cum"),
    }
    s = {key: value for key, value in s.items() if value is not None}
    for source, field, rounding in (("t_out", "t_out", "t_out"), ("solar", "solar_w", "solar_w"),
                                    ("ev_w", "ev_w", "ev_w")):
        if rec.get(source) is not None:
            s[field] = _round(rec[source], rounding)
    if kind == "mpc":
        if rec.get("hp_meas_w") is not None:
            s["hp_meas_w"] = _round(rec["hp_meas_w"], "hp_meas_w")
        if r.get("cop") is not None:
            s["cop"] = _round(r["cop"], "cop")
        if rec.get("soc_pct") is not None:
            s["soc_pct"] = _round(rec["soc_pct"], "soc_pct")
        bat = rec.get("bat_p") if rec.get("bat_p") is not None else rec.get("battery_w")
        if bat is not None:
            s["bat_w"] = _round(bat, "bat_w")
        sp_plan = rec.get("sp_plan")
        if isinstance(sp_plan, list) and len(sp_plan) == len(zones):
            planned = {z: _round(v, "sp_plan") for z, v in zip(zones, sp_plan) if v is not None}
            if planned:
                s["sp_plan"] = planned
        if isinstance(rec.get("goals"), dict) and rec["goals"]:
            s["goals"] = rec["goals"]
    return s


def _build_series(rec, zones, kind, independent=False):
    """Eén rec -> (base|mpc)-series-dict volgens de mapping in de module-docstring."""
    if independent:
        return _build_realized_series(rec, zones, kind)
    s = {}
    meas = _zone_dict(rec.get("measured"), zones, "T")
    if meas:
        s["T"] = meas
    if kind == "mpc":
        if rec.get("grid_w") is not None:
            s["P"] = _round(rec["grid_w"], "P")
        if rec.get("hp_th_w") is not None:
            s["q"] = _round(rec["hp_th_w"], "q")
        if rec.get("sup_plan") is not None:
            s["sup"] = _round(rec["sup_plan"], "sup")
    else:
        if rec.get("grid_base_w") is not None:
            s["P"] = _round(rec["grid_base_w"], "P")
        # base heeft geen eerlijke q (thermisch) of sup (aanvoer): weglaten.
    sp = _zone_dict(rec.get("setpoints"), zones, "sp")
    if sp:
        s["sp"] = sp
    if rec.get("price") is not None:
        s["price"] = _round(rec["price"], "price")
    cost = rec.get("cost_plan") if kind == "mpc" else rec.get("cost_base")
    if cost is not None:
        s["cost_cum"] = _round(cost, "cost_cum")

    # --- optionele velden (contract.md, sectie "Optionele velden") ---
    if rec.get("t_out") is not None:
        s["t_out"] = _round(rec["t_out"], "t_out")
    if rec.get("solar") is not None:
        s["solar_w"] = _round(rec["solar"], "solar_w")
    if rec.get("ev_w") is not None:
        s["ev_w"] = _round(rec["ev_w"], "ev_w")
    hp_el = rec.get("hp_el_w") if kind == "mpc" else rec.get("hp_base_w")
    if hp_el is not None:
        s["hp_el_w"] = _round(hp_el, "hp_el_w")
    if kind == "mpc":
        if rec.get("hp_meas_w") is not None:
            s["hp_meas_w"] = _round(rec["hp_meas_w"], "hp_meas_w")
        if rec.get("cop_now") is not None:
            s["cop"] = _round(rec["cop_now"], "cop")
        if rec.get("soc_pct") is not None:
            s["soc_pct"] = _round(rec["soc_pct"], "soc_pct")
        bat = rec.get("bat_p") if rec.get("bat_p") is not None else rec.get("battery_w")
        if bat is not None:
            s["bat_w"] = _round(bat, "bat_w")     # positief = laden
        sp_plan = rec.get("sp_plan")
        if isinstance(sp_plan, list) and len(sp_plan) == len(zones):
            d = {z: _round(v, "sp_plan") for z, v in zip(zones, sp_plan) if v is not None}
            if d:
                s["sp_plan"] = d
        if isinstance(rec.get("goals"), dict) and rec["goals"]:
            s["goals"] = rec["goals"]
    return s


def convert(input_path, output_path, case=None, t0=None):
    """Converteer een replay live-feed naar contract-v1.1 JSONL; geeft een samenvatting."""
    recs, n_error, n_done = _load_recs(input_path)
    recs.sort(key=lambda r: float(r["t"]))
    ts = [float(r["t"]) for r in recs]
    if len(set(ts)) != len(ts):
        raise ValueError(f"{input_path}: dubbele timestamps in de live-feed")

    modes = {r.get("thermal_mode", "shared_measured") for r in recs}
    if not modes <= {"shared_measured", "independent"} or len(modes) != 1:
        raise ValueError(f"{input_path}: ontbrekende, onbekende of gemengde thermal_mode-waarden")
    independent = modes == {"independent"}
    if independent:
        required = {"T", "sp", "P", "q", "sup", "hp_el_w", "cost_cum", "energy_kwh_cum",
                    "hp_kwh_cum", "under_kh_cum", "over_kh_cum"}
        for r in recs:
            realized = r.get("realized")
            if not isinstance(realized, dict) or any(
                    not isinstance(realized.get(kind), dict) or not required <= set(realized[kind])
                    for kind in ("base", "mpc")):
                raise ValueError(f"{input_path}: onafhankelijke thermische regel zonder complete realized base/mpc (t={r['t']})")

    zones = _zones_of(recs)
    for r in recs:                                   # defensief: setpoints buiten de zones
        sp = r.get("setpoints")
        if isinstance(sp, dict):
            onbekend = [z for z in sp if z not in zones]
            if onbekend:
                raise ValueError(f"{input_path}: setpoints met onbekende zones {onbekend} (t={r['t']})")
        sp_plan = r.get("sp_plan")
        if isinstance(sp_plan, list) and len(sp_plan) not in (0, len(zones)):
            raise ValueError(f"{input_path}: sp_plan heeft {len(sp_plan)} waarden, "
                             f"verwacht {len(zones)} (t={r['t']})")

    step_s = float(recs[0].get("step_s") or 3600.0)
    t_start = float(t0) if t0 is not None else (ts[0] - step_s if independent else ts[0])

    case_name = case or os.path.splitext(os.path.basename(input_path))[0]
    meta = {"meta": {"contract_version": "1.1", "case": case_name, "source": "replay",
                     "step_s": int(step_s) if float(step_s).is_integer() else step_s,
                     "zones": zones,
                     "cost_basis": "realized_electric" if independent else "plan_horizon_kpi",
                     "thermal_trajectories": "independent" if independent else "shared_measured"}}

    lines = [meta]
    for r in recs:
        line = {"t": _round(float(r["t"]) - t_start, "t")}
        base = _build_series(r, zones, "base", independent=independent)
        mpc = _build_series(r, zones, "mpc", independent=independent)
        if base:
            line["base"] = base
        if mpc:
            line["mpc"] = mpc
        lines.append(line)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")

    return {"case": case_name, "zones": zones, "step_s": meta["meta"]["step_s"],
            "cost_basis": meta["meta"]["cost_basis"],
            "thermal_trajectories": meta["meta"]["thermal_trajectories"],
            "n_steps": len(lines) - 1, "n_error": n_error, "n_done": n_done,
            "t_first": lines[1]["t"] if len(lines) > 1 else None,
            "t_last": lines[-1]["t"] if len(lines) > 1 else None}


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python3 -m bench.replay_to_contract",
        description="Converteer een bench/replay.py live-feed (--live JSONL) naar contract-v1.1 "
                    "JSONL (zie bench/contract.md).")
    ap.add_argument("input", help="replay live-feed JSONL (het --live bestand, niet het --out rapport)")
    ap.add_argument("output", help="doel-JSONL in contract v1.1")
    ap.add_argument("--case", default=None,
                    help="case-naam in de meta-regel (default: bestandsnaam van de input)")
    ap.add_argument("--t0", type=float, default=None,
                    help="epoch-tijdstip dat als t=0 geldt (default: t van de eerste data-regel)")
    args = ap.parse_args(argv)
    info = convert(args.input, args.output, case=args.case, t0=args.t0)
    print(f"{args.output}: {info['n_steps']} stappen, case={info['case']!r}, "
          f"source=replay, step_s={info['step_s']}, zones={info['zones']}"
          f" (overgeslagen: {info['n_error']} error-, {info['n_done']} done-regels)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
