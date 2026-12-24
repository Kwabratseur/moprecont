"""Secure run artifacts, contract-v1.1 summaries and semantically safe A/B aggregation."""
from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from datetime import datetime, timezone
from pathlib import Path

RUN_ID_RE = re.compile(r"^[0-9a-f]{16}$")
CASE_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
CONTRACT_VERSION = "1.1"
MAX_CONTRACT_BYTES = 512 * 1024 * 1024
MAX_REPORT_BYTES = 20 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_CONTRACT_STEPS = 1_000_000
ARTIFACTS = {
    "manifest": "run.json",
    "report": "report.json",
    "contract": "contract.jsonl",
    "live": "live.jsonl",
    "log": "replay.log",
}
META_KEYS = {
    "contract_version", "case", "source", "step_s", "zones",
    "cost_basis", "thermal_trajectories",
}


class RegistryError(ValueError):
    pass


def _reject_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise RegistryError(f"{label} must be a finite number")
    return float(value)


def _metric(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return float(value)


def _read_json(path, max_bytes, label):
    try:
        if path.stat().st_size > max_bytes:
            raise RegistryError(f"{label} exceeds the size limit")
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, RegistryError):
            raise
        raise RegistryError(f"invalid {label}") from exc
    if not isinstance(value, dict):
        raise RegistryError(f"{label} must contain a JSON object")
    return value


def _validate_meta(meta):
    if not isinstance(meta, dict) or set(meta) != META_KEYS:
        raise RegistryError("contract meta does not match v1.1")
    if meta["contract_version"] != CONTRACT_VERSION:
        raise RegistryError("unsupported contract version")
    if meta["source"] not in {"replay", "boptest"}:
        raise RegistryError("unsupported contract source")
    if not isinstance(meta["case"], str) or not meta["case"]:
        raise RegistryError("contract case must be a non-empty string")
    _number(meta["step_s"], "contract step_s")
    if float(meta["step_s"]) <= 0:
        raise RegistryError("contract step_s must be positive")
    zones = meta["zones"]
    if (not isinstance(zones, list) or any(not isinstance(z, str) or not z for z in zones)
            or len(set(zones)) != len(zones)):
        raise RegistryError("contract zones must be unique non-empty strings")
    if meta["cost_basis"] not in {"realized_electric", "plan_horizon_kpi"}:
        raise RegistryError("unsupported cost_basis")
    if meta["thermal_trajectories"] not in {"independent", "shared_measured"}:
        raise RegistryError("unsupported thermal_trajectories")


def inspect_contract(path, offset=0, limit=0):
    """Return (summary, page); page is None unless limit is positive."""
    if type(offset) is not int or not 0 <= offset <= MAX_CONTRACT_STEPS:
        raise RegistryError("invalid series offset")
    if type(limit) is not int or not 0 <= limit <= 500:
        raise RegistryError("series limit must be between 0 and 500")
    try:
        if path.stat().st_size > MAX_CONTRACT_BYTES:
            raise RegistryError("contract exceeds the size limit")
        f = open(path, encoding="utf-8")
    except OSError as exc:
        raise RegistryError("contract is not readable") from exc
    meta = None
    count = 0
    previous_t = None
    first_t = None
    last_t = None
    final_cost = {"base": None, "mpc": None}
    final_cost_t = {"base": None, "mpc": None}
    goals_hash = hashlib.sha256()
    goals_seen = False
    page = [] if limit else None
    with f:
        for line_number, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw, parse_constant=_reject_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise RegistryError(f"invalid contract JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise RegistryError(f"contract line {line_number} must be an object")
            if meta is None:
                if set(row) != {"meta"}:
                    raise RegistryError("first contract line must contain only meta")
                meta = row["meta"]
                _validate_meta(meta)
                continue
            if "t" not in row or not ({"base", "mpc"} & set(row)):
                raise RegistryError(f"invalid contract step on line {line_number}")
            t = _number(row["t"], "contract t")
            if previous_t is not None and t <= previous_t:
                raise RegistryError("contract timestamps must be strictly increasing")
            if first_t is None:
                first_t = t
            previous_t = t
            last_t = t
            count += 1
            if count > MAX_CONTRACT_STEPS:
                raise RegistryError("contract has too many steps")
            for kind in ("base", "mpc"):
                series = row.get(kind)
                if series is None:
                    continue
                if not isinstance(series, dict):
                    raise RegistryError(f"contract {kind} series must be an object")
                if series.get("cost_cum") is not None:
                    final_cost[kind] = _number(series["cost_cum"], "cost_cum")
                    final_cost_t[kind] = t
            mpc = row.get("mpc") or {}
            goals = mpc.get("goals") if isinstance(mpc, dict) else None
            goals_seen = goals_seen or goals is not None
            try:
                encoded = json.dumps(goals, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            except (TypeError, ValueError) as exc:
                raise RegistryError("invalid goals in contract") from exc
            goals_hash.update(len(encoded).to_bytes(8, "big"))
            goals_hash.update(encoded)
            if page is not None and offset < count <= offset + limit:
                page.append(row)
    if meta is None or not count:
        raise RegistryError("contract has no steps")
    summary = {
        "contract_meta": meta,
        "contract_steps": count,
        "t_first": first_t,
        "t_last": last_t,
        "cost_cum_final": final_cost,
        "cost_cum_t": final_cost_t,
        "goals_sha256": goals_hash.hexdigest() if goals_seen else None,
    }
    series_page = None
    if page is not None:
        series_page = {"offset": offset, "limit": limit, "total": count, "steps": page}
    return summary, series_page


def hash_live_case_sequence(path):
    """Hash schema-v1 case metadata and full-case digests, excluding done/error rows."""
    digest = hashlib.sha256()
    seen = False
    try:
        if path.stat().st_size > MAX_CONTRACT_BYTES:
            raise RegistryError("live feed exceeds the size limit")
        f = open(path, encoding="utf-8")
    except OSError as exc:
        raise RegistryError("live feed is not readable") from exc
    with f:
        for line_number, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw, parse_constant=_reject_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise RegistryError(f"invalid live JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise RegistryError(f"live line {line_number} must be an object")
            if row.get("done") or "error" in row or "t" not in row:
                continue
            case = row.get("case")
            case_digest = row.get("case_sha256")
            if case_digest is not None and (case is None or not isinstance(case_digest, str)
                                            or not CASE_KEY_RE.fullmatch(case_digest)):
                raise RegistryError(f"invalid live case digest on line {line_number}")
            if case is not None:
                if (not isinstance(case, dict) or set(case) != {"schema_version", "case_id", "scenario"}
                        or type(case["schema_version"]) is not int
                        or not isinstance(case["case_id"], str) or not case["case_id"]
                        or (case["scenario"] is not None and not isinstance(case["scenario"], str))):
                    raise RegistryError(f"invalid live case on line {line_number}")
                seen = True
            try:
                encoded = json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            except (TypeError, ValueError) as exc:
                raise RegistryError("invalid live case metadata") from exc
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
            if case_digest is not None:
                encoded_digest = case_digest.encode()
                digest.update(len(encoded_digest).to_bytes(8, "big"))
                digest.update(encoded_digest)
    return digest.hexdigest() if seen else None


def make_case_key(source, case_name, config, goals_sha256, engine_version, case_sha256=None):
    payload = {
        "source": source,
        "case_name": case_name,
        "config": config,
        "goals_sha256": goals_sha256,
        "case_sha256": case_sha256,
        "engine_version": engine_version,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _delta(base, mpc, unit):
    base = _metric(base)
    mpc = _metric(mpc)
    if base is None or mpc is None:
        return None
    delta = mpc - base
    return {
        "base": base,
        "mpc": mpc,
        "delta": delta,
        "delta_pct": 100.0 * delta / base if base else None,
        "unit": unit,
    }


def _cost_semantics(basis):
    if basis == "plan_horizon_kpi":
        return "planning-horizon KPI; not realized energy cost or savings"
    if basis == "realized_electric":
        return "realized electric energy cost from contract P, price and step duration"
    return "BOPTEST environment cost; includes its electric and thermal terms"


def _compare_one(summary, report):
    meta = summary["contract_meta"]
    final = summary["cost_cum_final"]
    final_t = summary["cost_cum_t"]
    warnings = []
    contract_cost = None
    if final_t.get("base") is not None and final_t.get("base") == final_t.get("mpc"):
        contract_cost = _delta(final.get("base"), final.get("mpc"), "EUR")
    elif final.get("base") is not None or final.get("mpc") is not None:
        warnings.append("contract cost endpoints are missing or at different timestamps")
    if contract_cost is not None:
        contract_cost.update({
            "basis": meta["cost_basis"],
            "semantics": _cost_semantics(meta["cost_basis"]),
            "source": "contract_cum_final",
        })
    source = meta["source"]
    report_cost = None
    energy = None
    electric_energy = None
    comfort = {"comparable": False, "basis": meta["thermal_trajectories"]}
    if source == "replay":
        if meta["cost_basis"] == "realized_electric":
            baseline = report.get("baseline") if isinstance(report.get("baseline"), dict) else {}
            mpc = report.get("mpc") if isinstance(report.get("mpc"), dict) else {}
            report_cost = _delta(baseline.get("cost_eur"), mpc.get("cost_eur"), "EUR")
            if report_cost is not None:
                report_cost.update({"basis": "realized_electric", "semantics": _cost_semantics("realized_electric")})
            energy = _delta(baseline.get("hp_kwh"), mpc.get("hp_kwh"), "kWh")
            if energy is not None:
                energy["basis"] = "realized_hp_electric"
            electric_energy = _delta(baseline.get("kwh"), mpc.get("kwh"), "kWh")
            if electric_energy is not None:
                electric_energy["basis"] = "realized_electric"
        else:
            report_cost = _delta(report.get("cost_base"), report.get("cost_plan"), "EUR")
            if report_cost is not None:
                report_cost.update({"basis": "plan_horizon_kpi", "semantics": _cost_semantics("plan_horizon_kpi")})
        if meta["thermal_trajectories"] == "independent":
            baseline = report.get("baseline") if isinstance(report.get("baseline"), dict) else {}
            mpc = report.get("mpc") if isinstance(report.get("mpc"), dict) else {}
            under = _delta(baseline.get("kh_under"), mpc.get("kh_under"), "Kh")
            over = _delta(baseline.get("kh_over"), mpc.get("kh_over"), "Kh")
            if under is not None and over is not None:
                comfort.update({"comparable": True, "under": under, "over": over})
            else:
                comfort["reason"] = "thermal replay report lacks baseline/mpc comfort KPIs"
        else:
            comfort["reason"] = "base and MPC share measured temperatures; no counterfactual comfort delta"
            if _metric(report.get("under_kh")) is not None:
                comfort["mpc_under_kh"] = _metric(report["under_kh"])
    elif source == "boptest":
        baseline = report.get("baseline") if isinstance(report.get("baseline"), dict) else {}
        mpc = report.get("mpc") if isinstance(report.get("mpc"), dict) else {}
        report_cost = _delta(baseline.get("cost_eur"), mpc.get("cost_eur"), "EUR")
        if report_cost is not None:
            report_cost.update({"basis": "boptest_env_total", "semantics": _cost_semantics("boptest_env_total")})
        energy = _delta(baseline.get("energy_kwh"), mpc.get("energy_kwh"), "kWh")
        if energy is not None:
            energy["basis"] = "boptest_env_total"
        electric_energy = _delta(baseline.get("kwh"), mpc.get("kwh"), "kWh")
        if electric_energy is not None:
            electric_energy["basis"] = "realized_electric"
        if meta["thermal_trajectories"] == "independent":
            under = _delta(baseline.get("kh_under"), mpc.get("kh_under"), "Kh")
            over = _delta(baseline.get("kh_over"), mpc.get("kh_over"), "Kh")
            if under is not None and over is not None:
                comfort.update({"comparable": True, "under": under, "over": over})
            else:
                comfort["reason"] = "BOPTEST report lacks baseline/mpc comfort KPIs"
        else:
            comfort["reason"] = "shared thermal trajectories are not counterfactual comfort"
    return {
        "run_id": summary["run_id"],
        "case_name": summary["case_name"],
        "scenario": summary.get("scenario"),
        "case_key": summary.get("case_key"),
        "source": source,
        "contract_meta": meta,
        "report_ok": report.get("ok") if isinstance(report.get("ok"), bool) else None,
        "contract_cost": contract_cost,
        "report_cost": report_cost,
        "energy": energy,
        "electric_energy": electric_energy,
        "comfort": comfort,
        "warnings": warnings,
    }


def _sum_metric(comparisons, key):
    values = [c.get(key) for c in comparisons]
    if any(v is None for v in values):
        return None
    bases = [v["base"] for v in values]
    mpcs = [v["mpc"] for v in values]
    result = _delta(sum(bases), sum(mpcs), values[0]["unit"])
    for field in ("unit", "basis", "semantics", "source"):
        if any(v.get(field) != values[0].get(field) for v in values):
            return None
        if field in values[0]:
            result[field] = values[0][field]
    return result


def _contract_signature(comparison):
    meta = comparison["contract_meta"]
    return (comparison["source"], meta["step_s"], meta["zones"],
            meta["cost_basis"], meta["thermal_trajectories"])


def _aggregate(comparisons):
    keys = [c.get("case_key") for c in comparisons]
    if any(not isinstance(k, str) or not CASE_KEY_RE.fullmatch(k) for k in keys) or len(set(keys)) != 1:
        raise RegistryError("multi-run aggregation requires the same manifest case_key")
    first = comparisons[0]
    signature = _contract_signature(first)
    if any(_contract_signature(c) != signature for c in comparisons[1:]):
        raise RegistryError("runs have incompatible contract semantics")
    if any(c["contract_cost"] is None for c in comparisons):
        raise RegistryError("multi-run aggregation requires aligned contract cost endpoints")
    comfort_values = [c["comfort"] for c in comparisons]
    if all(c.get("comparable") for c in comfort_values):
        under = _delta(
            sum(c["comfort"]["under"]["base"] for c in comparisons),
            sum(c["comfort"]["under"]["mpc"] for c in comparisons), "Kh",
        )
        over = _delta(
            sum(c["comfort"]["over"]["base"] for c in comparisons),
            sum(c["comfort"]["over"]["mpc"] for c in comparisons), "Kh",
        )
        comfort = {"comparable": True, "basis": first["comfort"]["basis"], "under": under, "over": over}
    else:
        comfort = {
            "comparable": False,
            "basis": first["comfort"]["basis"],
            "reason": next((c.get("reason") for c in comfort_values if c.get("reason")),
                           "comfort is not comparable across these runs"),
        }
    return {
        "run_ids": [c["run_id"] for c in comparisons],
        "run_count": len(comparisons),
        "case_key": keys[0],
        "case_name": first["case_name"],
        "source": first["source"],
        "cost_basis": first["contract_meta"]["cost_basis"],
        "thermal_trajectories": first["contract_meta"]["thermal_trajectories"],
        "contract_cost": _sum_metric(comparisons, "contract_cost"),
        "report_cost": _sum_metric(comparisons, "report_cost"),
        "energy": _sum_metric(comparisons, "energy"),
        "electric_energy": _sum_metric(comparisons, "electric_energy"),
        "comfort": comfort,
    }


class RunRegistry:
    def __init__(self, data_dir):
        self.data = Path(data_dir).expanduser().resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        runs = self.data / "runs"
        if runs.is_symlink():
            raise RuntimeError("runs directory must not be a symlink")
        runs.mkdir(parents=True, exist_ok=True)
        self.runs = runs.resolve()
        if self.runs.parent != self.data or not self.runs.is_dir():
            raise RuntimeError("invalid runs directory")

    def _run_dir(self, run_id):
        if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
            raise RegistryError("run_id must be exactly 16 lowercase hexadecimal characters")
        path = self.runs / run_id
        if path.is_symlink() or not path.exists():
            raise RegistryError("run not found")
        try:
            mode = path.lstat().st_mode
        except OSError as exc:
            raise RegistryError("run not found") from exc
        if not stat.S_ISDIR(mode) or path.resolve().parent != self.runs:
            raise RegistryError("invalid run directory")
        return path

    def _artifact(self, run_id, key, required=False):
        if key not in ARTIFACTS:
            raise RegistryError("unknown artifact")
        run_dir = self._run_dir(run_id)
        path = run_dir / ARTIFACTS[key]
        if path.is_symlink():
            raise RegistryError(f"{key} must not be a symlink")
        if not path.exists():
            if required:
                raise RegistryError(f"run {run_id} has no {key}")
            return None
        if not stat.S_ISREG(path.lstat().st_mode) or path.resolve().parent != run_dir.resolve():
            raise RegistryError(f"invalid {key} artifact")
        return path

    def _manifest(self, run_id):
        path = self._artifact(run_id, "manifest")
        if path is None:
            return {}
        manifest = _read_json(path, MAX_MANIFEST_BYTES, "run manifest")
        if (manifest.get("manifest_version") != 1 or manifest.get("run_id") != run_id
                or manifest.get("status") not in {"running", "complete", "stopped", "failed"}):
            raise RegistryError("invalid run manifest")
        case_key = manifest.get("case_key")
        if case_key is not None and (not isinstance(case_key, str) or not CASE_KEY_RE.fullmatch(case_key)):
            raise RegistryError("invalid manifest case_key")
        case_sha256 = manifest.get("case_sha256")
        if case_sha256 is not None and (not isinstance(case_sha256, str) or not CASE_KEY_RE.fullmatch(case_sha256)):
            raise RegistryError("invalid manifest case_sha256")
        for key in ("kind", "case_name", "engine_version", "created_at", "completed_at", "error_type", "error"):
            if manifest.get(key) is not None and not isinstance(manifest[key], str):
                raise RegistryError(f"invalid manifest {key}")
        if manifest.get("config") is not None and not isinstance(manifest["config"], dict):
            raise RegistryError("invalid manifest config")
        if manifest.get("report_ok") is not None and not isinstance(manifest["report_ok"], bool):
            raise RegistryError("invalid manifest report_ok")
        return manifest

    def _files(self, run_id):
        files = {}
        for key in ARTIFACTS:
            path = self._artifact(run_id, key)
            if path is not None:
                files[key] = path.relative_to(self.data).as_posix()
        return files

    def _summary(self, run_id, offset=0, limit=0):
        run_dir = self._run_dir(run_id)
        manifest = self._manifest(run_id)
        files = self._files(run_id)
        scenario = (manifest.get("config") or {}).get("scenario")
        base = {
            "run_id": run_id,
            "status": manifest.get("status", "incomplete"),
            "case_name": manifest.get("case_name"),
            "scenario": scenario if isinstance(scenario, str) else None,
            "case_key": manifest.get("case_key"),
            "case_sha256": manifest.get("case_sha256"),
            "engine_version": manifest.get("engine_version"),
            "created_at": manifest.get("created_at"),
            "completed_at": manifest.get("completed_at"),
            "files": files,
        }
        if base["status"] in {"running", "failed"} or base["status"] == "stopped" and "contract" not in files:
            for key in ("error_type", "error"):
                if manifest.get(key):
                    base[key] = manifest[key]
            return base
        contract = self._artifact(run_id, "contract", required=True)
        contract_summary, page = inspect_contract(contract, offset=offset, limit=limit)
        report_path = self._artifact(run_id, "report")
        report = _read_json(report_path, MAX_REPORT_BYTES, "run report") if report_path else {}
        meta = contract_summary["contract_meta"]
        base.update(contract_summary)
        base.update({
            "status": manifest.get("status") or ("complete" if report else "incomplete"),
            "case_name": base["case_name"] or meta["case"],
            "source": meta["source"],
            "report_ok": report.get("ok") if isinstance(report.get("ok"), bool) else None,
            "modified_at": datetime.fromtimestamp(run_dir.stat().st_mtime, timezone.utc).isoformat(),
        })
        if page is not None:
            base["series"] = page
        return base

    def list(self, offset=0, limit=20):
        if type(offset) is not int or offset < 0:
            raise RegistryError("invalid offset")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise RegistryError("limit must be between 1 and 100")
        candidates = []
        for path in self.runs.iterdir():
            if RUN_ID_RE.fullmatch(path.name) and not path.is_symlink() and path.is_dir():
                candidates.append(path)
        candidates.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        selected = candidates[offset:offset + limit]
        runs = []
        for path in selected:
            try:
                runs.append(self._summary(path.name))
            except (RegistryError, OSError, ValueError):
                runs.append({"run_id": path.name, "status": "invalid", "error": "invalid run artifacts"})
        return {"runs": runs, "offset": offset, "limit": limit, "total": len(candidates)}

    def get(self, run_id, include_report=True, offset=0, limit=0):
        if not isinstance(include_report, bool):
            raise RegistryError("include_report must be a boolean")
        summary = self._summary(run_id, offset=offset, limit=limit)
        if limit and "series" not in summary:
            raise RegistryError(f"run {run_id} has no contract series")
        if include_report:
            path = self._artifact(run_id, "report")
            summary["report"] = _read_json(path, MAX_REPORT_BYTES, "run report") if path else None
        return summary

    def compare(self, run_ids):
        if (not isinstance(run_ids, list) or not 1 <= len(run_ids) <= 50
                or any(not isinstance(r, str) or not RUN_ID_RE.fullmatch(r) for r in run_ids)
                or len(set(run_ids)) != len(run_ids)):
            raise RegistryError("run_ids must contain 1..50 unique valid run IDs")
        comparisons = []
        for run_id in run_ids:
            summary = self._summary(run_id)
            if summary["status"] != "complete":
                raise RegistryError(f"run {run_id} is not complete")
            report_path = self._artifact(run_id, "report", required=True)
            report = _read_json(report_path, MAX_REPORT_BYTES, "run report")
            comparisons.append(_compare_one(summary, report))
        aggregate = None
        aggregation = {"status": "single_run"}
        if len(comparisons) > 1:
            keys = [c.get("case_key") for c in comparisons]
            distinct_valid_keys = (all(isinstance(k, str) and CASE_KEY_RE.fullmatch(k) for k in keys)
                                   and len(set(keys)) > 1)
            if distinct_valid_keys:
                signature = _contract_signature(comparisons[0])
                if any(_contract_signature(c) != signature for c in comparisons[1:]):
                    raise RegistryError("runs have incompatible contract semantics")
                aggregation = {
                    "status": "side_by_side",
                    "reason": "different case_key values; runs are compared individually and never summed",
                }
            else:
                aggregate = _aggregate(comparisons)
                aggregation = {"status": "aggregated"}
        return {"runs": comparisons, "aggregate": aggregate, "aggregation": aggregation}
