"""The tools of the MCP server that need the running app: which house there is, and asking it what if.

They do what the page What if does, through the same doors, and end up in the same library. The result of a test comes
with the difference per day, so that an assistant does not have to work it out."""
import json
import urllib.error
import urllib.request

from bench.mcp_access import app_file

PROFILES = {"balance": "Balans", "comfort": "Comfort", "economical": "Zuinig", "cheap": "Goedkoop", "healthy_air": "Gezonde lucht", "sun": "Zon"}
SIZES = {"battery_kwh": (0, 200, "Home battery, in kWh"), "pv_kwp": (0, 60, "Solar panels, in kWp"), "heat_pump_kw": (1, 60, "Heat pump, in kW of heat")}
CONTRACTS = ("dynamic", "fixed", "day_night")
PRICES = {"buy": .28, "low": .24, "sell": .05}                # the ones the page What if starts with
MAX_VARIANTS = 8
READ = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
VARIANT = {
    "type": "object", "additionalProperties": False, "minProperties": 1,
    "properties": {
        "label": {"type": "string", "maxLength": 80, "description": "How to call it; made from the change when left out"},
        **{k: {"type": "number", "minimum": lo, "maximum": hi, "description": what} for k, (lo, hi, what) in SIZES.items()},
        "insulation": {"type": "integer", "minimum": 1, "maximum": 4, "description": "1 poor, 2 moderate, 3 good, 4 very good"},
        "profile": {"type": "string", "enum": list(PROFILES), "description": "How HeatMind weighs comfort against costs"},
        "anticipation_h": {"type": "number", "minimum": 0, "maximum": 120, "description": "How many hours before it comes HeatMind reacts to cold, heat and expensive days in its 7-day outlook"},
        "wish_k": {"type": "number", "minimum": -5, "maximum": 5, "description": "Every room this much warmer (or cooler, when negative)"},
        "contract": {"type": "string", "enum": list(CONTRACTS), "description": "Energy contract: market prices, one price, or a day and a night price. The house in the app has market prices as it is"},
        **{k: {"type": "number", "minimum": -1, "maximum": 2, "description": what + ", in euro per kWh, for a fixed or day_night contract"}
           for k, what in (("buy", "Price of buying"), ("low", "Night price"), ("sell", "Price for delivering back"))}}}
TOOLS = [
    {"name": "house_get", "title": "The house in HeatMind Lab",
     "description": "The house that is simulated in the app, and whether a copy of the real house is there: rooms, insulation, heat pump, panels, battery, car. Needs the app to be open.",
     "inputSchema": {"type": "object", "additionalProperties": False}, "annotations": READ},
    {"name": "what_if_run", "title": "Ask what if",
     "description": "Simulate the house for some days as it is, and once for every variant, with the same weather and people. Returns at once with a group and an estimate of the time; "
                    "read the outcome with what_if_get. Nothing changes in the real house. Needs the app to be open.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["variants"], "properties": {
         "variants": {"type": "array", "minItems": 1, "maxItems": MAX_VARIANTS, "items": VARIANT},
         "days": {"type": "number", "minimum": .25, "maximum": 7, "default": 3, "description": "Simulated days; three or more say something"},
         "house": {"type": "string", "enum": ["app", "real"], "default": "app", "description": "The house in the app, or the copy of the real house"},
         "name": {"type": "string", "maxLength": 80}}},
     "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}},
    {"name": "what_if_get", "title": "The outcome of what if",
     "description": "How far a group of what_if_run is, and per variant the costs (what is still in the battery is subtracted), the difference per day with the house as it is, energy and "
                    "degree-hours too cold. Cheaper only counts when it does not get colder. Without a group: the last one.",
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {"group": {"type": "string", "pattern": "^[0-9a-f]{8}$"}}}, "annotations": READ},
]
NAMES = {t["name"] for t in TOOLS}
WRITES = {"what_if_run"}


class LabError(ValueError):
    pass


def _app(data_dir, path, body=None):
    closed = "HeatMind Lab is not open; start the app first"
    try:
        url = json.loads(app_file(data_dir).read_text(encoding="utf-8"))["url"]
    except (OSError, ValueError, KeyError, TypeError):
        raise LabError(closed) from None
    if not isinstance(url, str) or not url.startswith("http://127.0.0.1:"):
        raise LabError(closed)
    request = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=20) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as exc:
        with exc:
            try:
                why = json.load(exc).get("error")
            except ValueError:
                why = None
        raise LabError(why or f"the app answered with HTTP {exc.code}") from None
    except (OSError, ValueError):
        raise LabError(closed) from None


def _in(value, schema, key):
    kind = schema["type"]
    if kind in ("number", "integer"):
        good = isinstance(value, (int, float) if kind == "number" else int) and not isinstance(value, bool) and schema["minimum"] <= value <= schema["maximum"]
        want = f"a {'whole ' if kind == 'integer' else ''}number from {schema['minimum']:g} to {schema['maximum']:g}"
    else:
        good = isinstance(value, str) and len(value) <= schema.get("maxLength", 200) and value in schema.get("enum", [value])
        want = "one of " + ", ".join(schema["enum"]) if "enum" in schema else "a short text"
    if not good:
        raise LabError(f"{key} must be {want}")
    return value


def change(variant):
    """A variant as an assistant gives it -> (label, change) as the app takes it."""
    if not isinstance(variant, dict) or set(variant) - set(VARIANT["properties"]):
        raise LabError("unknown field in a variant; the schema of what_if_run lists them")
    v = {k: _in(x, VARIANT["properties"][k], k) for k, x in variant.items()}
    out, words = {}, []
    house = {k: v[k] for k in (*SIZES, "insulation") if k in v}
    if house:
        out["house"] = house
        words += [f"{SIZES[k][2].split(',')[0].lower()} {x:g} {k.split('_')[-1].replace('kwh', 'kWh').replace('kwp', 'kWp').replace('kw', 'kW')}" if k in SIZES else
                  "insulation " + ("poor", "moderate", "good", "very good")[x - 1] for k, x in house.items()]
    if "profile" in v:
        out["controls"] = {"select.mpc_heating_profiel": PROFILES[v["profile"]]}
        words.append(v["profile"].replace("_", " "))
    if "anticipation_h" in v:
        out.setdefault("controls", {})["number.mpc_heating_anticipation_hours"] = v["anticipation_h"]
        words.append(f"anticipates {v['anticipation_h']:g} h")
    if v.get("wish_k"):
        out["wish_k"] = v["wish_k"]
        words.append(f"{v['wish_k']:+g} °C")
    if "contract" in v:
        keys = {"dynamic": (), "fixed": ("buy", "sell"), "day_night": ("buy", "low", "sell")}[v["contract"]]
        out["contract"] = {"kind": v["contract"], **{k: v.get(k, PRICES[k]) for k in keys}}
        words.append(v["contract"].replace("_", " and ") + " contract")
    elif set(v) & set(PRICES):
        raise LabError("a price needs a contract: fixed or day_night")
    if not out:
        raise LabError("a variant needs something that changes")
    label = " ".join((v.get("label") or ", ".join(words)).split())
    return label[:1].upper() + label[1:80], out


def _house(house):
    return {**{k: house.get(k) for k in ("name", "type", "year", "insulation", "heat_pump_kw", "pv_kwp", "battery_kwh", "battery_kw", "car_kwh") if k in house},
            "rooms": [{k: r[k] for k in ("name", "floor", "area", "wish", "heated", "measured", "heating") if k in r} for r in house.get("rooms") or []]}


def call(data_dir, name, args):
    if set(args) - set(next(t for t in TOOLS if t["name"] == name)["inputSchema"].get("properties", {})):
        raise LabError(f"unknown argument for {name}")
    state = _app(data_dir, "/api/whatif")
    if name == "house_get":
        start = state.get("start")
        return {"app": _house(state["house"]), "real": {**_house(start["house"]), "copied_at": start.get("taken")} if start else None,
                "note": "real is a copy that HeatMind Lab took from Home Assistant; take it again in the app when it is old"}
    if name == "what_if_run":
        variants = args.get("variants")
        if not isinstance(variants, list) or not 1 <= len(variants) <= MAX_VARIANTS:
            raise LabError(f"variants must be a list of 1 to {MAX_VARIANTS}")
        ready = [change(v) for v in variants]
        days, where = _in(args.get("days", 3), {"type": "number", "minimum": .25, "maximum": 7}, "days"), _in(args.get("house", "app"), {"type": "string", "enum": ["app", "real"]}, "house")
        if where == "real" and not state.get("start"):
            raise LabError("there is no copy of the real house yet; take one on the page What if, or use house: app")
        done = _app(data_dir, "/api/whatif/run", {"way": "ahead" if where == "real" else "free", "days": days, "name": _in(args.get("name", "Asked by an assistant"), {"type": "string", "maxLength": 80}, "name"),
                                                  "variants": [{"label": label, "change": c} for label, c in ready]})
        mine = [j for j in done["queue"] if j["group"] == done["group"]]
        return {"group": done["group"], "variants": [j["label"] or "as it is" for j in mine], "expected_seconds": round(len(mine) * days * done["pace_s"] / min(done["slots"], len(mine))),
                "next": "ask what_if_get with this group; wait between two questions"}
    return outcome(state, _app(data_dir, "/api/library")["runs"], args.get("group"))


def outcome(state, runs, group=None):
    """The variants of a group next to the house as it is: from the queue when they are there, else from the library."""
    stored = [r for r in runs if r.get("what_if")]
    if group is None:
        last = state["queue"][-1:] or sorted(stored, key=lambda r: r["created_at"])[-1:]
        if not last:
            raise LabError("nothing was asked yet; start with what_if_run")
        group = last[0].get("group") or last[0]["what_if"]["group"]
    jobs, by_id = [j for j in state["queue"] if j["group"] == group], {r["id"]: r for r in stored}
    rows = [(j["label"], j["reference"], j["state"], j["days"], j["part"], j["error"], by_id.get(j["run_id"])) for j in jobs] or \
           [(r["what_if"]["label"], r["what_if"]["reference"], r["status"], r["days"], 1.0, r["error"], r) for r in stored if r["what_if"]["group"] == group]
    if not rows:
        raise LabError("there is no such group")
    net = lambda m: None if m.get("cost") is None else m["cost"] - (m.get("kept") or 0)
    base = next((net(r["metrics"]["mpc"]) for _, ref, _, _, _, _, r in rows if ref and r and r.get("metrics")), None)
    out = []
    for label, reference, status, days, part, error, run in rows:
        m = ((run or {}).get("metrics") or {}).get("mpc") or {}
        row = {"label": label or "as it is", "reference": bool(reference), "state": status, "part": round(1.0 if status == "complete" else part or 0, 2), "run_id": run and run["id"]}
        if error:
            row["error"] = error
        if m:
            row.update(cost_eur=round(net(m), 2), grid_kwh=m.get("kwh"), heat_pump_kwh=m.get("hp"), too_cold_degree_hours=m.get("cold"))
            if base is not None and not reference:
                row["difference_eur_per_day"] = round((net(m) - base) / days, 2)
        out.append(row)
    return {"group": group, "days": rows[0][3], "done": all(r[2] not in ("queued", "running") for r in rows), "variants": out}
