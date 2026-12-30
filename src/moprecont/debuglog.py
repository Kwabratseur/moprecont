"""The debug log: what HeatMind read, decided and wrote, in lines a person can read, and the report made of it.

``add`` puts a line in the log of an engine (``eng._act["debug"]``, the last 24 hours). ``cycle_lines`` tells one planning
round, ``wrote_lines`` what was sent to the devices. ``report`` turns the facts of an installation and its log into one
text to paste in an issue. ``Names`` numbers rooms and entities, or keeps them when the owner wants that; people, places
and keys are left out of everything, always.
"""
from __future__ import annotations

import json
import logging
import re
import time

from . import sources
from .house import slug

KEEP_S = 24 * 3600
KEEP_LINES = 2500
LINE = 400                     # characters of one line
CLIP = 60000                   # characters of a report to paste: an issue or a post on GitHub takes 65536
SECRET = {"presence", "persons", "person", "latitude", "longitude", "location", "address", "token", "api_key", "access_token",
          "password", "username", "email", "url", "host", "presence_entity", "presence_override", "holiday_calendar",
          "notify_entity", "unique_id"}
GONE = "**REDACTED**"
DOMAINS = {"alarm_control_panel", "automation", "binary_sensor", "button", "calendar", "camera", "climate", "cover", "date", "datetime",
           "device_tracker", "event", "fan", "group", "humidifier", "input_boolean", "input_button", "input_datetime", "input_number",
           "input_select", "input_text", "light", "lock", "media_player", "notify", "number", "person", "remote", "scene", "schedule",
           "script", "select", "sensor", "siren", "sun", "switch", "text", "time", "timer", "todo", "update", "valve", "vacuum",
           "water_heater", "weather", "zone"}
PEOPLE = {"person", "device_tracker", "calendar", "zone", "notify"}      # these are about somebody, whatever is ticked
PLAIN = {"on", "off", "unavailable", "unknown", "heat", "cool", "auto", "idle", "heating", "cooling"}      # states that say nothing about people
ENTITY = re.compile(r"(?<![\w.])([a-z][a-z_]*)\.([a-z0-9_]+)(?![\w.])")
SCRUB = ((re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\"<>)\]]+", re.I), "<url>"),
         (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<email>"),
         (re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"), "<address>"),
         (re.compile(r"\beyJ[\w.-]{20,}|\b(?=[A-Za-z]*\d)[A-Za-z0-9]{32,}\b"), "<key>"))


# ------------------------------------------------------------------ the log
def add(act, text, level="info", now=None):
    """One line in the log. The same text right after itself only gets a new time."""
    now = int(time.time() if now is None else now)
    log, text = act.setdefault("debug", []), " ".join(str(text).split())[:LINE]
    if log and log[-1][1] == level and log[-1][2] == text:
        log[-1][0] = now
        return
    log.append([now, level, text])
    old = next((i for i, row in enumerate(log) if row[0] >= now - KEEP_S), len(log))
    del log[:max(old, len(log) - KEEP_LINES)]


class Catch(logging.Handler):
    """Puts the warnings and errors of HeatMind's own loggers in the log too, with the last lines of their traceback."""

    def __init__(self, act):
        super().__init__(logging.WARNING)
        self._log_of = act

    def emit(self, record):
        try:
            text = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                text += " | " + trace(record.exc_info[1])
            add(self._log_of(), text, record.levelname.lower())
        except Exception:      # noqa: BLE001 - a log line may never break what it is about
            pass


def trace(err):
    """Where an error came from: its last three places and what it said."""
    places, tb = [], err.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        places.append(f"{code.co_filename.replace(chr(92), '/').rsplit('/', 1)[-1]}:{tb.tb_lineno} {code.co_name}")
        tb = tb.tb_next
    return " > ".join(places[-3:]) + f": {type(err).__name__}: {err}"


def _n(v, d=1):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if v != v else f"{v:.{d}f}"


def cycle_lines(eng, out, seconds=None):
    """What one planning round read and decided. Never raises: a part that cannot be told is left out."""
    out, lines = out or {}, []

    def tell(make):
        try:
            text = make()
        except Exception as err:      # noqa: BLE001
            text = f"(not told: {err!r})"
        if text:
            lines.append(text)

    def read():
        want, plan = out.get("setpoints") or {}, out.get("zones") or {}
        rooms = [f"{name} {_n(t)}/{_n(want.get(name))}" + (f" > {_n((plan.get(name) or {}).get('sp_now'))}" if name in plan else "")
                 for name, t in (out.get("measured") or {}).items()]
        return f"read: outside {_n(out.get('t_out'))} °C, price {_n(out.get('price'), 3)}; rooms measured/wanted > planned: " + ", ".join(rooms)

    def heat():
        cfg, now = eng._with_units(eng._effective_cfg()), getattr(eng, "_source_now", None) or {}
        if not now:
            return f"heat: {sources.space(cfg)['type']}, not read yet (can use {', '.join(sources.methods(cfg))})"
        return (f"heat: {sources.space(cfg)['type']}, known by {now.get('known_by') or 'nothing'} (can use {', '.join(sources.methods(cfg))}); "
                f"gives {_n(now.get('heat_w'), 0)} W, takes {_n(now.get('in_w'), 0)} W, runs: {now.get('running')}")

    def plan():
        kpi = out.get("kpi") or {}
        text = (f"plan: {'made' if out.get('optimised') else 'NOT made'}, {_n((out.get('steps') or 0) / 4, 0)} h; "
                f"costs {_n(kpi.get('cost_plan'), 2)} (normal {_n(kpi.get('cost_base'), 2)}), "
                f"too cold {_n(kpi.get('under_kh_plan'))} Kh (normal {_n(kpi.get('under_kh_base'))}); supply {_n(out.get('sup_now'))}")
        for key in ("fallback", "gate_veto", "network_error", "savings_error", "incidents_error"):
            if out.get(key):
                text += f"; {key}: {out[key]}"
        for key in ("no_reading", "no_pref"):
            if out.get(key):
                text += f"; {key.replace('_', ' ')}: {', '.join(map(str, out[key]))}"
        held = (out.get("trust") or {}).get("held")
        if held:
            text += f"; safety net: {', '.join(map(str, held))}"
        by_hand = [name for name, z in (out.get("zones") or {}).items() if isinstance(z, dict) and z.get("override")]
        return text + (f"; set by hand: {', '.join(by_hand)}" if by_hand else "")

    def devices():
        ex, parts = out.get("extras") or {}, []
        for name, block, show in (("cooling", ex.get("cooling"), ("active", "hvac", "supply", "blocked", "reason")),
                                  ("water", ex.get("boiler"), ("sp", "reason", "allowed")), ("boost", (ex.get("dhw") or {}).get("boost"), ("on", "reason")),
                                  ("fan", ex.get("fan"), ("level", "reason")), ("blinds", ex.get("blinds"), ("position", "reason")),
                                  ("car", ex.get("ev"), ("reason", "amps_now", "error")),
                                  ("battery", {**((out.get("battery") or {}).get("now") or {}), "error": (out.get("battery") or {}).get("error")},
                                   ("power_w", "reason", "error"))):
            told = [f"{k} {block[k]}" for k in show if isinstance(block, dict) and block.get(k) not in (None, "")]
            if told:
                parts.append(f"{name}: {', '.join(told)}")
        return "devices: " + "; ".join(parts) if parts else None

    def health():
        checks = [c for c in (out.get("health") or {}).get("checks") or [] if c.get("status") not in ("ok", "info", None)]
        return f"health: level {(out.get('health') or {}).get('level')}; " + (
            "; ".join(f"[{c['status']}] {c.get('id')}{': ' + str(c['detail']) if c.get('detail') else ''}" for c in checks) or "nothing to report")

    if out.get("error"):
        lines.append(f"plan: FAILED: {out['error']}")
    else:
        for part in (read, heat, plan, devices, health):
            tell(part)
    if seconds is not None:
        lines.append(f"round took {_n(seconds)} s")
    return lines


def wrote_lines(wrote):
    """What went to the devices, what was left alone and what failed."""
    wrote = wrote or {}
    sent = {k: v for k, v in wrote.items() if k not in ("wrote", "reason", "errors", "skipped") and v not in (None, {}, [])}
    lines = [f"wrote: {'yes' if wrote.get('wrote') else 'no'}{', ' + str(wrote['reason']) if wrote.get('reason') else ''}"
             + (": " + json.dumps(sent, default=str, ensure_ascii=False) if sent else "")]
    if wrote.get("skipped"):
        lines.append("left alone: " + ", ".join(map(str, wrote["skipped"])))
    return lines + [f"write failed: {k}: {v}" for k, v in (wrote.get("errors") or {}).items()]


# ------------------------------------------------------------------ names
def redact(x, keys=SECRET):
    """Without what stands under a secret key."""
    if isinstance(x, dict):
        return {k: GONE if str(k) in keys and v not in (None, "", [], {}) else redact(v, keys) for k, v in x.items()}
    return [redact(v, keys) for v in x] if isinstance(x, (list, tuple, set)) else x


class Names:
    """Rooms and entities as numbers (``Room 2``, ``sensor.e3``), the same number for the same thing everywhere. With
    ``keep`` they keep their own name. ``people``: names that always become a number."""

    def __init__(self, rooms, keep=False, people=()):
        self.keep, self.entities, names = keep, {}, {}
        for i, who in enumerate(people, 1):
            if str(who or "").strip():
                names.setdefault(str(who), f"Person {i}")
        for i, room in enumerate([] if keep else rooms, 1):
            for text in (str(room.get("name") or ""), slug(room.get("name"))):
                if text.strip():
                    names.setdefault(text, f"Room {i}" if text == str(room.get("name")) else f"room_{i}")
        words = sorted(names, key=len, reverse=True)
        self.words = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)", re.I) if words else None
        self.lower = {}
        for text, number in names.items():
            self.lower.setdefault(text.lower(), number)

    def _entity(self, m):
        kind, name = m.groups()
        if kind not in DOMAINS:
            return m.group(0)
        if kind not in PEOPLE:
            if self.keep:
                return self.entities.setdefault(m.group(0), m.group(0))
            # HeatMind's own entities have fixed names; everything else can hold a name or an address
            if name.startswith("mpc_heating_") and not (self.words and self.words.search(name.replace("_", " "))):
                return m.group(0)
        return self.entities.setdefault(m.group(0), f"{kind}.e{len(self.entities) + 1}")

    def text(self, value):
        for rx, instead in SCRUB:
            value = rx.sub(instead, value)
        value = ENTITY.sub(self._entity, value)
        return self.words.sub(lambda m: self.lower[m.group(0).lower()], value) if self.words else value

    def __call__(self, x):
        if isinstance(x, str):
            return self.text(x)
        if isinstance(x, dict):
            return {self.text(str(k)): self(v) for k, v in x.items()}
        return [self(v) for v in x] if isinstance(x, (list, tuple, set)) else x


# ------------------------------------------------------------------ the facts and the report
def _pick(d, keys):
    d = d or {}
    return {k: d.get(k) for k in keys if k in d}


def series(week):
    """{series: how much of it arrived, and its range} of the week the fit learns from."""
    import numpy as np
    out = {}
    for key, values in (week or {}).items():
        try:
            v = np.asarray(values, float)
        except (TypeError, ValueError):
            continue
        if key == "grid" or v.ndim != 1 or not len(v):
            continue
        ok = v[np.isfinite(v)]
        out[key] = {"arrived": round(len(ok) / len(v), 3)}
        if len(ok):
            out[key] |= {"low": round(float(ok.min()), 2), "middle": round(float(np.median(ok)), 2), "high": round(float(ok.max()), 2)}
    return out


def facts(eng, data, entry, state_of, versions=None, anonymise=True, people=()):
    """Everything needed to answer an issue. ``eng`` may be None (not loaded: only its settings), ``data`` is what the last
    round left ({plan, wrote, ...}), ``entry`` the settings, ``state_of(entity_id)`` its (state, attributes) or None."""
    data, plan = data or {}, (data or {}).get("plan") or {}
    house, act = getattr(eng, "house", None) or {}, getattr(eng, "_act", None) or {}
    stored = {**(entry.get("data") or {}), **(entry.get("options") or {})}
    cfg = eng._with_units(eng._effective_cfg()) if eng is not None else stored
    out = {
        "versions": versions or {},
        "entry": entry,
        "installation": sources.system(cfg),
        "heat": {"ways": sources.methods(cfg), "now": getattr(eng, "_source_now", None), "fuel_price": getattr(eng, "_fuel_price", None)},
        "house": {"rooms": [_pick(r, ("id", "name", "floor", "climate", "sensor")) for r in house.get("rooms", [])],
                  "zones": len(house.get("zones", [])), "uncontrolled": len(house.get("uncontrolled", []))},
        "cycle": {"wrote": data.get("wrote"), "waiting_for_entities": data.get("waiting_for_entities"),
                  "error": plan.get("error"), "seconds": act.get("cycle_s")},
        "health": _pick(plan.get("health") or {}, ("level", "checks", "entities", "next")),
        "model": _pick(plan.get("model") or {}, ("fit_time", "reason", "last_attempt", "val", "plant_info")),
        "week": series(getattr(eng, "_week", None)),
        "trust": plan.get("trust"),
        "learning": _pick(plan.get("learning") or {}, ("solar_g", "master_margin", "info")),
        "outlook": _pick(act.get("outlook") or {}, ("cold_snap", "heatwave", "price_stress", "mild", "seconds", "error")),
        "log": [f"{time.strftime('%m-%d %H:%M', time.localtime(t))} {'' if level == 'info' else level.upper() + ' '}{text}"
                for t, level, text in list(act.get("debug") or [])],
    }
    names = Names(house.get("rooms") or stored.get("rooms") or [], keep=not anonymise, people=people)
    out = names(redact(json.loads(json.dumps(out, default=str))))
    for part in ("data", "options"):
        if isinstance(out["entry"].get(part), dict):
            out["entry"][part].pop("name", None)
    entities = {}
    for entity_id, shown in list(names.entities.items()):
        got = state_of(entity_id)
        if got is None:
            entities[shown] = {"state": "missing"}
            continue
        state, attributes = got
        try:
            value = round(float(state), 3)
        except (TypeError, ValueError):
            value = state if state in PLAIN else "text"
        entities[shown] = {"state": value, **_pick(attributes or {}, ("unit_of_measurement", "device_class", "state_class", "hvac_action"))}
    return {**out, "entities": entities}


def report(found, limit=CLIP):
    """``facts`` as one text to paste. When it gets too long the oldest lines of the log go first."""
    one = lambda v: json.dumps(v, ensure_ascii=False, separators=(", ", ": "), default=str)
    lines = ["HeatMind debug report", "versions: " + one(found.get("versions")), ""]
    for key in ("installation", "heat", "cycle", "model", "trust", "learning", "outlook", "house"):
        lines.append(f"{key}: {one(found.get(key))}")
    health = found.get("health") or {}
    lines += ["", f"## Health (level {health.get('level')})"]
    lines += [f"[{c.get('status')}] {c.get('title')}{': ' + str(c['detail']) if c.get('detail') else ''}" for c in health.get("checks") or []]
    lines += ["", "## Entities"] + [f"{e.get('role')}: {e.get('entity') or '-'} ({e.get('status')})" for e in health.get("entities") or []]
    lines += [f"{k}: {one(v)}" for k, v in (found.get("entities") or {}).items()]
    lines += ["", "## The week it learns from"] + [f"{k}: {one(v)}" for k, v in (found.get("week") or {}).items()]
    lines += ["", "## Settings"]
    for part in ("data", "options"):
        lines += [f"{k}: {one(v)}" for k, v in ((found.get("entry") or {}).get(part) or {}).items() if v not in (None, "", [], {})]
    head, log = "\n".join(lines), list(found.get("log") or [])
    if len(head) > limit * 2 // 3:
        head = head[:limit * 2 // 3] + "\n(the rest of the settings is left out)"
    room, keep = limit - len(head) - 200, len(log)
    for i, line in enumerate(reversed(log)):
        room -= len(line) + 1
        if room < 0:
            keep = i
            break
    left = len(log) - keep
    title = f"## Log ({keep} lines" + (f"; {left} older ones are only in the diagnostics file" if left else "") + ")"
    return "\n".join(["```text", head.replace("```", "'''"), "", title] + [x.replace("```", "'''") for x in log[left:]] + ["```", ""])
