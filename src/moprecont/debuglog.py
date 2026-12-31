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
LINE = 2000                    # characters of one line: a whole one fits, a runaway message does not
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
SAME = re.compile(r"\S+ \S+ (heat|devices|battery plan|health): (.*)")      # what a round always tells: once is enough while it stays the same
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
        usual = out.get("usual") or {}
        if usual.get("active"):
            text += f"; usual control, {usual.get('used_days')} of {usual.get('max_days')} days this month"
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
    sent = {k: v for k, v in wrote.items() if k not in ("wrote", "reason", "errors", "skipped", "battery_preview") and v not in (None, {}, [])}
    if isinstance(sent.get("battery_resent"), dict):
        sent["battery_resent"] = {k: v for k, v in sent["battery_resent"].items() if k != "t"}
    lines = [f"wrote: {'yes' if wrote.get('wrote') else 'no'}{', ' + str(wrote['reason']) if wrote.get('reason') else ''}"
             + (": " + json.dumps(sent, default=str, ensure_ascii=False) if sent else "")]
    preview = wrote.get("battery_preview")
    if isinstance(preview, dict) and preview.get("slots"):
        now = preview.get("now")
        lines.append("battery plan: " + ", ".join(map(str, preview["slots"])) + (f"; now slot {now + 1}" if isinstance(now, int) else ""))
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
        self.exact, self.lower = names, {}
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
        return self.words.sub(lambda m: self.exact.get(m.group(0)) or self.lower[m.group(0).lower()], value) if self.words else value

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
        "learning": _pick(plan.get("learning") or {}, ("solar_g", "sun_rooms", "master_margin", "info")),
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


def _short(x):
    """Numbers as a person writes them: 3.4453078462788596 is 3.445."""
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, dict):
        return {k: _short(v) for k, v in x.items()}
    return [_short(v) for v in x] if isinstance(x, (list, tuple)) else x


def _entity_lines(states, roles):
    """One line for each entity: its state, what kind of sensor it is and what HeatMind uses it for."""
    used, lines = {}, []
    for e in roles:
        status = e.get("status")
        what = f"{e.get('role')}{'' if status == 'ok' else f' [{status}]'}"
        if e.get("entity") in states:
            used.setdefault(e["entity"], {})[what] = True          # a dict: the same role twice is one
        else:
            lines.append(f"{e.get('entity') or '-'}: {what}")
    for name, now in states.items():
        text = " ".join(str(now[k]) for k in ("state", "unit_of_measurement") if now.get(k) is not None)
        kinds = [str(now[k]) for k in ("device_class", "state_class", "hvac_action") if now.get(k)]
        lines.append(f"{name}: {', '.join([text, *kinds])}{' - ' + ', '.join(used[name]) if name in used else ''}")
    return lines


def _log_part(log, room):
    """(the newest lines of the log that fit, how many older ones there are). What is the same as in the round before is left out,
    and what still held at the first line shown is told first."""
    told, new = {}, []
    for i, line in enumerate(log):
        m = SAME.match(line)
        if m and told.get(m[1]) == m[2]:
            continue
        if m:
            told[m[1]] = m[2]
        new.append((i, line))
    size, start = 0, len(new)
    while start and size + len(new[start - 1][1]) + 1 <= room:
        start -= 1
        size += len(new[start][1]) + 1
    if not start:
        return [line for _, line in new], 0
    held = {}
    for _, line in new[:start]:
        m = SAME.match(line)
        if m:
            held[m[1]] = line
    held = list(held.values())
    size += sum(len(line) + 1 for line in held)
    while start < len(new) and size > room:                      # make room for what still held
        size -= len(new[start][1]) + 1
        start += 1
    left = new[start][0] if start < len(new) else len(log)
    return (held if size <= room else []) + [line for _, line in new[start:]], left


def _sun_lines(sun):
    """The trial that learns which way the glass of every room looks (sunrooms.py)."""
    if not (sun or {}).get("rooms"):
        return []
    out = ["", f"## Sun per room (trial, steers nothing; until {sun.get('day')}, panels {json.dumps(sun.get('panels'))} x {sun.get('scale')})"]
    for r in sun["rooms"]:
        e = r.get("error")
        out.append(f"{r['room']}: looks {r['facing']} ({r['azimuth']}°), tilt {r['tilt']}°, sure {r['sure']:.0%}, {r['area_m2']} m²; learned {r['days']} days, "
                   f"judged {r['judged']} ({r['sunny']} sunny)" + (f": error {e['now']} °C now, {e['no_sun']} without sun, {e['panels']} like the panels, "
                                                                  f"{e['plane']} like this" if e else "") + f"; {r['verdict']}")
    return out


def report(found, limit=CLIP):
    """``facts`` as one text to paste, without what says nothing to a reader. When it gets too long the oldest lines of the log go first."""
    one = lambda v: json.dumps(_short(v), ensure_ascii=False, separators=(", ", ": "), default=str)
    learning = {k: {n: x for n, x in v.items() if n != "planned"} if isinstance(v, dict) else v for k, v in (found.get("learning") or {}).items() if k != "sun_rooms"}
    lines = ["HeatMind debug report", "versions: " + one(found.get("versions")), ""]
    for key, value in {**{k: found.get(k) for k in ("installation", "heat", "cycle", "model", "trust")}, "learning": learning,
                       "outlook": found.get("outlook"), "house": found.get("house")}.items():
        lines.append(f"{key}: {one(value)}")
    health = found.get("health") or {}
    lines += ["", f"## Health (level {health.get('level')})"]
    lines += [f"[{c.get('status')}] {c.get('title')}{': ' + str(c['detail']) if c.get('detail') else ''}" for c in health.get("checks") or []]
    lines += _sun_lines((found.get("learning") or {}).get("sun_rooms"))
    lines += ["", "## Entities"] + _entity_lines(found.get("entities") or {}, health.get("entities") or [])
    lines += ["", "## The week it learns from (how much arrived; low / middle / high)"]
    lines += [f"{k}: {v.get('arrived')}" + (f"; {v['low']} / {v['middle']} / {v['high']}" if "low" in v else "") for k, v in (found.get("week") or {}).items()]
    entry = found.get("entry") or {}
    lines += ["", "## Settings"]                                # what was changed later counts, so the first answer to the same question is left out
    lines += [f"{k}: {one(v)}" for k, v in {**(entry.get("data") or {}), **(entry.get("options") or {})}.items() if v not in (None, "", [], {})]
    head, log = "\n".join(lines), list(found.get("log") or [])
    if len(head) > limit * 2 // 3:
        head = head[:limit * 2 // 3] + "\n(the rest of the settings is left out)"
    head, log = head.replace("```", "'''"), [x.replace("```", "'''") for x in log]
    shown, left = _log_part(log, limit - len(head) - 300)
    title = f"## Log ({len(log) - left} lines; what stayed the same since the round before is not repeated" + (
        f"; {left} older ones are only in the diagnostics file" if left else "") + ")"
    return "\n".join(["```text", head, "", title, *shown, "```", ""])
