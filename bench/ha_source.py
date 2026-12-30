"""A real house: the page data of a HeatMind in Home Assistant, and its controls when you ask for that.

It takes the two files HeatMind publishes (``/local/house/mpc.json`` and ``live.json``) and, with an access
token, the states the controls show and the history of the sensors HeatMind uses, to look further back than the
two days HeatMind keeps itself. Address and token stay in one file on this computer that only its user can read.

Reading is all it does until the user switches the controls on (``allow``), which needs a token and holds for
that one address. ``call`` then passes on a change of one of HeatMind's own controls (``OWN``) or one of its
actions, and nothing else of Home Assistant: no lamp, no thermostat, no other integration. After a change it
reads the control back, because a request that was sent is not yet a house that follows. What was sent stays in
``home_assistant_changes.jsonl``. Only the pages of the app use it; an AI assistant has no tool for it.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

FILES = ("mpc.json", "live.json", "states.json")
MODEL = "model.json"                       # for a starting point only: no page reads it
DAY = 86400
LIMIT = 32 << 20
MARKER = "switch.mpc_heating_active"       # every HeatMind has it
# what the app may change: the controls HeatMind itself put into Home Assistant, the way Home Assistant changes them
OWN = re.compile(r"(switch|select|number|time)\.mpc_heating_[a-z0-9_]{1,100}")
SERVICES = {("switch", "turn_on"): None, ("switch", "turn_off"): None, ("switch", "toggle"): None, ("select", "select_option"): "option",
            ("number", "set_value"): "value", ("time", "set_value"): "time"}
# HeatMind's actions with the fields they take, and the commands its learning page sends
ACTIONS = {"refresh": (), "outlook_now": (), "fit_now": (), "restore_model": (), "learn_on": ("days",), "learn_off": (), "discover_house": (),
           "presence_control": ("away", "away_hours", "away_k", "predict"), "debug_report": ("anonymise",)}
ANSWERS = ("discover_house", "debug_report")            # the ones that are asked for what they find
READS = ("debug_report",)                               # changes nothing: also without the controls
COMMANDS = {"mpc_command": {"refit", "restore", "learn_on", "learn_off", "clear_override"}, "mpc_corr": {"scan", "accept", "reject", "reset"}}
SLOW = {"refresh": 60, "outlook_now": 120, "fit_now": 300}      # seconds: Home Assistant answers when it is done
KEEP_LINES = 200
# a house can have a home switch of its own (presence_override); that one too is changed in Home Assistant only
NOT_OURS = "this is not one of HeatMind's own controls: change it in Home Assistant"


class HAError(ValueError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the token to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


def clean_url(raw):
    if not isinstance(raw, str) or len(raw) > 300:
        raise HAError("the address is missing")
    raw = raw.strip()
    try:
        parts = urlsplit(raw if "://" in raw else "http://" + raw)
        port = parts.port
    except ValueError:
        raise HAError("this is not an address") from None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query or parts.fragment:
        raise HAError("use an address like http://homeassistant.local:8123")
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}"


class HomeAssistant:
    def __init__(self, data_dir, timeout=10):
        self.path = os.path.join(data_dir, "homeassistant.json")
        self.changes = os.path.join(data_dir, "home_assistant_changes.jsonl")
        self.timeout, self.lock = timeout, threading.Lock()
        self.opener = urllib.request.build_opener(_NoRedirect)
        self.cfg = self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            token = str(cfg.get("token") or "")
            return {"url": clean_url(cfg["url"]), "token": token, "control": cfg.get("control") is True and bool(token)}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def status(self):
        """Where the app looks; never the token itself."""
        return {"connected": self.cfg is not None, "url": self.cfg["url"] if self.cfg else None,
                "token": bool(self.cfg and self.cfg["token"]), "control": bool(self.cfg and self.cfg["control"])}

    def _get(self, cfg, path, auth=False, body=None, timeout=None):
        """Read ``path``; with a ``body`` it is a change, and only ``call`` and ``command`` have one."""
        request = urllib.request.Request(cfg["url"] + path, headers={"Accept": "application/json"})
        if body is not None:
            request.data = json.dumps(body).encode()
            request.add_header("Content-Type", "application/json")
        if auth:
            request.add_header("Authorization", "Bearer " + cfg["token"])
        try:
            with self.opener.open(request, timeout=timeout or self.timeout) as response:
                body = response.read(LIMIT + 1)
        except urllib.error.HTTPError as exc:
            with exc:
                if exc.code in (401, 403):
                    raise HAError("Home Assistant does not accept this token" + (
                        " for this: it needs the token of an administrator" if body is not None else "")) from None
                if body is not None:
                    raise HAError(f"Home Assistant refused this (HTTP {exc.code})" if exc.code < 500 else
                                  f"Home Assistant could not do this (HTTP {exc.code}); its log says why") from None
                if exc.code == 404:
                    raise HAError(f"Home Assistant has no {path}: is HeatMind installed there?") from None
                raise HAError(f"Home Assistant answered with HTTP {exc.code}") from None
        except (OSError, ValueError) as exc:
            raise HAError(f"Home Assistant cannot be reached: {getattr(exc, 'reason', None) or exc}") from None
        if len(body) > LIMIT:
            raise HAError("the answer is too large")
        try:
            return json.loads(body)
        except ValueError:
            raise HAError(f"{path} is not JSON") from None

    def connect(self, raw):
        """Try address and token, and keep them only when they work."""
        if not isinstance(raw, dict):
            raise HAError("JSON object required")
        token = raw.get("token") or ""
        if not isinstance(token, str) or len(token) > 2000 or not token.isascii() or any(c.isspace() for c in token.strip()):
            raise HAError("this is not an access token")
        cfg = {"url": clean_url(raw.get("url")), "token": token.strip(), "control": False}      # another address or token: asked again
        if raw.get("keep") is True and not cfg["token"] and self.cfg and self.cfg["token"]:
            if cfg["url"] != self.cfg["url"]:                       # never send the stored token to another address
                raise HAError("this is another address: fill in the access token again")
            cfg.update(token=self.cfg["token"], control=self.cfg["control"])
        plan = self._get(cfg, "/local/house/mpc.json")
        if not isinstance(plan, dict) or not plan.get("zones"):
            raise HAError("HeatMind has not published a plan yet")
        if cfg["token"]:
            self._get(cfg, "/api/", auth=True)
        return self._save(cfg)

    def _save(self, cfg):
        fd = os.open(self.path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        os.replace(self.path + ".tmp", self.path)
        self.cfg = cfg
        return self.status()

    # ------------------------------------------------------------------ changing something, once that is allowed
    def allow(self, on):
        """Switch the controls of the real house on or off."""
        if not isinstance(on, bool):
            raise HAError("control is true or false")
        if self.cfg is None:
            raise HAError("not connected to Home Assistant")
        if on:
            if not self.cfg["token"]:
                raise HAError("this needs an access token")
            self._state(self.cfg, MARKER)
        return self._save({**self.cfg, "control": on})

    def _allowed(self):
        if self.cfg is None:
            raise HAError("not connected to Home Assistant")
        if not self.cfg["control"]:
            raise HAError("the controls of your real house are off: switch them on in Settings")
        return self.cfg

    def call(self, domain, service, data):
        """Change controls of HeatMind or start one of its actions. Returns what Home Assistant says they are now."""
        if not isinstance(data, dict) or not isinstance(domain, str) or not isinstance(service, str):
            raise HAError("domain, service and data are required")
        reads = domain == "mpc_heating" and service in READS
        cfg = self.cfg if reads and self.cfg and self.cfg["token"] else self._allowed()
        if domain == "mpc_heating":
            if service not in ACTIONS or set(data) - set(ACTIONS[service]) or any(not isinstance(v, (bool, int, float)) for v in data.values()):
                raise HAError(f"{domain}.{service[:40]} is not possible here")
            answers, path = service in ANSWERS, f"/api/services/mpc_heating/{service}"
            if reads:
                got = self._get(cfg, path + "?return_response", auth=True, body=data)
                return {"states": {}, "response": (got or {}).get("service_response") if isinstance(got, dict) else None}
            got = self._send(cfg, path + ("?return_response" if answers else ""), data,
                             {"what": f"mpc_heating.{service}", **({"to": data} if data else {})}, SLOW.get(service))
            return {"states": {}, **({"response": got["service_response"]} if answers and isinstance(got, dict) and "service_response" in got else {})}
        ids = data.get("entity_id")
        ids = [ids] if isinstance(ids, str) else ids
        field = SERVICES.get((domain, service), False)
        if field is False or not isinstance(ids, list) or not 1 <= len(ids) <= 40 or set(data) != {"entity_id", *([field] if field else [])}:
            raise HAError(NOT_OURS)
        for entity in ids:
            if not isinstance(entity, str) or not OWN.fullmatch(entity) or entity.split(".")[0] != domain:
                raise HAError(NOT_OURS)
        want = {"turn_on": "on", "turn_off": "off"}.get(service) if not field else data[field]
        if field and (isinstance(want, bool) or not isinstance(want, (str, int, float)) or len(str(want)) > 60):
            raise HAError(f"{field} is missing")
        before = {e: self._state(cfg, e) for e in ids}
        self._send(cfg, f"/api/services/{domain}/{service}", {"entity_id": ids, **({field: want} if field else {})}, None)
        now = {e: self._state(cfg, e) for e in ids}
        for entity in ids:
            self._log({"what": entity, "name": (now[entity].get("attributes") or {}).get("friendly_name"), "from": before[entity]["state"], "to": want, "now": now[entity]["state"], "ok": want is None or same(want, now[entity]["state"])})
        other = [e for e in ids if want is not None and not same(want, now[e]["state"])]
        if other:
            raise HAError(f"Home Assistant took the change, but {other[0]} is still {now[other[0]]['state']}")
        return {"states": now}

    def command(self, event, data):
        """A command of HeatMind's learning page; Home Assistant wants the token of an administrator for it."""
        cfg = self._allowed()
        if event not in COMMANDS or not isinstance(data, dict) or data.get("cmd") not in COMMANDS[event] or len(json.dumps(data)) > 1000 \
                or set(data) - {"cmd", "days", "zone", "appliance"} or any(not isinstance(v, (str, int, float)) for v in data.values()):
            raise HAError("this is not one of HeatMind's commands")
        self._send(cfg, "/api/events/" + event, data, {"what": f"{event}: {data['cmd']}", **({"to": {k: v for k, v in data.items() if k != "cmd"}} if len(data) > 1 else {})})
        return {"states": {}}

    def _state(self, cfg, entity):
        found = self._get(cfg, "/api/states/" + entity, auth=True)
        if not isinstance(found, dict) or not isinstance(found.get("state"), str):
            raise HAError(f"Home Assistant does not know {entity}")
        return found

    def _send(self, cfg, path, body, line, timeout=None):
        try:
            got = self._get(cfg, path, auth=True, body=body, timeout=timeout)
        except HAError as exc:
            self._log({**(line or {"what": ", ".join(body.get("entity_id") or [])}), "ok": False, "error": str(exc)})
            raise
        if line:
            self._log({**line, "ok": True})
        return got

    def _log(self, line):
        with self.lock:
            lines = [*self._lines(), json.dumps({"at": round(time.time()), **line}, ensure_ascii=False)][-KEEP_LINES:]
            fd = os.open(self.changes + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            os.replace(self.changes + ".tmp", self.changes)

    def _lines(self):
        try:
            with open(self.changes, encoding="utf-8") as fh:
                return fh.read().splitlines()
        except OSError:
            return []

    def last(self, n=8):
        """The last changes that were sent from this app, newest first."""
        out = []
        for line in reversed(self._lines()[-n:]):
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def check(self):
        """Whether Home Assistant answers now: how old its plan is, and whether it takes the token."""
        cfg = self.cfg
        if cfg is None:
            raise HAError("not connected to Home Assistant")
        plan = self._get(cfg, "/local/house/mpc.json")
        if not isinstance(plan, dict):
            raise HAError("HeatMind has not published a plan yet")
        if cfg["token"]:
            self._get(cfg, "/api/", auth=True)
        return {**self.status(), "generated": plan.get("generated"), "zones": len(plan.get("zones") or [])}

    def disconnect(self):
        self.cfg = None
        for path in (self.path, self.changes):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        return self.status()

    def file(self, name):
        """mpc.json, live.json, states.json or model.json of the connected house."""
        cfg = self.cfg
        if cfg is None:
            raise HAError("not connected to Home Assistant")
        if name != "states.json":
            return self._get(cfg, "/local/house/" + name)
        if not cfg["token"]:
            return {}
        return {s["entity_id"]: s for s in self._get(cfg, "/api/states", auth=True)
                if isinstance(s, dict) and isinstance(s.get("entity_id"), str)}

    def model(self):
        """The complete learned model, or None: a HeatMind before 1.49 does not publish it."""
        try:
            found = self.file(MODEL)
        except HAError:
            return None
        return found if isinstance(found, dict) and found.get("schema") == 1 else None

    def history(self, entities, end, days):
        """{entity: [(t, value or attributes)]} of the last ``days`` before ``end``, asked day by day until Home Assistant
        has nothing older. A thermostat comes with its attributes, everything else as a number with its unit."""
        cfg = self.cfg
        if cfg is None or not cfg["token"]:
            return {}
        stamp = lambda t: quote(datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds"), safe="")
        asked = {True: sorted({e for e in entities if e.startswith("climate.")}), False: sorted({e for e in entities if not e.startswith("climate.")})}
        out = {}
        for d in range(int(days)):
            begin, stop, got = end - (d + 1) * DAY, end - d * DAY, 0
            for climate, names in asked.items():
                if not names:
                    continue
                path = f"/api/history/period/{stamp(begin)}?end_time={stamp(stop)}&filter_entity_id={quote(','.join(names), safe='')}"
                answer = self._get(cfg, path + ("" if climate else "&minimal_response"), auth=True)
                for rows in answer if isinstance(answer, list) else []:
                    got += _collect(rows, climate, begin, out)
            if not got:
                break
        return {e: sorted(rows, key=lambda row: row[0]) for e, rows in out.items()}


def same(want, now):
    """Whether a control has the value that was asked: 24 and 24.0 are one number, 07:30 and 07:30:00 one time."""
    try:
        return abs(float(want) - float(now)) < 1e-6
    except (TypeError, ValueError):
        return str(want) == now or (str(want).count(":") == 1 and f"{want}:00" == now)


def _collect(rows, climate, begin, out):
    """Add the answer about one entity; returns how many changes happened after ``begin``."""
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict) or not isinstance(rows[0].get("entity_id"), str):
        return 0
    entity, scale, new = rows[0]["entity_id"], 1.0, 0
    unit = (rows[0].get("attributes") or {}).get("unit_of_measurement")
    if unit in ("kW", "MW"):
        scale = {"kW": 1e3, "MW": 1e6}[unit]
    for row in rows:
        try:
            t = datetime.fromisoformat(str(row.get("last_updated") or row.get("last_changed")).replace("Z", "+00:00")).timestamp()
        except ValueError:
            continue
        if climate:
            value = row.get("attributes") or {}
        elif row.get("state") in ("on", "off"):
            value = float(row["state"] == "on")
        else:
            try:
                value = float(row.get("state")) * scale
            except (TypeError, ValueError):
                value = None
        out.setdefault(entity, []).append((max(t, begin), value))
        new += t > begin
    return new
