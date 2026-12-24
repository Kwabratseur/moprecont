"""Watch a real house: the page data of a HeatMind in Home Assistant, read-only.

The app only ever reads. It takes the two files HeatMind publishes (``/local/house/mpc.json`` and
``live.json``) and, with an access token, the states the controls show. There is no code here that
sends anything to Home Assistant, so the app cannot change a real house. Address and token stay in
one file on this computer that only its user can read. With a token it can also read the history of the
sensors HeatMind uses, to look further back than the two days HeatMind keeps itself.
"""
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

FILES = ("mpc.json", "live.json", "states.json")
MODEL = "model.json"                       # for a starting point only: no page reads it
DAY = 86400
LIMIT = 32 << 20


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
        self.timeout = timeout
        self.opener = urllib.request.build_opener(_NoRedirect)
        self.cfg = self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            return {"url": clean_url(cfg["url"]), "token": str(cfg.get("token") or "")}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def status(self):
        """Where the app looks; never the token itself."""
        return {"connected": self.cfg is not None, "url": self.cfg["url"] if self.cfg else None,
                "token": bool(self.cfg and self.cfg["token"])}

    def _get(self, cfg, path, auth=False):
        request = urllib.request.Request(cfg["url"] + path, headers={"Accept": "application/json"})
        if auth:
            request.add_header("Authorization", "Bearer " + cfg["token"])
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                body = response.read(LIMIT + 1)
        except urllib.error.HTTPError as exc:
            with exc:
                if exc.code in (401, 403):
                    raise HAError("Home Assistant does not accept this token") from None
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
        cfg = {"url": clean_url(raw.get("url")), "token": token.strip()}
        if raw.get("keep") is True and not cfg["token"] and self.cfg and self.cfg["token"]:
            if cfg["url"] != self.cfg["url"]:                       # never send the stored token to another address
                raise HAError("this is another address: fill in the access token again")
            cfg["token"] = self.cfg["token"]
        plan = self._get(cfg, "/local/house/mpc.json")
        if not isinstance(plan, dict) or not plan.get("zones"):
            raise HAError("HeatMind has not published a plan yet")
        if cfg["token"]:
            self._get(cfg, "/api/", auth=True)
        fd = os.open(self.path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        os.replace(self.path + ".tmp", self.path)
        self.cfg = cfg
        return self.status()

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
        try:
            os.remove(self.path)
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
