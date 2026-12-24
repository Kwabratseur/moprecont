"""Who else than the app itself may use the MCP server, and for what.

The app has a key of its own (``mcp_token``) that only works on this computer. An assistant, such as Claude Code, an
editor or Home Assistant, gets another one: it can be off, only read, or also start tests, and be replaced at any time.
``access.json`` holds the choice; the server reads it at every request, so a change counts at once.
"""
import copy
import ipaddress
import json
import os
import secrets
import threading
from pathlib import Path

from bench.mcp_common import token_file

REACH = ("computer", "network")
DEFAULT = {"on": False, "reach": "computer", "port": 8766, "run": True, "names": False, "key": ""}
SHARED = ipaddress.ip_network("100.64.0.0/10")              # addresses of a private network such as Tailscale


class AccessError(ValueError):
    pass


def check(raw):
    """The choice, complete and checked."""
    if not isinstance(raw, dict) or set(raw) - set(DEFAULT):
        raise AccessError("unknown setting")
    out = {**DEFAULT, **raw}
    if any(not isinstance(out[k], bool) for k in ("on", "run", "names")):
        raise AccessError("on, run and names must be true or false")
    if out["reach"] not in REACH:
        raise AccessError("reach must be computer or network")
    if isinstance(out["port"], bool) or not isinstance(out["port"], int) or not 1024 <= out["port"] <= 65535:
        raise AccessError("the port must be a number from 1024 to 65535")
    if not isinstance(out["key"], str) or out["key"] and len(out["key"]) < 32:
        raise AccessError("the key is not valid")
    return out


class Access:
    def __init__(self, data_dir):
        self.path = token_file(data_dir).with_name("access.json")
        self.lock = threading.Lock()
        self.seen, self.value = None, dict(DEFAULT)

    def now(self):
        """The choice as it is in the file; nobody else gets in when the file cannot be read."""
        with self.lock:
            try:
                info = os.stat(self.path)
                seen = (info.st_mtime_ns, info.st_size, info.st_ino)
                if seen != self.seen:
                    self.value, self.seen = check(json.loads(self.path.read_text(encoding="utf-8"))), seen
            except FileNotFoundError:
                self.value, self.seen = dict(DEFAULT), None
            except (OSError, ValueError):
                self.value, self.seen = dict(DEFAULT), None
            return copy.copy(self.value)

    def save(self, changes, new_key=False):
        """Change some of it. The first time somebody gets in there is a key; ``new_key`` locks out who had the old one."""
        if not isinstance(changes, dict) or "key" in changes:
            raise AccessError("unknown setting")
        value = check({**self.now(), **changes})
        if new_key or value["on"] and not value["key"]:
            value["key"] = secrets.token_urlsafe(32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        draft = str(self.path) + ".tmp"
        with os.fdopen(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
            json.dump(value, fh)
        os.replace(draft, self.path)
        return self.now()


def on_this_computer(address):
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
        return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback
    except ValueError:
        return False


def at_home(address):
    """An address of a home network, or of a private network such as Tailscale: never one of the internet."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback or ip.is_private or ip.is_link_local or (ip.version == 4 and ip in SHARED)


def app_file(data_dir):
    """Where the running app says at which address it is."""
    return Path(data_dir).expanduser().resolve() / "app.json"
