"""What the tab Settings of the app shows and changes: Home Assistant, AI assistants (MCP) and the program itself."""
import json
import os
import re
import shutil
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

from bench.mcp_access import Access, AccessError

PAGES_VERSION = re.compile(r'__heatmindDashV\s*=\s*"([\d.]+)"')


class Settings:
    def __init__(self, data_dir, mcp_dir):
        self.data, self.mcp_dir = data_dir, mcp_dir
        self.path, self.access = os.path.join(data_dir, "settings.json"), Access(mcp_dir)
        self.pages = None

    # -------------------------------------------------------------- the program
    def program(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                raw = json.load(fh)
            slots = raw.get("slots")
        except (OSError, ValueError, AttributeError):
            slots = None
        return {"slots": slots if isinstance(slots, int) and not isinstance(slots, bool) and 1 <= slots <= cores() else None}

    def save_program(self, raw):
        """``slots``: how many simulated houses run at the same time, None for one less than there are cores."""
        slots = raw.get("slots")
        if set(raw) != {"slots"} or slots is not None and (isinstance(slots, bool) or not isinstance(slots, int) or not 1 <= slots <= cores()):
            raise AccessError(f"slots must be a number from 1 to {cores()}")
        with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"slots": slots}, fh)
        os.replace(self.path + ".tmp", self.path)
        return slots

    def pages_version(self, path):
        if self.pages is None:
            try:
                with open(path, encoding="utf-8") as fh:
                    found = PAGES_VERSION.search(fh.read())
                self.pages = found[1] if found else ""
            except OSError:
                self.pages = ""
        return self.pages

    # -------------------------------------------------------------- AI assistants
    def last_use(self):
        """What an assistant did last, and which program it was; None when there was none."""
        try:
            with open(Path(self.mcp_dir) / "mcp_audit.jsonl", "rb") as fh:
                fh.seek(max(0, os.fstat(fh.fileno()).st_size - 65_536))
                lines = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return None
        seen, who = None, None
        for line in reversed(lines):
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict) or not entry.get("via"):
                continue
            seen = seen or {"at": entry.get("ts"), "tool": None if entry.get("tool") == "initialize" else entry.get("tool")}
            if entry.get("tool") == "initialize":
                who = entry["via"]
                break
        return seen and {**seen, "who": who}

    def assistants(self, server, url):
        """The choice, where the server is and how a program starts it; never the key, that is asked separately."""
        choice = self.access.now()
        port = urlparse(url or "").port
        return {**{k: v for k, v in choice.items() if k != "key"}, "has_key": bool(choice["key"]), "running": bool(url), "managed": server is not None,
                "problem": server.problem if server is not None else None, "url": f"http://127.0.0.1:{port}/mcp" if port else None,
                "home_url": f"http://{home_address()}:{port}/mcp" if port and home_address() else None, "command": command(self.data), "last": self.last_use()}

    def save_assistants(self, raw, server, busy):
        """Counts at once. Only another port or reach needs a new server, and that has to wait for a test that runs."""
        before = self.access.now()
        self.access.save(raw)
        if server is not None and server.stale():
            if busy():
                self.access.save({k: before[k] for k in ("on", "reach", "port")})
                raise AccessError("a BOPTEST test is running; change this when it is done")
            return server.restart()
        return None


def cores():
    return max(1, os.cpu_count() or 1)


def home_address():
    """The address of this computer in the home network. Nothing is sent: the system only looks up which way it would go."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))                # an address that belongs to nobody
            found = s.getsockname()[0]
        except OSError:
            return None
    return None if found.startswith("127.") or found == "0.0.0.0" else found


def command(data_dir):
    """How another program starts the MCP server on standard input and output; None when that cannot be said."""
    if os.environ.get("APPIMAGE"):                      # it lives in a folder that is gone when the app closes
        return None
    tail = ["--data", str(data_dir), "--mcp"]
    if getattr(sys, "frozen", False):
        return [sys.executable, *tail]
    script = shutil.which("moprecont-app")
    return [script, *tail] if script else [sys.executable, "-m", "bench.desktop_app", *tail]
