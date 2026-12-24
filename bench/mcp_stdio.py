"""The MCP server for a program that starts its own servers, such as the Claude app or an editor: ``moprecont-app --mcp``.

Such a program talks over standard input and output. This passes every message on to the server of the running app, with
the key and the rights of "AI assistants" in its settings. When the app is closed it runs a server of its own for as long
as it is needed: the tests in the library can then be read, but a question to the simulated house needs the app.
"""
import json
import sys
import threading
import urllib.error
import urllib.request

from bench.mcp_access import Access
from bench.mcp_common import PROTOCOL_VERSION, server_file

WAIT_S = 7300                                       # an official BOPTEST test can take two hours


class Bridge:
    def __init__(self, data_dir, start_server, out):
        self.data, self.start_server, self.out = data_dir, start_server, out
        self.access, self.version = Access(data_dir), PROTOCOL_VERSION
        self.own, self.stop_own = None, lambda: None
        self.lock, self.starting = threading.Lock(), threading.Lock()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(self, url, message, key):
        request = urllib.request.Request(url, json.dumps(message).encode(), {
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
            "Authorization": "Bearer " + key, "MCP-Protocol-Version": self.version})
        with self.opener.open(request, timeout=WAIT_S) as answer:
            body = answer.read()
        return json.loads(body) if body else None

    def _address(self):
        try:
            return json.loads(server_file(self.data).read_text(encoding="utf-8"))["url"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def ask(self, message):
        access = self.access.now()
        if not access["on"] or not access["key"]:
            raise RuntimeError("AI assistants are switched off in HeatMind Lab: Settings, AI assistants")
        for url in filter(None, (self._address(), self.own)):
            try:
                return self._post(url, message, access["key"])
            except urllib.error.HTTPError as exc:
                with exc:
                    if exc.code != 401:                       # 401: another program took this port, or an old address
                        raise RuntimeError(f"HeatMind Lab answered with HTTP {exc.code}") from None
            except urllib.error.URLError as exc:
                if not isinstance(exc.reason, ConnectionError):
                    raise RuntimeError(f"HeatMind Lab does not answer: {exc.reason}") from None
        with self.starting:
            if self.own is None:
                self.own, self.stop_own = self.start_server()
        if self.own is None:
            raise RuntimeError("the MCP server of HeatMind Lab does not start; see boptest.log in its folder")
        return self._post(self.own, message, access["key"])

    def say(self, answer):
        with self.lock:
            self.out.write(json.dumps(answer, ensure_ascii=False).encode() + b"\n")
            self.out.flush()

    def handle(self, message):
        wants = isinstance(message, dict) and "id" in message and "method" in message
        try:
            answer = self.ask(message)
            if wants and message["method"] == "initialize":
                self.version = ((answer or {}).get("result") or {}).get("protocolVersion") or self.version
        except (RuntimeError, OSError, ValueError) as exc:
            answer = {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32000, "message": str(exc)}} if wants else None
        if wants and answer is not None:
            self.say(answer)

    def run(self, source):
        busy = []
        try:
            for line in source:
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    self.say({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "this is not JSON"}})
                    continue
                if isinstance(message, dict) and message.get("method") == "tools/call":
                    busy = [t for t in busy if t.is_alive()] + [threading.Thread(target=self.handle, args=(message,), daemon=True)]
                    busy[-1].start()                                   # a long test does not hold up the rest
                else:
                    self.handle(message)
            for thread in busy:                                        # a short question asked just before the end still gets its answer
                thread.join(5)
        finally:
            self.stop_own()
        return 0


def main(data_dir, start_server):
    return Bridge(data_dir, start_server, sys.stdout.buffer).run(sys.stdin.buffer)
