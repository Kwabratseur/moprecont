import argparse
import json
import sys
import threading
import urllib.error
import urllib.request

from bench.mcp_common import DEFAULT_DATA, PROTOCOL_VERSION, load_token


class MCPError(RuntimeError):
    pass


class MCPClient:
    def __init__(self, url, data_dir, timeout=1250):
        self.url = url
        self.timeout = timeout
        self.token = load_token(data_dir)
        self._request_id = 0
        self._lock = threading.Lock()

    def call(self, method, params=None, request_id=None, timeout=None, notify=False):
        message = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            if request_id is None:
                with self._lock:
                    self._request_id += 1
                    request_id = self._request_id
            message["id"] = request_id
        request = urllib.request.Request(
            self.url, data=json.dumps(message).encode(),
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
                "MCP-Protocol-Version": PROTOCOL_VERSION,
            }, method="POST",
        )
        try:
            with urllib.request.urlopen(
                    request, timeout=self.timeout if timeout is None else timeout) as response:
                if response.status == 202:
                    return None
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            raise MCPError(f"MCP HTTP {exc.code}: {body}") from None
        except urllib.error.URLError as exc:
            raise MCPError(f"MCP server is not reachable: {exc.reason}") from None
        except (OSError, ValueError) as exc:
            raise MCPError(f"MCP returned an invalid response: {exc}") from None
        if not isinstance(payload, dict):
            raise MCPError("MCP returned a non-object response")
        return payload

    def result(self, method, params=None, timeout=None):
        payload = self.call(method, params, timeout=timeout)
        if payload is None:
            raise MCPError("MCP returned no result")
        error = payload.get("error")
        if error is not None:
            message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
            raise MCPError(message)
        if "result" not in payload:
            raise MCPError("MCP response has no result")
        return payload["result"]

    def tool(self, name, arguments=None, timeout=None):
        result = self.result("tools/call", {
            "name": name, "arguments": arguments or {},
        }, timeout=timeout)
        if not isinstance(result, dict):
            raise MCPError("MCP tool returned an invalid result")
        if result.get("isError"):
            content = result.get("content")
            text = None
            if isinstance(content, list) and content and isinstance(content[0], dict):
                text = content[0].get("text")
            raise MCPError(text or "MCP tool failed")
        structured = result.get("structuredContent")
        if not isinstance(structured, dict):
            raise MCPError("MCP tool returned no structured content")
        return structured


def main(argv=None):
    parser = argparse.ArgumentParser(prog="moprecont-mcp-client")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--url", default="http://127.0.0.1:8766/mcp")
    parser.add_argument("method", choices=["initialize", "ping", "tools/list", "tools/call"])
    parser.add_argument("params", nargs="?", default="{}", help="JSON object for tools/call params")
    parser.add_argument("--initialized", action="store_true", help="send notifications/initialized after initialize")
    args = parser.parse_args(argv)
    try:
        params = json.loads(args.params)
        if not isinstance(params, dict):
            raise ValueError("params must be a JSON object")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        client = MCPClient(args.url, args.data)
    except RuntimeError as exc:
        parser.error(str(exc))

    def call(method, params, request_id=None):
        try:
            return client.call(method, params, request_id=request_id, notify=request_id is None)
        except MCPError as exc:
            return {"transportError": str(exc)}

    if args.method == "initialize":
        result = call("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "moprecont-mcp-client", "version": "1.0"},
        }, 1)
        print(json.dumps(result, indent=2))
        if args.initialized:
            call("notifications/initialized", {})
        return 0 if result and "result" in result else 1
    if args.method == "tools/call" and "name" not in params:
        parser.error("tools/call params must include name and optional arguments")
    result = call(args.method, params, 1)
    print(json.dumps(result, indent=2))
    return 0 if result and ("result" in result or "error" in result) else 1


if __name__ == "__main__":
    sys.exit(main())
