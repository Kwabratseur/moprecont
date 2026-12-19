"""Minimal authenticated Streamable HTTP client for the local moprecont MCP server."""
import argparse
import json
import sys
import urllib.error
import urllib.request

from bench.mcp_common import DEFAULT_DATA, PROTOCOL_VERSION, load_token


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
        token = load_token(args.data)
    except RuntimeError as exc:
        parser.error(str(exc))
    common = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
        "MCP-Protocol-Version": PROTOCOL_VERSION,
    }

    def call(method, params, request_id=None):
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            message["id"] = request_id
        request = urllib.request.Request(args.url, data=json.dumps(message).encode(),
                                         headers=common, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=1250) as response:
                if response.status == 202:
                    return None
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return {"transportError": exc.code, "body": exc.read().decode(errors="replace")}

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
