import os
import secrets
from pathlib import Path

PROTOCOL_VERSION = "2025-11-25"
PROTOCOL_VERSIONS = (PROTOCOL_VERSION, "2025-06-18")            # the older one differs in nothing this server uses
DEFAULT_DATA = os.environ.get("MOPRECONT_MCP_DIR") or str(Path.home() / ".moprecont" / "mcp")


def token_file(data_dir):
    return Path(data_dir).expanduser().resolve() / "mcp_token"


def server_file(data_dir):
    """Where the running app writes at which address its server is."""
    return token_file(data_dir).with_name("server.json")


def load_token(data_dir):
    try:
        token = token_file(data_dir).read_text().strip()
    except OSError as exc:
        raise RuntimeError("MCP token file is missing; start moprecont-mcp first") from exc
    if len(token) < 32:
        raise RuntimeError("MCP token file is invalid")
    return token


def ensure_token(data_dir):
    path = token_file(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        token = secrets.token_urlsafe(32)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(token + "\n")
    except FileExistsError:
        pass
    if os.name != "nt":
        os.chmod(path, 0o600)
    return load_token(data_dir)
