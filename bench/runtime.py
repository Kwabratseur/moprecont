"""Subprocess commands that work both from Python and a frozen executable."""
import os
import re
import ssl
import subprocess
import sys

INTERNAL_REPLAY = "--internal-replay"
INTERNAL_BOPTEST = "--internal-boptest"
INTERNAL_HOUSE = "--internal-house"
INTERNAL_MCP = "--internal-mcp"
INTERNAL_WHAT_IF = "--internal-what-if"
INTERNAL_EXTENSION = "--internal-extension"
MODULES = {INTERNAL_REPLAY: "bench.replay", INTERNAL_BOPTEST: "bench.run_boptest",
           INTERNAL_HOUSE: "bench.local_house", INTERNAL_MCP: "bench.mcp_server", INTERNAL_WHAT_IF: "bench.what_if"}


# where Linux distributions and macOS keep their certificates in one file; Fedora, Debian, openSUSE, Alpine and macOS
CERTIFICATES = ("/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/pki/tls/certs/ca-bundle.crt",
                "/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/ca-bundle.pem", "/etc/ssl/cert.pem")


def find_certificates(places=CERTIFICATES):
    """Make https work in a frozen program; returns the file it now uses, or None when nothing had to change.

    A frozen Python looks for certificates where the computer that built it keeps them (Ubuntu), and finds
    nothing on Fedora or a Mac. This computer's own file comes first, it can hold the user's own authority;
    the list inside the package is the last resort. The workers inherit the choice through the environment."""
    if os.name == "nt":                                     # Python asks Windows itself
        return None
    used = ssl.get_default_verify_paths()
    if used.cafile or used.capath and any(re.fullmatch(r"[0-9a-f]{8}\.\d+", name) for name in os.listdir(used.capath)):
        return None
    found = next((place for place in places if os.path.isfile(place)), None)
    if not found:
        try:
            import certifi
        except ImportError:
            return None
        found = certifi.where()
    os.environ["SSL_CERT_FILE"] = found
    return found


def _module_command(internal_flag, args):
    prefix = ([sys.executable, internal_flag] if getattr(sys, "frozen", False)
              else [sys.executable, "-m", MODULES[internal_flag]])
    return prefix + list(args)


def replay_command(args):
    return _module_command(INTERNAL_REPLAY, args)


def boptest_command(args):
    return _module_command(INTERNAL_BOPTEST, args)


def house_command(args):
    return _module_command(INTERNAL_HOUSE, args)


def what_if_command(args):
    return _module_command(INTERNAL_WHAT_IF, args)


def extension_command(module, args):
    """A module of an extension (bench/extensions.py) as a program of its own."""
    return ([sys.executable, INTERNAL_EXTENSION, module] if getattr(sys, "frozen", False) else [sys.executable, "-m", module]) + list(args)


def mcp_command(args):
    return _module_command(INTERNAL_MCP, args)


def new_group():
    """Popen arguments that give a worker its own process group, so it stops with all its children.

    Give every worker a ``stdin`` as well. The app waits on its own standard input for the window to close, and
    on Windows a new process that inherits a pipe somebody is reading hangs before its first line."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}
