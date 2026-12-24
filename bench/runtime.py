"""Subprocess commands that work both from Python and a frozen executable."""
import os
import subprocess
import sys

INTERNAL_REPLAY = "--internal-replay"
INTERNAL_BOPTEST = "--internal-boptest"
INTERNAL_HOUSE = "--internal-house"
INTERNAL_MCP = "--internal-mcp"
MODULES = {INTERNAL_REPLAY: "bench.replay", INTERNAL_BOPTEST: "bench.run_boptest",
           INTERNAL_HOUSE: "bench.local_house", INTERNAL_MCP: "bench.mcp_server"}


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


def mcp_command(args):
    return _module_command(INTERNAL_MCP, args)


def new_group():
    """Popen arguments that give a worker its own process group, so it stops with all its children.

    Give every worker a ``stdin`` as well. The app waits on its own standard input for the window to close, and
    on Windows a new process that inherits a pipe somebody is reading hangs before its first line."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}
