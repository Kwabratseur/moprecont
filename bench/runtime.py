"""Subprocess commands that work both from Python and a frozen executable."""
import sys

INTERNAL_REPLAY = "--internal-replay"
INTERNAL_BOPTEST = "--internal-boptest"


def _module_command(module, internal_flag, args):
    prefix = ([sys.executable, internal_flag] if getattr(sys, "frozen", False)
              else [sys.executable, "-m", module])
    return prefix + list(args)


def replay_command(args):
    return _module_command("bench.replay", INTERNAL_REPLAY, args)


def boptest_command(args):
    return _module_command("bench.run_boptest", INTERNAL_BOPTEST, args)
