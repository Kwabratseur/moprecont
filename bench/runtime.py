"""Subprocess commands that work both from Python and a frozen executable."""
import sys

INTERNAL_REPLAY = "--internal-replay"


def replay_command(args):
    prefix = ([sys.executable, INTERNAL_REPLAY] if getattr(sys, "frozen", False)
              else [sys.executable, "-m", "bench.replay"])
    return prefix + list(args)
