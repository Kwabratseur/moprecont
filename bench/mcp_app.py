"""Entry point for the frozen MCP server and its internal workers."""
import multiprocessing
import sys

from bench.runtime import INTERNAL_BOPTEST, INTERNAL_REPLAY, find_certificates


def main():
    multiprocessing.freeze_support()      # a replay worker starts this same executable
    find_certificates()
    if INTERNAL_REPLAY in sys.argv[1:]:
        from bench import replay
        sys.argv = [sys.argv[0], *[arg for arg in sys.argv[1:] if arg != INTERNAL_REPLAY]]
        return replay.main()
    if INTERNAL_BOPTEST in sys.argv[1:]:
        from bench import run_boptest
        sys.argv = [sys.argv[0], *[arg for arg in sys.argv[1:] if arg != INTERNAL_BOPTEST]]
        return run_boptest.main()
    from bench import mcp_server
    return mcp_server.main()


if __name__ == "__main__":
    sys.exit(main())
