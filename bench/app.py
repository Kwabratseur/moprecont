"""Entry point for the standalone replay UI and its internal workers."""
import multiprocessing
import sys

from bench.runtime import INTERNAL_REPLAY, find_certificates


def main():
    multiprocessing.freeze_support()      # a replay worker starts this same executable
    find_certificates()
    if INTERNAL_REPLAY in sys.argv[1:]:
        from bench import replay
        sys.argv = [sys.argv[0], *[arg for arg in sys.argv[1:] if arg != INTERNAL_REPLAY]]
        return replay.main()
    from bench import serve
    return serve.main()


if __name__ == "__main__":
    sys.exit(main())
