"""Build one frozen replay executable for the current operating system."""
import argparse
import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=root / "dist" / "executable")
    parser.add_argument("--work", type=Path, default=root / "build" / "executable")
    args = parser.parse_args()
    try:
        from PyInstaller.__main__ import run
    except ImportError:
        raise SystemExit("Install the build dependency with: pip install -e '.[executables]'")
    args.dist.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    separator = os.pathsep
    run([
        "--noconfirm", "--clean", "--onefile", "--console",
        "--name", "moprecont-replay",
        "--distpath", str(args.dist.resolve()),
        "--workpath", str(args.work.resolve()),
        "--specpath", str(args.work.resolve()),
        "--paths", str(root / "src"), "--paths", str(root),
        "--add-data", f"{root / 'bench' / 'replay_live.html'}{separator}bench",
        "--add-data", f"{root / 'bench' / 'data'}{separator}bench/data",
        str(root / "bench" / "app.py"),
    ])
    executable = args.dist.resolve() / ("moprecont-replay.exe" if os.name == "nt" else "moprecont-replay")
    if not executable.is_file():
        raise SystemExit(f"Expected executable was not created: {executable}")
    print(executable)
    return 0


if __name__ == "__main__":
    sys.exit(main())
