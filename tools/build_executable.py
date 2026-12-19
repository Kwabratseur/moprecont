"""Build one frozen replay or MCP executable for the current operating system."""
import argparse
import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=root / "dist" / "executable")
    parser.add_argument("--work", type=Path, default=root / "build" / "executable")
    parser.add_argument("--kind", choices=["replay", "mcp"], default="replay")
    args = parser.parse_args()
    try:
        from PyInstaller.__main__ import run
    except ImportError:
        raise SystemExit("Install the build dependency with: pip install -e '.[executables]'")
    if args.kind == "mcp":
        try:
            __import__("fmpy")
        except ImportError:
            raise SystemExit("Install the MCP build dependencies with: pip install -e '.[executables,bench]'")
    args.dist.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    separator = os.pathsep
    name = f"moprecont-{args.kind}"
    entry = root / "bench" / ("app.py" if args.kind == "replay" else "mcp_app.py")
    command = [
        "--noconfirm", "--clean", "--onefile", "--console",
        "--name", name,
        "--distpath", str(args.dist.resolve()),
        "--workpath", str(args.work.resolve()),
        "--specpath", str(args.work.resolve()),
        "--paths", str(root / "src"), "--paths", str(root),
        "--add-data", f"{root / 'bench' / 'data'}{separator}bench/data",
    ]
    if args.kind == "replay":
        command += ["--add-data", f"{root / 'bench' / 'replay_live.html'}{separator}bench"]
    else:
        command += ["--hidden-import", "fmpy"]
    run(command + [str(entry)])
    executable = args.dist.resolve() / (name + (".exe" if os.name == "nt" else ""))
    if not executable.is_file():
        raise SystemExit(f"Expected executable was not created: {executable}")
    print(executable)
    return 0


if __name__ == "__main__":
    sys.exit(main())
