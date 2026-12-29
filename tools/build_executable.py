"""Build one frozen program (replay, MCP server or the whole app) for the current operating system."""
import argparse
import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=root / "dist" / "executable")
    parser.add_argument("--work", type=Path, default=root / "build" / "executable")
    parser.add_argument("--kind", choices=["replay", "mcp", "app"], default="replay")
    parser.add_argument("--boptest-lib", type=Path, help="folder with libgfortran.so.4 for the BOPTEST buildings (app, Linux)")
    args = parser.parse_args()
    try:
        from PyInstaller.__main__ import run
    except ImportError:
        raise SystemExit("Install the build dependency with: pip install -e '.[executables]'")
    if args.kind in ("mcp", "app"):
        try:
            __import__("fmpy")
        except ImportError:
            raise SystemExit("Install the build dependencies with: pip install -e '.[executables,bench]'")
    args.dist.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    separator = os.pathsep
    name = f"moprecont-{args.kind}"
    entry = root / "bench" / {"replay": "app.py", "mcp": "mcp_app.py", "app": "desktop_app.py"}[args.kind]
    command = [
        "--noconfirm", "--clean", "--onedir" if args.kind == "app" else "--onefile", "--console",
        "--name", name,
        "--distpath", str(args.dist.resolve()),
        "--workpath", str(args.work.resolve()),
        "--specpath", str(args.work.resolve()),
        "--paths", str(root / "src"), "--paths", str(root),
        "--add-data", f"{root / 'bench' / 'data'}{separator}bench/data",
    ]
    if args.kind in ("mcp", "app"):
        command += ["--hidden-import", "certifi", "--collect-data", "certifi"]       # these two download buildings
    if args.kind in ("replay", "app"):
        command += ["--add-data", f"{root / 'bench' / 'replay_live.html'}{separator}bench",
                    "--add-data", f"{root / 'bench' / 'answers.js'}{separator}bench"]                # a page asks for it
    if args.kind in ("mcp", "app"):
        command += ["--hidden-import", "fmpy"]
    if args.kind == "app":
        from bench.extensions import packages
        from bench.runtime import MODULES
        pages = root / "bench" / "web" / "heatmind-dashboard.js"
        if not pages.is_file():
            raise SystemExit("Fetch the HeatMind pages first: python -m bench.get_dashboard")
        command += ["--add-data", f"{root / 'bench' / 'app.html'}{separator}bench",
                    "--add-data", f"{root / 'bench' / 'houses.html'}{separator}bench",
                    "--add-data", f"{root / 'bench' / 'library.html'}{separator}bench",
                    "--add-data", f"{root / 'bench' / 'whatif.html'}{separator}bench",
                    "--add-data", f"{root / 'bench' / 'settings.html'}{separator}bench",
                    "--add-data", f"{root / 'bench' / 'moments.html'}{separator}bench",
                    "--add-data", f"{root / 'bench' / 'help.js'}{separator}bench",
                    "--add-data", f"{pages}{separator}bench/web"]
        for module in MODULES.values():
            command += ["--hidden-import", module]
        for name, distribution, package in packages():               # the extensions that are installed here come along
            print(f"with the extension {name}: {distribution}")
            command += ["--collect-all", package, "--copy-metadata", distribution]
        for library in sorted(args.boptest_lib.glob("*.so*")) if args.boptest_lib else []:
            command += ["--add-data", f"{library.resolve()}{separator}boptest-lib"]
        for unused in ("tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "notebook"):
            command += ["--exclude-module", unused]
    run(command + [str(entry)])
    folder = args.dist.resolve() / name if args.kind == "app" else args.dist.resolve()
    executable = folder / (name + (".exe" if os.name == "nt" else ""))
    if not executable.is_file():
        raise SystemExit(f"Expected executable was not created: {executable}")
    print(executable)
    return 0


if __name__ == "__main__":
    sys.exit(main())
