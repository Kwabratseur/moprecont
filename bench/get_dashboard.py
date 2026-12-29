"""Fetch the HeatMind pages (Diorama and control) for the app.

    python -m bench.get_dashboard            the pinned release into bench/web/ (in the packages it is included)
    python -m bench.get_dashboard --from F   a local heatmind-dashboard.js, to try out a change there
    moprecont-app --get-pages                the pinned release into the app's own data folder

The app shows the same pages as Home Assistant. They live in their own repository, so the app takes
one released version of them and checks that it is exactly that file.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path
from urllib.request import urlopen

from bench.fetch import patiently

VERSION = "afca2312c1675cd63cde3eb5106e3a388e75bfe8"      # branch game of heatmind-dashboard; a release again before this joins main
SHA256 = "33101234f94d8b5df3ab717ff78f8a5348cfa16efbf5f9f5623a378aeb221061"
URL = "https://raw.githubusercontent.com/Kwabratseur/heatmind-dashboard/{version}/heatmind-dashboard.js"
NAME = "heatmind-dashboard.js"
TARGET = Path(__file__).resolve().parent / "web" / NAME


def digest(body):
    return hashlib.sha256(body).hexdigest()


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", type=Path, help="use this file instead of the pinned release")
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args(argv)
    if args.source:
        body = args.source.read_bytes()
        if not re.search(rb"window\.__HEATMAMD_PAGES\s*=", body):
            raise SystemExit(f"{args.source} is not a built heatmind-dashboard.js")
    else:
        if args.target.is_file() and digest(args.target.read_bytes()) == SHA256:
            print(f"{args.target} is already {VERSION}")
            return 0
        body = patiently(lambda: fetch(URL.format(version=VERSION)))
        if digest(body) != SHA256:
            raise SystemExit(f"The download is not heatmind-dashboard {VERSION}: sha256 {digest(body)}")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    args.target.write_bytes(body)
    print(f"{args.target}: {args.source or VERSION}, {len(body)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
