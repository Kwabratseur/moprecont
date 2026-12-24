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
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

VERSION = "v1.20.1"
SHA256 = "a50a734973f988203a10048e6c421c0311c8faa08f87e8ed7013cf8f2f96921e"
URL = "https://raw.githubusercontent.com/Kwabratseur/heatmind-dashboard/{version}/heatmind-dashboard.js"
NAME = "heatmind-dashboard.js"
WAITS = (2, 5, 15, 30)                         # seconds before another try, when the server is busy
TARGET = Path(__file__).resolve().parent / "web" / NAME


def digest(body):
    return hashlib.sha256(body).hexdigest()


def fetch(url):
    """The file at ``url``; a server that is busy or out of reach for a moment gets another try."""
    for wait in (*WAITS, None):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except (URLError, ConnectionError, TimeoutError) as exc:
            if wait is None or (isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429):
                raise
            print(f"{exc}; again in {wait} s", flush=True)
            time.sleep(wait)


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
        body = fetch(URL.format(version=VERSION))
        if digest(body) != SHA256:
            raise SystemExit(f"The download is not heatmind-dashboard {VERSION}: sha256 {digest(body)}")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    args.target.write_bytes(body)
    print(f"{args.target}: {args.source or VERSION}, {len(body)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
