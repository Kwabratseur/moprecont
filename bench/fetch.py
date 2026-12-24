"""Downloads for the app and the bench: a server that is busy for a moment gets another try."""
import time
from urllib.error import HTTPError

WAITS = (2, 5, 15, 30)              # seconds before another try


def patiently(get):
    """What ``get()`` returns. Only an answer that says "busy" (429, 5xx) is worth waiting for: without a
    connection, or for a file that is not there, somebody would wait a minute for the same message."""
    for wait in WAITS:
        try:
            return get()
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            print(f"{exc}; again in {wait} s", flush=True)
            time.sleep(wait)
    return get()
