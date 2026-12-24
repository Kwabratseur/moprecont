"""Tests that wait for their turn.

A replay uses every core it was given and there is one BOPTEST server, so of both kinds one runs at a time. What is
asked for meanwhile waits here and starts by itself, in order. The list lives as long as the app does."""
import threading
import uuid

MOST = 60


class QueueError(ValueError):
    pass


class Waiting:
    def __init__(self, free, start, failed=lambda item, error: None, every=1.0):
        """``free[kind]()`` tells whether that kind can start now, ``start[kind](order, name)`` starts it."""
        self.free, self.start, self.failed, self.every = free, start, failed, every
        self.items, self.lock, self.wake, self.thread, self.closed = [], threading.Lock(), threading.Event(), None, False

    def add(self, kind, orders):
        """Put [(order, name, what)] at the end; ``what`` is the case or the number of days, for the list."""
        if kind not in self.start:
            raise QueueError("unknown kind of test")
        with self.lock:
            if len(self.items) + len(orders) > MOST:
                raise QueueError(f"at most {MOST} tests can wait")
            fresh = [{"id": uuid.uuid4().hex[:12], "kind": kind, "name": name, "what": what, "order": order} for order, name, what in orders]
            self.items += fresh
            if self.thread is None and fresh:
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()
        self.wake.set()
        return [i["id"] for i in fresh]

    def remove(self, item=None):
        with self.lock:
            left = [i for i in self.items if item is not None and i["id"] != item]
            gone, self.items = len(self.items) - len(left), left
        return gone

    def list(self):
        with self.lock:
            return [{k: i[k] for k in ("id", "kind", "name", "what")} for i in self.items]

    def close(self):
        self.closed = True
        self.remove()
        self.wake.set()

    def _run(self):
        while True:
            self.wake.clear()
            for kind in self.start:
                with self.lock:
                    item = next((i for i in self.items if i["kind"] == kind), None)
                if item is None or self.closed or not self.free[kind]():
                    continue
                with self.lock:                                # it can be taken away while the question was out
                    if item not in self.items:
                        continue
                    self.items.remove(item)
                try:
                    self.start[kind](item["order"], item["name"])
                except Exception as exc:                       # the next one must not wait for ever
                    self.failed(item, str(exc) or type(exc).__name__)
            with self.lock:
                if not self.items or self.closed:
                    self.thread = None
                    return
            self.wake.wait(self.every)
