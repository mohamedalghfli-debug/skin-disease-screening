"""Short-lived result-image cache held in process memory only.

Lets the result page and the PDF show the screened image for a limited time after the
request. Nothing is written to disk; entries expire after the TTL, the oldest entries are
evicted beyond a fixed count, and everything disappears when the process stops.
"""
import threading
import time
from collections import OrderedDict


class ResultImageCache:
    def __init__(self, ttl_seconds, max_items, clock=time.monotonic):
        self.ttl = ttl_seconds
        self.max_items = max_items
        self._clock = clock
        self._items = OrderedDict()
        self._lock = threading.Lock()

    def _purge(self, now):
        for key in [k for k, (expires, _) in self._items.items() if expires <= now]:
            del self._items[key]
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def put(self, request_id, jpeg_bytes):
        if self.ttl <= 0 or self.max_items <= 0:
            return
        with self._lock:
            now = self._clock()
            self._items[request_id] = (now + self.ttl, jpeg_bytes)
            self._items.move_to_end(request_id)
            self._purge(now)

    def get(self, request_id):
        with self._lock:
            self._purge(self._clock())
            entry = self._items.get(request_id)
            return entry[1] if entry else None

    def __len__(self):
        with self._lock:
            self._purge(self._clock())
            return len(self._items)
