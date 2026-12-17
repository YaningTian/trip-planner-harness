"""Small thread-safe TTL cache for validated provider responses."""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Hashable


class TTLCache:
    def __init__(self, max_entries: int = 128, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_entries = max_entries
        self.clock = clock
        self._items: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()

    def get_or_load(self, key: Hashable, ttl_seconds: float, loader: Callable[[], Any]) -> tuple[Any, bool]:
        now = self.clock()
        with self._lock:
            cached = self._items.get(key)
            if cached and cached[0] > now:
                self._items.move_to_end(key)
                return copy.deepcopy(cached[1]), True
            if cached:
                self._items.pop(key, None)

        # Do not hold the lock during network I/O. Failed loads are never cached.
        value = loader()
        with self._lock:
            self._items[key] = (self.clock() + ttl_seconds, copy.deepcopy(value))
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
        return value, False

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
