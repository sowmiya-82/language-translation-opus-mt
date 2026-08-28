"""Small thread-safe LRU cache for repeated translation requests.

Real traffic repeats itself (retries, polling clients, duplicated records), and a
cache hit turns a model call into a dictionary lookup.
"""

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any


@dataclass(frozen=True)
class CacheStats:
    size: int
    capacity: int
    hits: int
    misses: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0


class TranslationCache:
    def __init__(self, capacity: int = 2048):
        self._capacity = max(0, capacity)
        self._entries: OrderedDict[tuple, Any] = OrderedDict()
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    @property
    def enabled(self) -> bool:
        return self._capacity > 0

    def get(self, key: tuple) -> Any | None:
        if not self.enabled:
            return None

        with self._lock:
            if key not in self._entries:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return self._entries[key]

    def put(self, key: tuple, value: Any) -> None:
        if not self.enabled:
            return

        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                size=len(self._entries),
                capacity=self._capacity,
                hits=self._hits,
                misses=self._misses,
            )
