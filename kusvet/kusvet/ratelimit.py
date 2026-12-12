"""Süreç içi kayan pencere hız sınırı.

Not: Her worker/instance kendi sayacını tutar. Birden çok instance çalıştırırken
gerçek sınır ≈ ayar × instance sayısıdır; sıkı sınır gerekiyorsa Redis'e taşıyın
veya önüne Cloud Armor / API gateway koyun.
"""
import threading
import time
from collections import defaultdict, deque


class SlidingWindow:
    def __init__(self, limit: int, window: float):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._last_gc = time.monotonic()

    def hit(self, key: str) -> float:
        """İzin verildiyse 0, değilse kaç saniye sonra tekrar denenebileceği."""
        if self.limit <= 0:
            return 0.0
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= now - self.window:
                q.popleft()
            if len(q) >= self.limit:
                return max(1.0, q[0] + self.window - now)
            q.append(now)
            if now - self._last_gc > 300:
                self._gc(now)
            return 0.0

    def _gc(self, now: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - self.window]:
            del self._hits[k]
        self._last_gc = now
