"""Thread-safe in-memory sliding-window rate limiter (no external Redis needed).

Designed for single-instance deployments (e.g., Render web service).
Prunes expired buckets lazily to bound memory usage.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from backend.exceptions import RateLimitError


class SlidingWindowRateLimiter:
    """Enforces at most ``max_requests`` per ``window_seconds`` for each key."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self._max_requests = max(1, max_requests)
        self._window = max(1.0, window_seconds)
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._last_prune = time.monotonic()

    def _prune_stale(self, now: float) -> None:
        cutoff = now - self._window
        stale_keys = [
            key for key, events in self._buckets.items() if not events or events[-1] <= cutoff
        ]
        for key in stale_keys:
            self._buckets.pop(key, None)
        self._last_prune = now

    def check(self, key: str, label: str = "requests") -> None:
        """Record a hit for ``key`` or raise ``RateLimitError`` if over quota."""
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            if now - self._last_prune > self._window * 2:
                self._prune_stale(now)

            events = self._buckets.setdefault(key, deque())
            while events and events[0] <= cutoff:
                events.popleft()

            if len(events) >= self._max_requests:
                retry_after = max(1, int(events[0] + self._window - now) + 1)
                raise RateLimitError(
                    f"Rate limit exceeded for {label}. Please wait {retry_after}s and retry."
                )

            events.append(now)
