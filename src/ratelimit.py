"""
ratelimit.py — in-process request limiting for the public API.

WHY THIS EXISTS
---------------
/api/ask is open to anyone once the Space is public, and every call spends
from a shared, small budget: the Groq free tier allows 100 requests per day
for the whole deployment. One question costs TWO Groq calls — the query
rewrite and the generation — so the real ceiling is about 50 questions a day
for every visitor combined. A refusal costs one, because it short-circuits
before generation.

Without a limit, a single visitor holding down enter exhausts the day's
quota in under a minute and everyone else gets a 500.

TWO LIMITS, FOR TWO DIFFERENT THREATS
-------------------------------------
1. Per-client, so one person cannot monopolise the service. The key is the
   caller's IP, which behind a proxy comes from X-Forwarded-For — and a
   client can put anything it likes in that header. So this limit is a
   courtesy fence for honest traffic, not a security control.

2. A global daily budget, which is the real protection. It cannot be
   spoofed, because it counts every answered question regardless of who
   asked. It is what stops the quota being drained.

Deliberately in-process: no Redis, no extra dependency. The Space runs one
container with one worker, so a dict is the correct amount of machinery.
If this ever runs multiple workers, each gets its own counters and the
effective limits multiply — at which point this needs shared state.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque


def _env_int(name: str, default: int) -> int:
    """Read a positive int from the environment, falling back on nonsense."""
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


# Tunable from the Space's settings without a code change.
PER_IP_REQUESTS = _env_int("RATE_LIMIT_PER_IP", 10)
PER_IP_WINDOW_S = _env_int("RATE_LIMIT_WINDOW_S", 300)      # 5 minutes
DAILY_BUDGET    = _env_int("RATE_LIMIT_DAILY", 40)          # ~80 Groq calls
DAY_S = 24 * 60 * 60


class RateLimitExceeded(Exception):
    """Raised when a request must be refused. `retry_after` is in seconds."""

    def __init__(self, detail: str, retry_after: int, scope: str):
        super().__init__(detail)
        self.detail = detail
        self.retry_after = max(1, int(retry_after))
        self.scope = scope          # "ip" or "global"


class RateLimiter:
    """Sliding window per client, plus a rolling 24-hour global budget."""

    def __init__(
        self,
        per_ip: int = PER_IP_REQUESTS,
        window_s: int = PER_IP_WINDOW_S,
        daily: int = DAILY_BUDGET,
    ):
        self.per_ip = per_ip
        self.window_s = window_s
        self.daily = daily
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._day: deque[float] = deque()
        self._lock = threading.Lock()

    # ── internals ───────────────────────────────────────────────────
    @staticmethod
    def _trim(stamps: deque[float], cutoff: float) -> None:
        while stamps and stamps[0] <= cutoff:
            stamps.popleft()

    def _sweep(self, now: float) -> None:
        """Drop clients that have gone quiet, so the dict cannot grow forever."""
        stale = [ip for ip, s in self._hits.items()
                 if not s or s[-1] <= now - self.window_s]
        for ip in stale:
            del self._hits[ip]

    # ── public ──────────────────────────────────────────────────────
    def check(self, client: str) -> None:
        """Record one request, or raise RateLimitExceeded without recording."""
        now = time.time()
        with self._lock:
            self._trim(self._day, now - DAY_S)
            if len(self._day) >= self.daily:
                oldest = self._day[0]
                raise RateLimitExceeded(
                    "This demo shares one free Groq allowance, and today's "
                    "budget is spent. It refills gradually over the next 24 "
                    "hours — please try again later.",
                    retry_after=(oldest + DAY_S) - now,
                    scope="global",
                )

            stamps = self._hits[client]
            self._trim(stamps, now - self.window_s)
            if len(stamps) >= self.per_ip:
                raise RateLimitExceeded(
                    f"Too many questions in a short time — the limit is "
                    f"{self.per_ip} every {self.window_s // 60} minutes. "
                    f"Please wait a moment and try again.",
                    retry_after=(stamps[0] + self.window_s) - now,
                    scope="ip",
                )

            stamps.append(now)
            self._day.append(now)
            if len(self._hits) > 512:
                self._sweep(now)

    def snapshot(self) -> dict:
        """Current usage, for the health endpoint."""
        now = time.time()
        with self._lock:
            self._trim(self._day, now - DAY_S)
            return {
                "used_today": len(self._day),
                "daily_budget": self.daily,
                "tracked_clients": len(self._hits),
            }


def client_key(request) -> str:
    """
    Best-effort caller identity.

    Hugging Face terminates TLS in front of the container, so request.client
    is the proxy and the caller sits in X-Forwarded-For. The leftmost entry
    is conventionally the originating client — and is also attacker-
    controlled, which is exactly why the global budget above exists.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
