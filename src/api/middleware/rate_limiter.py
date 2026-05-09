"""
src/api/middleware/rate_limiter.py

Simple in-memory rate limiter using a sliding window counter.
For production scale (5M requests), replace with a Redis-backed
implementation (e.g. slowapi + redis-py).
"""

from __future__ import annotations

import time
from collections import defaultdict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from config import logger


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-IP sliding window rate limiter.

    Parameters
    ----------
    requests_per_minute : maximum allowed requests per IP per 60-second window
    """

    def __init__(self, app, requests_per_minute: int = 1000) -> None:
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.window_seconds = 60
        # {ip: [(timestamp, count), ...]}
        self._counters: dict[str, list[float]] = defaultdict(list)

    async def dispatch(self, request: Request, call_next):
        ip = request.client.host if request.client else "unknown"
        now = time.monotonic()

        # Prune old entries outside the window
        self._counters[ip] = [
            ts for ts in self._counters[ip]
            if now - ts < self.window_seconds
        ]

        if len(self._counters[ip]) >= self.requests_per_minute:
            logger.warning(f"Rate limit exceeded for IP {ip}")
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Too many requests. Please slow down.",
                    "retry_after_seconds": self.window_seconds,
                },
            )

        self._counters[ip].append(now)
        return await call_next(request)
