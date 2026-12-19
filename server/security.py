"""Security helpers: session token, HttpOnly cookies, Origin/Host checks, CSP, rate limit."""

from __future__ import annotations

from collections import deque
import secrets
import time
from typing import Deque, Dict, Optional

SESSION_COOKIE_NAME = "neo_session"


def generate_session_token() -> str:
    """Generate a high-entropy URL-safe token (never log this value)."""
    return secrets.token_urlsafe(32)


def verify_token(candidate: Optional[str], expected: str) -> bool:
    if not candidate or not expected:
        return False
    return secrets.compare_digest(str(candidate), str(expected))


def is_allowed_origin(origin: Optional[str], port: int) -> bool:
    if not origin:
        return False
    return origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")


def is_allowed_host(host: Optional[str], port: int) -> bool:
    if not host:
        return False
    return host in (f"127.0.0.1:{port}", f"localhost:{port}")


def build_security_headers(port: int) -> Dict[str, str]:
    csp = (
        "default-src 'self'; "
        "img-src 'self' data: blob:; "
        f"connect-src 'self' ws://127.0.0.1:{port} ws://localhost:{port}; "
        "style-src 'self'; "
        "script-src 'self'; "
        "frame-ancestors 'none'"
    )
    return {
        "Content-Security-Policy": csp,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
    }


class SlidingWindowRateLimiter:
    """Per-second sliding window rate limiter for WebSocket commands."""

    def __init__(self, max_per_sec: int = 50) -> None:
        self._max = max(1, int(max_per_sec))
        self._timestamps: Deque[float] = deque()

    def allow(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        cutoff = t - 1.0
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self._max:
            return False
        self._timestamps.append(t)
        return True
