"""API keys and a rate limit, as one middleware.

Keys: RECALLRADAR_API_KEYS holds the SHA-256 hashes of the allowed keys, separated by commas, so the server never stores
a key itself. Make a key with  python tools/make_api_key.py  (it prints the key for the caller and the hash for the server).
Without the variable the API stays open, which is meant only for trying it on your own computer.

Rate limit: RECALLRADAR_RATE_LIMIT requests per minute per key (or per address when the API is open), 60 by default.
Too many requests get 429 with Retry-After. The count lives in memory, so it is per server process.
/health and the documentation pages are always open.
"""
import hashlib
import hmac
import os
import threading
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

OPEN_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}
HEADER = "X-API-Key"


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class Guard(BaseHTTPMiddleware):
    def __init__(self, app, keys: set[str] | None = None, per_minute: int | None = None):
        super().__init__(app)
        env = os.environ.get("RECALLRADAR_API_KEYS", "")
        self.keys = keys if keys is not None else {k.strip().lower() for k in env.split(",") if k.strip()}
        self.per_minute = per_minute or int(os.environ.get("RECALLRADAR_RATE_LIMIT", "60"))
        self.seen: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allowed(self, key: str | None) -> bool:
        if not self.keys:
            return True
        if not key:
            return False
        h = key_hash(key)
        return any(hmac.compare_digest(h, k) for k in self.keys)

    def take(self, client: str) -> tuple[bool, int, int]:
        """(allowed, requests left, seconds until the oldest request leaves the window)."""
        now = time.monotonic()
        with self.lock:
            q = self.seen[client]
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False, 0, int(60 - (now - q[0])) + 1
            q.append(now)
            return True, self.per_minute - len(q), 0

    async def dispatch(self, request: Request, call_next):
        if request.url.path in OPEN_PATHS:
            return await call_next(request)
        key = request.headers.get(HEADER)
        if not self.allowed(key):
            return JSONResponse({"detail": f"Missing or unknown API key (send it in the {HEADER} header)"}, status_code=401)
        client = key_hash(key)[:16] if self.keys and key else (request.client.host if request.client else "unknown")
        ok, left, wait = self.take(client)
        if not ok:
            return JSONResponse({"detail": f"Too many requests: at most {self.per_minute} a minute"}, status_code=429,
                                headers={"Retry-After": str(wait)})
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"], response.headers["X-RateLimit-Remaining"] = str(self.per_minute), str(left)
        return response
