"""Redis-backed rate limiting."""

import logging
import time
from typing import Optional

from fastapi import HTTPException, Request, status

from app.core.redis import get_redis

logger = logging.getLogger(__name__)


class RateLimiter:
    def __init__(self, requests: int = 100, window_seconds: int = 60):
        self.requests = requests
        self.window = window_seconds

    async def check(self, key: str) -> None:
        redis = await get_redis()
        now = int(time.time())
        window_key = f"ratelimit:{key}:{now // self.window}"

        pipe = redis.pipeline()
        pipe.incr(window_key)
        pipe.expire(window_key, self.window + 1)
        results = await pipe.execute()
        count = results[0]

        if count > self.requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(self.window)},
            )


search_limiter = RateLimiter(requests=120, window_seconds=60)
index_limiter = RateLimiter(requests=20, window_seconds=60)
admin_limiter = RateLimiter(requests=30, window_seconds=60)


def rate_limit_key(request: Request, prefix: str = "") -> str:
    client = request.client.host if request.client else "unknown"
    return f"{prefix}:{client}"


async def enforce_rate_limit(request: Request, limiter: RateLimiter, prefix: str) -> None:
    await limiter.check(rate_limit_key(request, prefix))
