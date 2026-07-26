"""Rate limiting middleware using Redis sliding window."""
import logging
import time

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import get_settings
from app.database.cache import get_redis

logger = logging.getLogger(__name__)
settings = get_settings()

RATE_LIMIT_WINDOW = 60  # seconds


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        # Skip rate limiting for health checks
        if request.url.path in ("/health", "/docs", "/openapi.json", "/redoc"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        key = f"rate_limit:{client_ip}"

        try:
            redis = await get_redis()
            now = int(time.time())
            window_start = now - RATE_LIMIT_WINDOW

            pipe = redis.pipeline()
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zadd(key, {str(now): now})
            pipe.zcard(key)
            pipe.expire(key, RATE_LIMIT_WINDOW)
            results = await pipe.execute()

            request_count = results[2]

            if request_count > settings.rate_limit_per_minute:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded",
                        "detail": f"Max {settings.rate_limit_per_minute} requests per minute",
                    },
                )
        except Exception as e:
            # Don't block requests if Redis is unavailable
            logger.warning("Rate limit check failed: %s", e)

        return await call_next(request)
