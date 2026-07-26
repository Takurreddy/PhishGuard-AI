"""Redis cache client with async support."""
import json
import logging
from typing import Any

import redis.asyncio as aioredis

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_redis_client: aioredis.Redis | None = None


async def get_redis() -> aioredis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
    return _redis_client


async def cache_get(key: str) -> Any | None:
    try:
        client = await get_redis()
        value = await client.get(key)
        return json.loads(value) if value else None
    except Exception as e:
        logger.warning("Cache GET failed for key %s: %s", key, e)
        return None


async def cache_set(key: str, value: Any, ttl: int = settings.cache_ttl) -> None:
    try:
        client = await get_redis()
        await client.setex(key, ttl, json.dumps(value))
    except Exception as e:
        logger.warning("Cache SET failed for key %s: %s", key, e)


async def cache_delete(key: str) -> None:
    try:
        client = await get_redis()
        await client.delete(key)
    except Exception as e:
        logger.warning("Cache DELETE failed for key %s: %s", key, e)


async def close_redis() -> None:
    global _redis_client
    if _redis_client:
        await _redis_client.aclose()
        _redis_client = None
