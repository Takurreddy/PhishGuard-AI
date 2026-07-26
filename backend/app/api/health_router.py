"""Health check and model status endpoints."""
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.database.cache import get_redis
from app.ml.url_predictor import get_model_status as url_model_status
from app.ml.email_predictor import get_model_status as email_model_status

router = APIRouter(tags=["System"])


@router.get("/health")
async def health_check(db: AsyncSession = Depends(get_db)) -> dict:
    """System health check — verifies DB and Redis connectivity."""
    db_ok = False
    redis_ok = False

    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        pass

    try:
        redis = await get_redis()
        await redis.ping()
        redis_ok = True
    except Exception:
        pass

    overall = "healthy" if (db_ok and redis_ok) else "degraded"
    return {
        "status": overall,
        "database": "ok" if db_ok else "unavailable",
        "cache": "ok" if redis_ok else "unavailable",
    }


@router.get("/models")
async def model_status() -> dict:
    """Returns the status of all ML models."""
    return {
        "models": [
            url_model_status(),
            email_model_status(),
        ]
    }
