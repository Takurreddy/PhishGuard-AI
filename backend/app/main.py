"""
PhishGuard AI — FastAPI Application Entry Point
"""
import logging

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import api_router, root_router
from app.config import get_settings
from app.database.connection import create_tables
from app.middleware.rate_limit import RateLimitMiddleware
from app.ml.url_predictor import load_url_model
from app.ml.email_predictor import load_email_model

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    logger_factory=structlog.stdlib.LoggerFactory(),
)
logger = structlog.get_logger(__name__)

settings = get_settings()

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Intelligent Phishing URL & Email Detection Platform",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Rate limiting
    app.add_middleware(RateLimitMiddleware)

    # Routers
    app.include_router(root_router)
    app.include_router(api_router)

    @app.on_event("startup")
    async def startup() -> None:
        logger.info("Starting PhishGuard AI", version=settings.app_version)
        try:
            await create_tables()
        except Exception as exc:
            logger.warning("Database unavailable at startup, continuing without it", error=str(exc))
        try:
            load_url_model()
        except Exception as exc:
            logger.warning("URL model failed to load, using fallback", error=str(exc))
        try:
            load_email_model()
        except Exception as exc:
            logger.warning("Email model failed to load, using fallback", error=str(exc))
        logger.info("Startup complete")

    @app.on_event("shutdown")
    async def shutdown() -> None:
        from app.database.cache import close_redis
        await close_redis()
        logger.info("PhishGuard AI shutdown complete")

    return app


app = create_app()
