from fastapi import APIRouter

from .url_router import router as url_router
from .email_router import router as email_router
from .auth_router import router as auth_router
from .health_router import router as health_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(url_router)
api_router.include_router(email_router)
api_router.include_router(auth_router)

# Health/models at root level (no /api/v1 prefix)
root_router = APIRouter()
root_router.include_router(health_router)

__all__ = ["api_router", "root_router"]
