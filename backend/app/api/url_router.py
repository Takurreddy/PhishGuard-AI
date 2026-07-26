"""URL scanning API endpoints."""
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.middleware.auth import get_optional_user
from app.models.db_models import URLScan, User
from app.schemas.url_schemas import URLHistoryItem, URLScanRequest, URLScanResponse
from app.services.url_analyzer import analyze_url

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/url", tags=["URL Scanner"])


@router.post("/scan", response_model=URLScanResponse, status_code=status.HTTP_200_OK)
async def scan_url(
    request: URLScanRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User | None = Depends(get_optional_user),
) -> URLScanResponse:
    """
    Analyze a URL for phishing indicators.

    Returns risk score (0–100), prediction, confidence, and human-readable reasons.
    """
    try:
        user_id = current_user.id if current_user else None
        return await analyze_url(request.url, db, user_id=user_id)
    except Exception as e:
        logger.error("URL scan failed for %s: %s", request.url, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="URL analysis failed. Please try again.",
        )


@router.get("/history", response_model=list[URLHistoryItem])
async def get_url_history(
    limit: int = 20,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_optional_user),
) -> list[URLHistoryItem]:
    """Get URL scan history for the authenticated user."""
    if not current_user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")

    result = await db.execute(
        select(URLScan)
        .where(URLScan.user_id == current_user.id)
        .order_by(URLScan.scanned_at.desc())
        .limit(min(limit, 100))
        .offset(offset)
    )
    scans = result.scalars().all()
    return [
        URLHistoryItem(
            scan_id=s.id,
            url=s.url,
            prediction=s.prediction,
            risk_score=s.risk_score,
            scanned_at=s.scanned_at,
        )
        for s in scans
    ]


@router.get("/scan/{scan_id}", response_model=URLScanResponse)
async def get_scan_result(
    scan_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> URLScanResponse:
    """Retrieve a previous URL scan result by ID."""
    import json

    result = await db.execute(select(URLScan).where(URLScan.id == scan_id))
    scan = result.scalar_one_or_none()
    if not scan:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found")

    return URLScanResponse(
        scan_id=scan.id,
        url=scan.url,
        prediction=scan.prediction,
        risk_score=scan.risk_score,
        confidence=scan.confidence,
        reasons=json.loads(scan.reasons) if scan.reasons else [],
        ml_score=scan.ml_score,
        heuristic_score=scan.heuristic_score,
        threat_intel_score=scan.threat_intel_score,
        scanned_at=scan.scanned_at,
    )
