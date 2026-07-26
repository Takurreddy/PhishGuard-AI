"""Email scanning API endpoints."""
import json
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.middleware.auth import get_optional_user
from app.models.db_models import EmailScan, User
from app.schemas.email_schemas import EmailScanRequest, EmailScanResponse
from app.services.email_analyzer import analyze_email

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/email", tags=["Email Scanner"])


@router.post("/scan", response_model=EmailScanResponse, status_code=status.HTTP_200_OK)
async def scan_email(
    request: EmailScanRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User | None = Depends(get_optional_user),
) -> EmailScanResponse:
    """
    Analyze email content for phishing indicators.

    Accepts raw email body text, optional subject and sender.
    """
    try:
        user_id = current_user.id if current_user else None
        return await analyze_email(
            text=request.text,
            subject=request.subject,
            sender=request.sender,
            db=db,
            user_id=user_id,
        )
    except Exception as e:
        logger.error("Email scan failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Email analysis failed. Please try again.",
        )


@router.get("/scan/{scan_id}", response_model=EmailScanResponse)
async def get_email_scan(
    scan_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> EmailScanResponse:
    """Retrieve a previous email scan result by ID."""
    result = await db.execute(select(EmailScan).where(EmailScan.id == scan_id))
    scan = result.scalar_one_or_none()
    if not scan:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found")

    return EmailScanResponse(
        scan_id=scan.id,
        prediction=scan.prediction,
        risk_score=scan.risk_score,
        confidence=scan.confidence,
        reasons=json.loads(scan.reasons) if scan.reasons else [],
        scanned_at=scan.scanned_at,
    )
