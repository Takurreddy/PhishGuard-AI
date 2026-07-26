"""
Email Analyzer Service — orchestrates the full email scanning pipeline.
"""
import json
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.heuristics.email_heuristics import run_email_heuristics
from app.ml.email_predictor import predict_email
from app.models.db_models import EmailScan
from app.schemas.email_schemas import EmailScanResponse
from app.services.decision_engine import compute_email_decision
from app.services.explainability import explain_email_prediction

logger = logging.getLogger(__name__)


async def analyze_email(
    text: str,
    subject: str | None,
    sender: str | None,
    db: AsyncSession,
    user_id=None,
) -> EmailScanResponse:
    """
    Full email analysis pipeline:
    1. ML prediction (DistilBERT)
    2. Heuristic checks
    3. Decision engine
    4. Explanation
    5. Persist to DB
    """
    # --- ML prediction ---
    ml_result = predict_email(text)
    email_probability = ml_result["probability"]

    # --- Heuristics ---
    heuristic_result = run_email_heuristics(
        text,
        subject=subject or "",
        sender=sender or "",
    )
    heuristic_score = heuristic_result["score"]
    heuristic_reasons = heuristic_result["reasons"]

    # --- Decision ---
    decision = compute_email_decision(email_probability, heuristic_score)

    # --- Explanation ---
    reasons = explain_email_prediction(decision, heuristic_reasons)

    # --- Persist ---
    scan = EmailScan(
        user_id=user_id,
        subject=subject,
        sender=sender,
        prediction=decision.prediction,
        risk_score=decision.risk_score,
        confidence=decision.confidence,
        reasons=json.dumps(reasons),
    )
    db.add(scan)
    await db.flush()
    await db.refresh(scan)

    return EmailScanResponse(
        scan_id=scan.id,
        prediction=decision.prediction,
        risk_score=decision.risk_score,
        confidence=decision.confidence,
        reasons=reasons,
        scanned_at=scan.scanned_at,
    )
