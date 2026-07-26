"""
URL Analyzer Service — orchestrates the full URL scanning pipeline.
"""
import json
import logging
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database.cache import cache_get, cache_set
from app.heuristics.url_heuristics import run_url_heuristics
from app.ml.url_predictor import predict_url
from app.models.db_models import URLScan
from app.schemas.url_schemas import URLScanResponse
from app.services.decision_engine import compute_url_decision
from app.services.explainability import explain_url_prediction
from app.services.threat_intel import query_threat_intelligence
from app.utils.url_parsing import normalize_url_input

logger = logging.getLogger(__name__)

CACHE_PREFIX = "url_scan:"
CACHE_TTL = 1800  # 30 minutes


async def analyze_url(url: str, db: AsyncSession, user_id=None) -> URLScanResponse:
    """
    Full URL analysis pipeline:
    1. Check cache
    2. Extract features + ML prediction
    3. Run heuristics
    4. Query threat intelligence
    5. Compute decision
    6. Generate explanation
    7. Persist to DB
    8. Cache result
    """
    normalized_url = normalize_url_input(url)
    cache_key = f"{CACHE_PREFIX}{normalized_url}"

    # --- Cache check ---
    cached = await cache_get(cache_key)
    if cached:
        logger.debug("Cache hit for URL: %s", normalized_url)
        return URLScanResponse(**cached)

    # --- ML prediction ---
    ml_result = predict_url(normalized_url)
    ml_probability = ml_result["probability"]
    features = ml_result["features"]

    # --- Heuristics ---
    heuristic_result = run_url_heuristics(
        normalized_url,
        include_network_checks=get_settings().enable_url_network_checks,
    )
    heuristic_score = heuristic_result["score"]
    heuristic_reasons = heuristic_result["reasons"]

    # --- Threat intelligence ---
    threat_result = await query_threat_intelligence(normalized_url)
    threat_score = threat_result["score"]
    threat_reasons = threat_result["reasons"]

    # --- Decision ---
    decision = compute_url_decision(ml_probability, heuristic_score, threat_score)

    # --- Explanation ---
    reasons = explain_url_prediction(decision, features, heuristic_reasons, threat_reasons)

    # --- Persist ---
    scan = URLScan(
        user_id=user_id,
        url=normalized_url,
        prediction=decision.prediction,
        risk_score=decision.risk_score,
        confidence=decision.confidence,
        reasons=json.dumps(reasons),
        ml_score=decision.ml_score,
        heuristic_score=decision.heuristic_score,
        threat_intel_score=decision.threat_intel_score,
    )
    db.add(scan)
    await db.flush()
    await db.refresh(scan)

    response = URLScanResponse(
        scan_id=scan.id,
        url=normalized_url,
        prediction=decision.prediction,
        risk_score=decision.risk_score,
        confidence=decision.confidence,
        reasons=reasons,
        ml_score=decision.ml_score,
        heuristic_score=decision.heuristic_score,
        threat_intel_score=decision.threat_intel_score,
        scanned_at=scan.scanned_at,
    )

    # --- Cache ---
    await cache_set(cache_key, response.model_dump(mode="json"), ttl=CACHE_TTL)

    return response
