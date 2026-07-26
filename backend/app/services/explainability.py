"""Generate prioritized, human-readable explanations for scan decisions."""
from app.ml.feature_extractor import URLFeatures
from app.services.decision_engine import DecisionResult

MAX_EVIDENCE_REASONS = 5


def _unique_reasons(reasons: list[str]) -> list[str]:
    """Remove empty and duplicate reasons while preserving their order."""
    seen: set[str] = set()
    unique_reasons: list[str] = []

    for reason in reasons:
        normalized_reason = reason.strip()
        reason_key = normalized_reason.casefold()
        if normalized_reason and reason_key not in seen:
            seen.add(reason_key)
            unique_reasons.append(normalized_reason)

    return unique_reasons


def _score_summary(result: DecisionResult) -> str:
    return (
        f"Overall risk score: {result.risk_score}/100 — "
        f"classified as {result.prediction.title()}"
    )


def explain_url_prediction(
    result: DecisionResult,
    features: URLFeatures,
    heuristic_reasons: list[str],
    threat_reasons: list[str],
) -> list[str]:
    """Build a concise evidence list for a URL prediction."""
    evidence_reasons = list(threat_reasons) + list(heuristic_reasons)

    if result.ml_score >= 0.60:
        if features.has_ip_address:
            evidence_reasons.append("IP address used as hostname")
        if features.has_misleading_domain:
            evidence_reasons.append("Brand name appears in subdomain (domain spoofing pattern)")
        if features.phishing_keyword_count >= 2:
            evidence_reasons.append(
                f"Multiple phishing keywords in URL ({features.phishing_keyword_count} found)"
            )
        if features.url_entropy > 4.5:
            evidence_reasons.append(
                f"High URL entropy ({features.url_entropy:.2f}) — possible random or obfuscated URL"
            )
        if features.is_shortened:
            evidence_reasons.append("URL shortener used (hides the final destination)")

    evidence_reasons = _unique_reasons(evidence_reasons)[:MAX_EVIDENCE_REASONS]
    if not evidence_reasons and result.prediction == "safe":
        evidence_reasons.append("No known phishing indicators were detected by the configured checks")

    return evidence_reasons + [_score_summary(result)]


def explain_email_prediction(
    result: DecisionResult,
    heuristic_reasons: list[str],
) -> list[str]:
    """Build a concise evidence list for an email prediction."""
    evidence_reasons = list(heuristic_reasons)

    if result.email_score is not None and result.email_score >= 0.60:
        evidence_reasons.append(
            f"AI model assigned a {result.email_score * 100:.0f}% phishing probability"
        )

    evidence_reasons = _unique_reasons(evidence_reasons)[:MAX_EVIDENCE_REASONS]
    if not evidence_reasons and result.prediction == "safe":
        evidence_reasons.append("No known phishing indicators were detected by the configured checks")

    return evidence_reasons + [_score_summary(result)]
