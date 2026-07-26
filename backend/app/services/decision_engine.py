"""
Decision Engine — combines ML, heuristic, and threat intel scores
into a final risk score with prediction label.

Weights:
  40% ML model score
  25% Email model score (if applicable)
  20% Heuristic score
  15% Threat intelligence score
"""
from dataclasses import dataclass


@dataclass
class DecisionResult:
    risk_score: int          # 0–100
    prediction: str          # safe | suspicious | phishing
    confidence: float        # 0.0–1.0
    ml_score: float
    heuristic_score: float
    threat_intel_score: float
    email_score: float | None


def compute_url_decision(
    ml_probability: float,
    heuristic_score: float,
    threat_intel_score: float,
) -> DecisionResult:
    """
    Compute final decision for URL scan.

    Args:
        ml_probability: XGBoost phishing probability (0–1)
        heuristic_score: Heuristic engine score (0–1)
        threat_intel_score: Threat intelligence score (0–1)
    """
    # Weighted combination
    combined = (
        0.40 * ml_probability +
        0.45 * heuristic_score +
        0.15 * threat_intel_score
    )

    risk_score = int(round(combined * 100))
    prediction = _label(risk_score)

    # Confidence: how far from the boundary (30 and 60)
    confidence = _compute_confidence(combined)

    return DecisionResult(
        risk_score=risk_score,
        prediction=prediction,
        confidence=confidence,
        ml_score=ml_probability,
        heuristic_score=heuristic_score,
        threat_intel_score=threat_intel_score,
        email_score=None,
    )


def compute_email_decision(
    email_ml_probability: float,
    heuristic_score: float,
) -> DecisionResult:
    """
    Compute final decision for email scan.

    Args:
        email_ml_probability: DistilBERT phishing probability (0–1)
        heuristic_score: Email heuristic score (0–1)
    """
    combined = (
        0.65 * email_ml_probability +
        0.35 * heuristic_score
    )

    risk_score = int(round(combined * 100))
    prediction = _label(risk_score)
    confidence = _compute_confidence(combined)

    return DecisionResult(
        risk_score=risk_score,
        prediction=prediction,
        confidence=confidence,
        ml_score=0.0,
        heuristic_score=heuristic_score,
        threat_intel_score=0.0,
        email_score=email_ml_probability,
    )


def _label(risk_score: int) -> str:
    if risk_score <= 30:
        return "safe"
    if risk_score <= 60:
        return "suspicious"
    return "phishing"


def _compute_confidence(combined: float) -> float:
    """
    Confidence is higher when the score is far from decision boundaries.
    Boundaries at 0.30 and 0.60.
    """
    boundaries = [0.30, 0.60]
    min_distance = min(abs(combined - b) for b in boundaries)
    # Normalize: max possible distance from a boundary is 0.30
    confidence = min(min_distance / 0.30, 1.0)
    # Ensure minimum confidence of 0.50
    return round(max(confidence, 0.50), 3)
