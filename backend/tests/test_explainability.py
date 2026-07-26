"""Unit tests for human-readable scan explanations."""
from app.ml.feature_extractor import URLFeatures
from app.services.decision_engine import DecisionResult
from app.services.explainability import explain_email_prediction, explain_url_prediction


def _url_decision(**overrides) -> DecisionResult:
    values = {
        "risk_score": 82,
        "prediction": "phishing",
        "confidence": 0.8,
        "ml_score": 0.9,
        "heuristic_score": 0.8,
        "threat_intel_score": 0.5,
        "email_score": None,
    }
    values.update(overrides)
    return DecisionResult(**values)


def test_url_explanation_prioritizes_unique_evidence_and_score_summary():
    reasons = explain_url_prediction(
        _url_decision(),
        URLFeatures(phishing_keyword_count=3, is_shortened=1),
        ["URL shortener used (hides the final destination)", "Suspicious TLD: .xyz"],
        ["Found in PhishTank database", "found in phishtank database"],
    )

    assert reasons == [
        "Found in PhishTank database",
        "URL shortener used (hides the final destination)",
        "Suspicious TLD: .xyz",
        "Multiple phishing keywords in URL (3 found)",
        "Overall risk score: 82/100 — classified as Phishing",
    ]


def test_safe_url_explanation_includes_clear_fallback():
    reasons = explain_url_prediction(
        _url_decision(risk_score=8, prediction="safe", ml_score=0.05),
        URLFeatures(),
        [],
        [],
    )

    assert reasons == [
        "No known phishing indicators were detected by the configured checks",
        "Overall risk score: 8/100 — classified as Safe",
    ]


def test_email_explanation_uses_probability_not_confidence_label():
    reasons = explain_email_prediction(
        _url_decision(email_score=0.84),
        ["Urgency language detected (2 patterns)"],
    )

    assert "AI model assigned a 84% phishing probability" in reasons
    assert reasons[-1] == "Overall risk score: 82/100 — classified as Phishing"
