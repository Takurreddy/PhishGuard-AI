"""Unit tests for the decision engine."""
import pytest
from app.services.decision_engine import compute_url_decision, compute_email_decision, _label


class TestDecisionEngine:
    def test_safe_prediction(self):
        result = compute_url_decision(0.05, 0.05, 0.0)
        assert result.prediction == "safe"
        assert result.risk_score <= 30

    def test_suspicious_prediction(self):
        result = compute_url_decision(0.45, 0.45, 0.0)
        assert result.prediction == "suspicious"
        assert 31 <= result.risk_score <= 60

    def test_phishing_prediction(self):
        result = compute_url_decision(0.90, 0.85, 0.80)
        assert result.prediction == "phishing"
        assert result.risk_score >= 61

    def test_threat_intel_boosts_score(self):
        without_ti = compute_url_decision(0.50, 0.50, 0.0)
        with_ti = compute_url_decision(0.50, 0.50, 1.0)
        assert with_ti.risk_score > without_ti.risk_score

    def test_risk_score_bounds(self):
        result = compute_url_decision(1.0, 1.0, 1.0)
        assert 0 <= result.risk_score <= 100

    def test_confidence_range(self):
        result = compute_url_decision(0.95, 0.90, 0.80)
        assert 0.0 <= result.confidence <= 1.0

    def test_label_boundaries(self):
        assert _label(0) == "safe"
        assert _label(30) == "safe"
        assert _label(31) == "suspicious"
        assert _label(60) == "suspicious"
        assert _label(61) == "phishing"
        assert _label(100) == "phishing"

    def test_email_decision(self):
        result = compute_email_decision(0.9, 0.8)
        assert result.prediction == "phishing"
        assert result.email_score == 0.9

    def test_email_safe(self):
        result = compute_email_decision(0.05, 0.05)
        assert result.prediction == "safe"
