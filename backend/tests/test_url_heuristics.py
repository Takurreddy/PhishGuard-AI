"""Unit tests for deterministic URL heuristic scoring."""
from unittest.mock import patch

from app.heuristics.url_heuristics import run_url_heuristics


def test_default_heuristics_do_not_call_network_checks():
    with (
        patch("app.heuristics.url_heuristics._check_domain_age", side_effect=AssertionError),
        patch("app.heuristics.url_heuristics._check_ssl", side_effect=AssertionError),
    ):
        result = run_url_heuristics("https://www.example.com")

    assert result["score"] == 0.0
    assert result["reasons"] == []
    assert result["details"] == {"network_checks_enabled": False}


def test_unavailable_network_checks_do_not_change_score():
    with (
        patch(
            "app.heuristics.url_heuristics._check_domain_age",
            return_value={"checked": False, "reason": "WHOIS lookup unavailable"},
        ),
        patch(
            "app.heuristics.url_heuristics._check_ssl",
            return_value={"checked": False, "reason": "SSL lookup unavailable"},
        ),
    ):
        result = run_url_heuristics("https://www.example.com", include_network_checks=True)

    assert result["score"] == 0.0
    assert result["reasons"] == []


def test_verified_network_indicators_can_add_risk():
    with (
        patch(
            "app.heuristics.url_heuristics._check_domain_age",
            return_value={"checked": True, "age_days": 7},
        ),
        patch(
            "app.heuristics.url_heuristics._check_ssl",
            return_value={"checked": True, "valid": False, "reason": "SSL certificate expired"},
        ),
    ):
        result = run_url_heuristics("https://www.example.com", include_network_checks=True)

    assert result["score"] == 0.35
    assert result["reasons"] == [
        "Domain registered only 7 days ago (very new)",
        "SSL issue: SSL certificate expired",
    ]
