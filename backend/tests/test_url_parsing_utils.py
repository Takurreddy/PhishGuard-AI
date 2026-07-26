"""Tests for shared URL parsing helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.feature_extractor import extract_url_features
from app.utils.url_parsing import extract_registered_domain, normalize_url_input


class TestUrlParsingUtils:
    def test_normalize_url_adds_scheme(self):
        assert normalize_url_input("example.com/login") == "http://example.com/login"

    def test_normalize_url_keeps_https(self):
        assert normalize_url_input("https://example.com") == "https://example.com"

    def test_extract_registered_domain_is_offline_safe(self):
        hostname, domain, suffix = extract_registered_domain("paypal-login.example.xyz/path")
        assert hostname == "paypal-login.example.xyz"
        assert domain == "example"
        assert suffix == "xyz"

    def test_feature_extractor_accepts_scheme_less_url(self):
        features = extract_url_features("example.com/login")
        assert features.has_https == 0
        assert features.url_length == len("http://example.com/login")
