"""Unit tests for URL feature extractor."""
import pytest
from app.ml.feature_extractor import extract_url_features


class TestURLFeatureExtractor:
    def test_basic_safe_url(self):
        f = extract_url_features("https://www.google.com/search?q=test")
        assert f.has_https == 1
        assert f.has_ip_address == 0
        assert f.url_length > 0
        assert f.domain_length > 0

    def test_http_url_no_https(self):
        f = extract_url_features("http://example.com")
        assert f.has_https == 0

    def test_ip_address_url(self):
        f = extract_url_features("http://192.168.1.1/login")
        assert f.has_ip_address == 1

    def test_phishing_keywords(self):
        f = extract_url_features("http://paypal-login-verify.xyz/secure/update")
        assert f.phishing_keyword_count >= 3
        assert f.has_login_keyword == 1
        assert f.has_verify_keyword == 1
        assert f.has_secure_keyword == 1

    def test_suspicious_tld(self):
        f = extract_url_features("http://example.xyz/page")
        assert f.has_suspicious_tld == 1

    def test_at_symbol(self):
        f = extract_url_features("http://legit.com@evil.com/path")
        assert f.has_at_symbol == 1

    def test_misleading_domain(self):
        f = extract_url_features("http://paypal.evil-domain.com/login")
        assert f.has_misleading_domain == 1

    def test_url_shortener(self):
        f = extract_url_features("http://bit.ly/abc123")
        assert f.is_shortened == 1

    def test_encoded_chars(self):
        f = extract_url_features("http://example.com/%70%61%79%70%61%6C")
        assert f.has_encoded_chars == 1
        assert f.has_hex_chars == 1

    def test_feature_vector_length(self):
        f = extract_url_features("https://example.com")
        vec = f.to_list()
        assert len(vec) == len(f.feature_names())
        assert all(isinstance(v, float) for v in vec)

    def test_entropy_calculation(self):
        f = extract_url_features("https://aaaaaaaaa.com")
        f2 = extract_url_features("https://xk9mz2qp.com")
        # Random-looking domain should have higher entropy
        assert f2.domain_entropy > f.domain_entropy

    def test_multiple_subdomains(self):
        f = extract_url_features("http://a.b.c.evil.com/path")
        assert f.has_multiple_subdomains == 1
        assert f.subdomain_count >= 3
