"""Offline-safe URL parsing helpers."""

from __future__ import annotations

from urllib.parse import urlparse

import tldextract

URL_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def normalize_url_input(url: str) -> str:
    """Trim and ensure a URL has a scheme for downstream parsing."""
    value = url.strip()
    if value and not value.startswith(("http://", "https://")):
        return "http://" + value
    return value


def extract_registered_domain(url: str) -> tuple[str, str, str]:
    """Return hostname, domain and suffix using the offline-safe extractor."""
    parsed = urlparse(normalize_url_input(url))
    extracted = URL_EXTRACTOR(normalize_url_input(url))
    hostname = parsed.hostname or ""
    domain = extracted.domain.lower()
    suffix = extracted.suffix.lower()
    return hostname, domain, suffix

