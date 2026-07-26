"""Deterministic URL heuristics with optional network enrichment."""
import logging
import re
import socket
import ssl
from datetime import datetime, timezone
from urllib.parse import urlparse

from app.utils.url_parsing import URL_EXTRACTOR, normalize_url_input

logger = logging.getLogger(__name__)


def run_url_heuristics(url: str, include_network_checks: bool = False) -> dict:
    """Return URL-based risk signals without treating lookup failures as evidence."""
    reasons: list[str] = []
    score = 0.0
    normalized_url = normalize_url_input(url)
    parsed = urlparse(normalized_url)
    ext = URL_EXTRACTOR(normalized_url)
    hostname = parsed.hostname or ""
    domain = ext.domain
    suffix = ext.suffix
    registered_domain = f"{domain}.{suffix}"

    if parsed.scheme != "https":
        reasons.append("No HTTPS — connection is not encrypted")
        score += 0.15

    if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname):
        reasons.append("IP address used instead of domain name")
        score += 0.20

    suspicious_tlds = {".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".pw", ".top", ".click"}
    if f".{suffix}" in suspicious_tlds:
        reasons.append(f"Suspicious TLD: .{suffix}")
        score += 0.10

    subdomains = [subdomain for subdomain in ext.subdomain.split(".") if subdomain]
    if len(subdomains) > 2:
        reasons.append(f"Excessive subdomains ({len(subdomains)} levels)")
        score += 0.10

    brands = {"paypal", "amazon", "apple", "microsoft", "google", "netflix", "ebay", "chase"}
    brand_in_subdomain = [brand for brand in brands if brand in ext.subdomain.lower()]
    if brand_in_subdomain and domain.lower() not in brands:
        reasons.append(f"Brand name '{brand_in_subdomain[0]}' in subdomain (possible spoofing)")
        score += 0.20

    if "-" in domain:
        reasons.append("Hyphen in domain name (common in phishing domains)")
        score += 0.05

    phishing_keywords = {
        "login", "signin", "verify", "confirm", "secure", "account",
        "update", "password", "wallet", "billing", "suspended",
    }
    matched_keywords = sorted(
        keyword for keyword in phishing_keywords if keyword in normalized_url.lower()
    )
    if len(matched_keywords) >= 2:
        reasons.append(
            f"Multiple phishing keywords in URL ({', '.join(matched_keywords[:4])})"
        )
        score += min(0.05 * len(matched_keywords), 0.20)

    if len(normalized_url) > 100:
        reasons.append(f"Unusually long URL ({len(normalized_url)} characters)")
        score += 0.05

    if "@" in parsed.netloc:
        reasons.append("@ symbol in URL (browser ignores everything before @)")
        score += 0.15

    if "//" in parsed.path:
        reasons.append("Double slash redirect in path")
        score += 0.10

    if "%" in normalized_url:
        reasons.append("URL-encoded characters detected (possible obfuscation)")
        score += 0.05

    details = {"network_checks_enabled": include_network_checks}
    if include_network_checks:
        domain_age = _check_domain_age(registered_domain)
        details["domain_age"] = domain_age
        age_days = domain_age.get("age_days")
        if domain_age.get("checked") and age_days is not None:
            if age_days < 30:
                reasons.append(f"Domain registered only {age_days} days ago (very new)")
                score += 0.20
            elif age_days < 180:
                reasons.append(f"Domain registered {age_days} days ago (relatively new)")
                score += 0.10

        if parsed.scheme == "https":
            ssl_result = _check_ssl(hostname)
        else:
            ssl_result = {"checked": False, "reason": "Skipped for HTTP URL"}
        details["ssl"] = ssl_result
        if ssl_result.get("checked") and not ssl_result.get("valid"):
            reasons.append(f"SSL issue: {ssl_result.get('reason', 'certificate validation failed')}")
            score += 0.15

    return {"score": min(score, 1.0), "reasons": reasons, "details": details}


def _check_domain_age(domain: str) -> dict:
    try:
        import whois

        record = whois.whois(domain)
        creation_date = record.creation_date
        if isinstance(creation_date, list):
            creation_date = creation_date[0]
        if creation_date is None:
            return {"checked": True, "age_days": None, "reason": "Creation date unavailable"}
        if creation_date.tzinfo is None:
            creation_date = creation_date.replace(tzinfo=timezone.utc)
        return {
            "checked": True,
            "age_days": (datetime.now(timezone.utc) - creation_date).days,
            "creation_date": str(creation_date),
            "registrar": record.registrar,
        }
    except Exception as error:
        logger.debug("WHOIS lookup failed for %s: %s", domain, error)
        return {"checked": False, "reason": "WHOIS lookup unavailable"}


def _check_ssl(hostname: str) -> dict:
    if not hostname:
        return {"checked": False, "reason": "No hostname"}

    try:
        context = ssl.create_default_context()
        with context.wrap_socket(
            socket.create_connection((hostname, 443), timeout=5),
            server_hostname=hostname,
        ) as connection:
            certificate = connection.getpeercert()
            expires_at = ssl.cert_time_to_seconds(certificate["notAfter"])
            if expires_at < datetime.now(timezone.utc).timestamp():
                return {"checked": True, "valid": False, "reason": "SSL certificate expired"}
            return {"checked": True, "valid": True}
    except ssl.SSLCertVerificationError:
        return {
            "checked": True,
            "valid": False,
            "reason": "SSL certificate verification failed (possibly self-signed)",
        }
    except (ssl.SSLError, socket.timeout, ConnectionRefusedError, OSError) as error:
        logger.debug("SSL lookup failed for %s: %s", hostname, error)
        return {"checked": False, "reason": "SSL lookup unavailable"}
