"""Threat-intelligence lookups for confirmed malicious URL detections."""
import asyncio
import base64
import logging
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

PHISHTANK_URL = "https://checkurl.phishtank.com/checkurl/"
GOOGLE_SB_URL = "https://safebrowsing.googleapis.com/v4/threatMatches:find"
VIRUSTOTAL_URL = "https://www.virustotal.com/api/v3/urls"


class ThreatIntelSettings(Protocol):
    google_safe_browsing_api_key: str
    virustotal_api_key: str
    enable_phishtank: bool
    threat_intel_timeout_seconds: float


def _get_settings() -> ThreatIntelSettings:
    from app.config import get_settings

    return get_settings()


def _unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


def _timeout(settings: ThreatIntelSettings) -> float:
    return max(float(settings.threat_intel_timeout_seconds), 0.1)


def _positive_int(value: object) -> int:
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


async def query_threat_intelligence(
    url: str,
    settings: ThreatIntelSettings | None = None,
) -> dict:
    """Query enabled providers without allowing failures to affect the verdict."""
    runtime_settings = settings or _get_settings()
    provider_calls = {
        "google_safe_browsing": _query_google_safe_browsing(url, runtime_settings),
        "virustotal": _query_virustotal(url, runtime_settings),
        "phishtank": _query_phishtank(url, runtime_settings),
    }
    provider_results = await asyncio.gather(*provider_calls.values(), return_exceptions=True)
    sources: dict[str, dict] = {}

    for provider_name, provider_result in zip(provider_calls, provider_results):
        if isinstance(provider_result, Exception):
            logger.warning("Threat-intelligence provider failed: %s", provider_name)
            sources[provider_name] = _unavailable("Provider query failed")
        else:
            sources[provider_name] = provider_result

    reasons: list[str] = []
    score = 0.0

    gsb_result = sources["google_safe_browsing"]
    if gsb_result.get("is_malicious"):
        threat_type = gsb_result.get("threat_type", "malicious")
        reasons.append(f"Flagged by Google Safe Browsing ({threat_type})")
        score += 0.50

    vt_result = sources["virustotal"]
    malicious_count = _positive_int(vt_result.get("malicious_count"))
    if malicious_count:
        reasons.append(f"Flagged by {malicious_count} VirusTotal engines")
        score += min(malicious_count * 0.05, 0.40)

    phishtank_result = sources["phishtank"]
    if phishtank_result.get("is_phishing"):
        reasons.append("Found in PhishTank database")
        score += 0.50

    return {"score": min(score, 1.0), "reasons": reasons, "sources": sources}


async def _query_google_safe_browsing(url: str, settings: ThreatIntelSettings) -> dict:
    if not settings.google_safe_browsing_api_key:
        return _unavailable("API key not configured")

    payload = {
        "client": {"clientId": "phishguard", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": [
                "MALWARE",
                "SOCIAL_ENGINEERING",
                "UNWANTED_SOFTWARE",
                "POTENTIALLY_HARMFUL_APPLICATION",
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout(settings)) as client:
            response = await client.post(
                f"{GOOGLE_SB_URL}?key={settings.google_safe_browsing_api_key}",
                json=payload,
            )
            response.raise_for_status()
            matches = response.json().get("matches", [])
    except (httpx.HTTPError, ValueError) as error:
        logger.debug("Google Safe Browsing query failed: %s", error)
        return _unavailable("Provider query failed")

    if matches:
        return {
            "available": True,
            "is_malicious": True,
            "threat_type": matches[0].get("threatType", "unknown"),
        }
    return {"available": True, "is_malicious": False}


async def _query_virustotal(url: str, settings: ThreatIntelSettings) -> dict:
    if not settings.virustotal_api_key:
        return _unavailable("API key not configured")

    url_id = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
    try:
        async with httpx.AsyncClient(timeout=_timeout(settings)) as client:
            response = await client.get(
                f"{VIRUSTOTAL_URL}/{url_id}",
                headers={"x-apikey": settings.virustotal_api_key},
            )
            if response.status_code == 404:
                return {"available": True, "malicious_count": 0, "status": "not_found"}
            response.raise_for_status()
            stats = response.json().get("data", {}).get("attributes", {}).get("last_analysis_stats", {})
    except (httpx.HTTPError, ValueError) as error:
        logger.debug("VirusTotal query failed: %s", error)
        return _unavailable("Provider query failed")

    return {
        "available": True,
        "malicious_count": _positive_int(stats.get("malicious")),
        "suspicious_count": _positive_int(stats.get("suspicious")),
        "harmless_count": _positive_int(stats.get("harmless")),
    }


async def _query_phishtank(url: str, settings: ThreatIntelSettings) -> dict:
    """Query PhishTank only after explicit URL-sharing consent."""
    if not settings.enable_phishtank:
        return _unavailable("Disabled to avoid sharing scanned URLs")

    try:
        async with httpx.AsyncClient(timeout=_timeout(settings)) as client:
            response = await client.post(
                PHISHTANK_URL,
                data={"url": url, "format": "json"},
                headers={"User-Agent": "PhishGuard/1.0"},
            )
            response.raise_for_status()
            results = response.json().get("results", {})
    except (httpx.HTTPError, ValueError) as error:
        logger.debug("PhishTank query failed: %s", error)
        return _unavailable("Provider query failed")

    return {
        "available": True,
        "is_phishing": bool(results.get("in_database")) and bool(results.get("valid")),
        "verified": bool(results.get("verified")),
    }
