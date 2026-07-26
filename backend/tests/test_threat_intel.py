"""Unit tests for threat-intelligence aggregation and privacy behavior."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.services import threat_intel


SETTINGS = SimpleNamespace(
    google_safe_browsing_api_key="",
    virustotal_api_key="",
    enable_phishtank=False,
    threat_intel_timeout_seconds=0.1,
)


def test_disabled_providers_do_not_change_score():
    result = asyncio.run(threat_intel.query_threat_intelligence("https://example.com", SETTINGS))

    assert result["score"] == 0.0
    assert result["reasons"] == []
    assert result["sources"]["phishtank"]["reason"] == "Disabled to avoid sharing scanned URLs"


def test_confirmed_results_are_aggregated_and_provider_errors_are_safe():
    async def run_test():
        with (
            patch.object(
                threat_intel,
                "_query_google_safe_browsing",
                new=AsyncMock(return_value={"available": True, "is_malicious": True, "threat_type": "MALWARE"}),
            ),
            patch.object(
                threat_intel,
                "_query_virustotal",
                new=AsyncMock(return_value={"available": True, "malicious_count": 4}),
            ),
            patch.object(
                threat_intel,
                "_query_phishtank",
                new=AsyncMock(side_effect=RuntimeError("offline")),
            ),
        ):
            return await threat_intel.query_threat_intelligence("https://example.com", SETTINGS)

    result = asyncio.run(run_test())

    assert result["score"] == 0.7
    assert result["reasons"] == [
        "Flagged by Google Safe Browsing (MALWARE)",
        "Flagged by 4 VirusTotal engines",
    ]
    assert result["sources"]["phishtank"] == {"available": False, "reason": "Provider query failed"}


def test_virustotal_does_not_submit_unknown_urls():
    class NotFoundResponse:
        status_code = 404

    class FakeClient:
        def __init__(self, **kwargs):
            self.post_called = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def get(self, *args, **kwargs):
            return NotFoundResponse()

        async def post(self, *args, **kwargs):
            self.post_called = True
            raise AssertionError("VirusTotal submission must not occur during a scan")

    with patch.object(threat_intel.httpx, "AsyncClient", FakeClient):
        result = asyncio.run(
            threat_intel._query_virustotal(
                "https://new.example",
                SimpleNamespace(**{**SETTINGS.__dict__, "virustotal_api_key": "test-key"}),
            )
        )

    assert result == {"available": True, "malicious_count": 0, "status": "not_found"}
