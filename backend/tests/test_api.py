"""Integration tests for the REST API endpoints."""
import pytest
from httpx import AsyncClient


class TestHealthEndpoint:
    async def test_health_check(self, client: AsyncClient):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "database" in data
        assert "cache" in data

    async def test_model_status(self, client: AsyncClient):
        resp = await client.get("/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
        assert len(data["models"]) == 2


class TestURLScanEndpoint:
    async def test_scan_safe_url(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/url/scan",
            json={"url": "https://www.google.com"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data
        assert "risk_score" in data
        assert "confidence" in data
        assert "reasons" in data
        assert isinstance(data["reasons"], list)
        assert 0 <= data["risk_score"] <= 100

    async def test_scan_phishing_url(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/url/scan",
            json={"url": "http://paypal-login-verify-account.xyz/secure/update"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in ("suspicious", "phishing")
        assert data["risk_score"] > 30

    async def test_scan_url_without_scheme(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/url/scan",
            json={"url": "example.com"},
        )
        assert resp.status_code == 200

    async def test_scan_empty_url(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/url/scan",
            json={"url": ""},
        )
        assert resp.status_code == 422

    async def test_scan_too_long_url(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/url/scan",
            json={"url": "http://example.com/" + "a" * 2100},
        )
        assert resp.status_code == 422


class TestEmailScanEndpoint:
    async def test_scan_safe_email(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/email/scan",
            json={"text": "Hi team, please review the attached meeting notes. Thanks!"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data
        assert 0 <= data["risk_score"] <= 100

    async def test_scan_phishing_email(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/email/scan",
            json={
                "text": (
                    "URGENT: Your account has been suspended due to unusual activity. "
                    "Verify your bank account immediately by clicking here: "
                    "http://paypal-verify.xyz/login. Limited time to act!"
                ),
                "subject": "Action Required: Account Suspended",
                "sender": "security@paypal-fake.com",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in ("suspicious", "phishing")
        assert len(data["reasons"]) > 0

    async def test_scan_empty_email(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/email/scan",
            json={"text": ""},
        )
        assert resp.status_code == 422


class TestAuthEndpoints:
    async def test_register_and_login(self, client: AsyncClient):
        # Register
        resp = await client.post(
            "/api/v1/auth/register",
            json={"email": "test@example.com", "password": "SecurePass123!"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["email"] == "test@example.com"

        # Login
        resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "test@example.com", "password": "SecurePass123!"},
        )
        assert resp.status_code == 200
        token_data = resp.json()
        assert "access_token" in token_data

        # Get profile
        resp = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token_data['access_token']}"},
        )
        assert resp.status_code == 200

    async def test_duplicate_registration(self, client: AsyncClient):
        await client.post(
            "/api/v1/auth/register",
            json={"email": "dup@example.com", "password": "pass123"},
        )
        resp = await client.post(
            "/api/v1/auth/register",
            json={"email": "dup@example.com", "password": "pass123"},
        )
        assert resp.status_code == 409

    async def test_invalid_login(self, client: AsyncClient):
        resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
        )
        assert resp.status_code == 401
