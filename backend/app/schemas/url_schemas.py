"""Pydantic schemas for URL scan requests and responses."""
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, HttpUrl, field_validator


class URLScanRequest(BaseModel):
    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("URL cannot be empty")
        if len(v) > 2048:
            raise ValueError("URL too long (max 2048 characters)")
        if not (v.startswith("http://") or v.startswith("https://")):
            v = "http://" + v
        return v


class URLScanResponse(BaseModel):
    scan_id: UUID | None = None
    url: str
    prediction: str          # safe | suspicious | phishing
    risk_score: int          # 0–100
    confidence: float        # 0.0–1.0
    reasons: list[str]
    ml_score: float | None = None
    heuristic_score: float | None = None
    threat_intel_score: float | None = None
    scanned_at: datetime | None = None

    model_config = {"from_attributes": True}


class URLHistoryItem(BaseModel):
    scan_id: UUID
    url: str
    prediction: str
    risk_score: int
    scanned_at: datetime

    model_config = {"from_attributes": True}
