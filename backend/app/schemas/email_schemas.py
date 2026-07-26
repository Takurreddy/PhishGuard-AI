"""Pydantic schemas for email scan requests and responses."""
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, field_validator


class EmailScanRequest(BaseModel):
    text: str
    subject: str | None = None
    sender: str | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Email text cannot be empty")
        if len(v) > 100_000:
            raise ValueError("Email text too long (max 100,000 characters)")
        return v


class EmailScanResponse(BaseModel):
    scan_id: UUID | None = None
    prediction: str          # safe | suspicious | phishing
    risk_score: int          # 0–100
    confidence: float        # 0.0–1.0
    reasons: list[str]
    scanned_at: datetime | None = None

    model_config = {"from_attributes": True}
