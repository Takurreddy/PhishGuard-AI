"""Application configuration using Pydantic Settings."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "PhishGuard AI"
    app_version: str = "1.0.0"
    debug: bool = False
    secret_key: str = "change-this-in-production"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Database
    database_url: str = "postgresql+asyncpg://phishguard:phishguard_pass@localhost:5432/phishguard_db"
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl: int = 3600

    # JWT
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440

    # Rate limiting
    rate_limit_per_minute: int = 60

    # External APIs
    google_safe_browsing_api_key: str = ""
    virustotal_api_key: str = ""
    abuseipdb_api_key: str = ""
    enable_phishtank: bool = False
    threat_intel_timeout_seconds: float = 5.0
    enable_url_network_checks: bool = False

    # ML Models
    url_model_path: str = "../ml/url_model/model.pkl"
    email_model_path: str = "../ml/text_model/distilbert_model"

    # CORS
    allowed_origins: str = "http://localhost:3000,http://localhost:5173"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
