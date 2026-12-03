"""Application settings loaded from environment variables (SRS Section 11.2)."""

from __future__ import annotations

import math

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """VerifyLens application configuration parsed from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="VERIFYLENS_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Service & Environment
    ENVIRONMENT: str = "development"
    APP_VERSION: str = "1.0.0"
    SCHEMA_VERSION: str = "1.0"
    RULES_VERSION: str = "2026.11"
    NER_MODEL_VERSION: str = "verifylens-ner-0.3.0"
    OCR_ENGINE_VERSION: str = "easyocr-1.7.x"

    # Concurrency & Performance (SRS 9.4, 11.2)
    MAX_CONCURRENT_REQUESTS: int = 4
    REQUEST_TIMEOUT_S: float = 3.0
    CPU_REQUEST_TIMEOUT_S: float = 10.0
    WORKERS: int = 1
    EXECUTOR_WORKERS: int = 4
    GPU_SEMAPHORE_PERMITS: int = 2
    OPENCV_NUM_THREADS: int = 2
    TORCH_NUM_THREADS: int = 2

    # OCR & Confidence (SRS 6.3, 6.5, 11.2)
    OCR_LANGS: str = "en"
    OCR_USE_GPU: bool = True
    CONFIDENCE_THRESHOLD: float = 0.85
    MODEL_CACHE_DIR: str = ""
    SPACY_MODEL_PATH: str = ""

    # Ingestion Limits (SRS 6.1, 11.2)
    MAX_FILE_MB: int = 10
    MAX_BATCH_FILES: int = 100
    MAX_BATCH_MB: int = 200
    MAX_SYNC_PDF_PAGES: int = 4
    MAX_BATCH_PDF_PAGES: int = 20
    PDF_RENDER_DPI: int = 250

    # Batch Mode & Retention (SRS 8.1, 9.5, 11.2)
    BATCH_TTL_HOURS: int = 24
    BATCH_USE_REDIS_STREAMS: bool = False
    BATCH_STREAM_NAME: str = "verifylens:batch:jobs"
    BATCH_CONSUMER_GROUP: str = "verifylens-batch-workers"
    BATCH_WORKER_BLOCK_MS: int = 5000
    BATCH_CLAIM_IDLE_MS: int = 3600000
    BATCH_MAX_RETRIES: int = 3
    BATCH_MAX_QUEUED_JOBS: int = 10_000
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_SSL_CA_CERTS: str = ""
    REDIS_SSL_CERTFILE: str = ""
    REDIS_SSL_KEYFILE: str = ""
    BATCH_ENCRYPTION_KEY: str = ""

    # Security & Privacy (SRS 9.5, 11.2)
    API_KEYS: list[str] = Field(default_factory=list)
    ADMIN_API_KEYS: list[str] = Field(default_factory=list)
    JWT_SECRET: str = ""
    JWT_ALGORITHM: str = "HS256"
    JWT_ISSUER: str = ""
    JWT_AUDIENCE: str = ""
    JWT_REQUIRE_EXP: bool = False
    CORS_ORIGINS: list[str] = Field(default_factory=list)
    RATE_LIMIT_PER_MINUTE: int = 600

    # Logging & Debug (SRS 9.5, 11.2)
    LOG_LEVEL: str = "INFO"
    ENABLE_DEBUG_OUTPUT: bool = False

    # Rules Directory
    RULES_DIR: str = "app/rules"

    @model_validator(mode="after")
    def _validate_production_safety(self) -> Settings:
        if self.ENVIRONMENT.lower() == "production" and self.ENABLE_DEBUG_OUTPUT:
            raise ValueError("ENABLE_DEBUG_OUTPUT must be false in production builds (FR-VAL-09).")
        if self.ENVIRONMENT.lower() == "production":
            if not (self.API_KEYS or self.ADMIN_API_KEYS or self.JWT_SECRET):
                raise ValueError("Production requires API_KEYS, ADMIN_API_KEYS, or JWT_SECRET.")
            if len(self.BATCH_ENCRYPTION_KEY) < 32:
                raise ValueError("Production requires a BATCH_ENCRYPTION_KEY of at least 32 characters.")
            if not self.REDIS_URL.startswith("rediss://"):
                raise ValueError("Production REDIS_URL must use TLS (rediss://).")
            if not self.BATCH_USE_REDIS_STREAMS:
                raise ValueError("Production requires BATCH_USE_REDIS_STREAMS=true.")
        return self

    @field_validator(
        "MAX_CONCURRENT_REQUESTS",
        "MAX_FILE_MB",
        "MAX_BATCH_FILES",
        "MAX_BATCH_MB",
        "MAX_SYNC_PDF_PAGES",
        "MAX_BATCH_PDF_PAGES",
        "PDF_RENDER_DPI",
        "BATCH_TTL_HOURS",
        "BATCH_WORKER_BLOCK_MS",
        "BATCH_CLAIM_IDLE_MS",
        "BATCH_MAX_RETRIES",
        "BATCH_MAX_QUEUED_JOBS",
        "RATE_LIMIT_PER_MINUTE",
        "WORKERS",
        "EXECUTOR_WORKERS",
        "GPU_SEMAPHORE_PERMITS",
        "OPENCV_NUM_THREADS",
        "TORCH_NUM_THREADS",
    )
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Value must be positive.")
        return v

    @field_validator("REQUEST_TIMEOUT_S", "CPU_REQUEST_TIMEOUT_S")
    @classmethod
    def _positive_timeout(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError("Timeout values must be positive.")
        return v

    @field_validator("OCR_LANGS")
    @classmethod
    def _nonempty_ocr_languages(cls, v: str) -> str:
        languages = [language.strip() for language in v.split(",") if language.strip()]
        if not languages:
            raise ValueError("OCR_LANGS must contain at least one language code.")
        return ",".join(languages)

    @field_validator("BATCH_STREAM_NAME", "BATCH_CONSUMER_GROUP")
    @classmethod
    def _nonempty_batch_queue_names(cls, v: str) -> str:
        value = v.strip()
        if not value:
            raise ValueError("Batch stream and consumer-group names must not be empty.")
        return value

    @field_validator("CONFIDENCE_THRESHOLD")
    @classmethod
    def _valid_threshold(cls, v: float) -> float:
        if not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise ValueError("CONFIDENCE_THRESHOLD must be between 0.0 and 1.0.")
        return v

    @property
    def ocr_lang_list(self) -> list[str]:
        """Return parsed list of OCR language codes."""
        return [lang.strip() for lang in self.OCR_LANGS.split(",") if lang.strip()]

    @property
    def max_file_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.MAX_FILE_MB * 1024 * 1024

    @property
    def max_batch_bytes(self) -> int:
        """Maximum allowed batch upload size in bytes."""
        return self.MAX_BATCH_MB * 1024 * 1024


def get_settings() -> Settings:
    """Create and return validated Settings instance."""
    return Settings()


settings = get_settings()
