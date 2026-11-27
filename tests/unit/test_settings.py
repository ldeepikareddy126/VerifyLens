"""Production configuration safety requirements."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.settings import Settings


def test_production_rejects_missing_auth_encryption_and_tls() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            ENVIRONMENT="production",
            JWT_SECRET="",
            BATCH_ENCRYPTION_KEY="",
            REDIS_URL="redis://localhost:6379/0",
        )


def test_production_accepts_secure_batch_and_auth_configuration() -> None:
    config = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        JWT_SECRET="jwt-secret",
        BATCH_ENCRYPTION_KEY="b" * 32,
        REDIS_URL="rediss://redis.example:6379/0",
    )
    assert config.ENVIRONMENT == "production"


@pytest.mark.parametrize(
    "setting_name",
    [
        "MAX_BATCH_FILES",
        "MAX_BATCH_MB",
        "EXECUTOR_WORKERS",
        "GPU_SEMAPHORE_PERMITS",
        "PDF_RENDER_DPI",
    ],
)
def test_resource_limits_must_be_positive(setting_name: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{setting_name: 0})


def test_timeout_and_ocr_language_configuration_are_validated() -> None:
    for timeout in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, REQUEST_TIMEOUT_S=timeout)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, OCR_LANGS=" , ")
