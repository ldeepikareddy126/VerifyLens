"""Structured JSON logging with strict PII-safe allowlist (NFR-SEC-03, NFR-OBS-01)."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="")

ALLOWED_LOG_KEYS: frozenset[str] = frozenset(
    {
        "request_id",
        "endpoint",
        "method",
        "status",
        "http_status",
        "field_name",
        "confidence",
        "error_code",
        "error_type",
        "error_errno",
        "duration_ms",
        "stage",
        "document_type",
        "profile",
        "quality_verdict",
        "review_required",
        "job_id",
        "count",
    }
)


class StructuredAllowlistFormatter(logging.Formatter):
    """Formats log records as JSON, filtering extra fields through an allowlist."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(""),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            for key, value in extra_data.items():
                if key in ALLOWED_LOG_KEYS:
                    payload[key] = value
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured PII-safe JSON logger."""
    logger = logging.getLogger(f"verifylens.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredAllowlistFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    **kwargs: Any,
) -> None:
    """Log an event with allowlist-filtered structured metadata."""
    filtered = {k: v for k, v in kwargs.items() if k in ALLOWED_LOG_KEYS}
    logger.log(level, message, extra={"extra_data": filtered})
