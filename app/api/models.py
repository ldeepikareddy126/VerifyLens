"""API request and response models (FR-API-01, FR-API-09)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.validate.models import ExtractionResponse, QualityInfo


class ErrorResponse(BaseModel):
    """Unified error response structure (FR-API-09). Never echoes document content."""

    request_id: str
    code: str
    message: str
    details: dict[str, Any] | None = None


class QualityCheckResponse(BaseModel):
    """Response for POST /api/v1/quality (UC-5)."""

    request_id: str
    quality: QualityInfo
    retake_hints: list[str] = Field(default_factory=list)


BatchJobState = Literal["QUEUED", "RUNNING", "COMPLETED", "PARTIAL", "FAILED", "EXPIRED"]


class BatchFileResult(BaseModel):
    """Per-file outcome within a batch job (FR-API-04)."""

    file_index: int
    status: Literal["SUCCEEDED", "FAILED"]
    result: ExtractionResponse | None = None
    error: ErrorResponse | None = None


class BatchSubmitResponse(BaseModel):
    """Response for POST /api/v1/extract/batch (HTTP 202)."""

    request_id: str
    job_id: str
    status: BatchJobState
    total_files: int


class BatchStatusResponse(BaseModel):
    """Response for GET /api/v1/extract/batch/{job_id}."""

    request_id: str
    job_id: str
    status: BatchJobState
    total_files: int
    completed_files: int
    failed_files: int
    page: int
    page_size: int
    results: list[BatchFileResult] = Field(default_factory=list)


class HealthLiveResponse(BaseModel):
    """Response for GET /health/live."""

    status: Literal["ok"] = "ok"


class HealthReadyResponse(BaseModel):
    """Response for GET /health/ready."""

    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ready", "not_ready"]
    profile: str
    model_versions: dict[str, str]
    rules_version: str
