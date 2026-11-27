"""Quality pre-check endpoint (POST /api/v1/quality, UC-5)."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, File, Request, UploadFile

from app.api.models import QualityCheckResponse
from app.api.uploads import read_upload_limited
from app.core.security import AuthDep, require_extract_scope
from app.core.settings import settings
from app.ingest.pipeline import run_ingestion
from app.validate.models import QualityInfo

router = APIRouter(prefix="/api/v1", tags=["quality"])


def _run_quality_only(data: bytes, rules: Any) -> tuple[QualityInfo, list[str]]:
    ingest_res = run_ingestion(
        data=data,
        max_file_bytes=settings.max_file_bytes,
        quality_limits=rules.quality_limits,
        quality_thresholds=rules.quality_thresholds,
        enforce_quality_gate=False,
    )
    q = ingest_res.overall_quality
    info = QualityInfo(
        verdict=q.verdict,
        sharpness=q.metrics.sharpness,
        glare_ratio=q.metrics.glare_ratio,
        contrast_stddev=q.metrics.contrast_stddev,
        document_coverage=q.metrics.document_coverage,
        warnings=q.warnings,
    )
    return info, q.retake_hints


@router.post("/quality", response_model=QualityCheckResponse)
async def check_quality(
    request: Request,
    auth: AuthDep,
    file: Annotated[UploadFile, File(description="Document image or PDF to check quality")],
) -> QualityCheckResponse:
    """Quality pre-check only (no OCR) returning metrics, verdict, and retake hints."""
    require_extract_scope(auth)
    data = await read_upload_limited(file, settings.max_file_bytes)
    loop = asyncio.get_running_loop()
    info, hints = await loop.run_in_executor(
        request.app.state.executor,
        _run_quality_only,
        data,
        request.app.state.rules,
    )
    return QualityCheckResponse(
        request_id=getattr(request.state, "request_id", ""),
        quality=info,
        retake_hints=hints,
    )
