"""Health probes and Prometheus metrics endpoints (FR-OCR-01, FR-OCR-07, DEP-05)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import ORJSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.models import HealthLiveResponse, HealthReadyResponse
from app.core.security import AuthDep
from app.core.settings import settings

router = APIRouter(tags=["operations"])


@router.get("/health/live", response_model=HealthLiveResponse)
async def health_live() -> HealthLiveResponse:
    """Liveness probe: process is up."""
    return HealthLiveResponse(status="ok")


@router.get("/health/ready", response_model=HealthReadyResponse)
async def health_ready(request: Request) -> ORJSONResponse:
    """Readiness probe: passes only when models are loaded and warmed up."""
    ready = bool(getattr(request.app.state, "ready", False)) and not bool(
        getattr(request.app.state, "shutting_down", False)
    )
    profile = getattr(request.app.state, "active_profile", "cpu")
    rules = getattr(request.app.state, "rules", None)
    rules_version = rules.version if rules else settings.RULES_VERSION

    payload = HealthReadyResponse(
        status="ready" if ready else "not_ready",
        profile=profile,
        model_versions={
            "ocr": settings.OCR_ENGINE_VERSION,
            "ner": settings.NER_MODEL_VERSION,
            "rules": rules_version,
        },
        rules_version=rules_version,
    )
    return ORJSONResponse(
        status_code=200 if ready else 503,
        content=payload.model_dump(),
    )


@router.get("/metrics")
async def prometheus_metrics(auth: AuthDep) -> Response:
    """Prometheus scrape endpoint (NFR-OBS-02)."""
    _ = auth
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
