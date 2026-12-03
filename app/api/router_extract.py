"""Synchronous document extraction pipeline and router (POST /api/v1/extract)."""

from __future__ import annotations

import asyncio
import time
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Request, UploadFile

from app.api.uploads import read_upload_limited
from app.core.errors import RequestTimeoutError, ServiceUnavailableError
from app.core.metrics import STAGE_LATENCY_SECONDS
from app.core.security import AuthDep, require_extract_scope
from app.core.settings import settings
from app.core.tracing import stage_span
from app.entities.pipeline import run_entity_resolution
from app.ingest.pipeline import run_ingestion
from app.ocr.interface import OcrResult
from app.ocr.pipeline import run_ocr
from app.preprocess.pipeline import run_preprocessing
from app.validate.models import ExtractionResponse, QualityInfo, TelemetryInfo
from app.validate.pipeline import run_validation

router = APIRouter(prefix="/api/v1", tags=["extraction"])


def _execute_sync_pipeline(
    files_data: list[tuple[bytes, str | None]],
    request_id: str,
    rules: Any,
    ocr_engine: Any,
    ner_wrapper: Any,
    scopes: frozenset[str],
    document_hint: str | None = None,
    debug: bool = False,
    is_batch: bool = False,
) -> ExtractionResponse:
    """Execute all 5 pipeline stages synchronously inside a bounded thread executor."""
    pipeline_started_at = time.perf_counter()
    t_ing_total = 0.0
    t_pre_total = 0.0
    t_ocr_total = 0.0

    ocr_results: list[OcrResult] = []
    first_quality = None
    has_back = False

    for file_idx, (raw_bytes, side_hint) in enumerate(files_data):
        if side_hint and side_hint.upper() == "BACK":
            has_back = True
        if file_idx > 0:
            has_back = True

        # Stage 1: Ingestion & Quality Gate
        t_ing0 = time.perf_counter()
        with stage_span("ingest"):
            ingest_res = run_ingestion(
                data=raw_bytes,
                max_file_bytes=settings.max_file_bytes,
                quality_limits=rules.quality_limits,
                quality_thresholds=rules.quality_thresholds,
                side=side_hint,
                max_pdf_pages=settings.MAX_BATCH_PDF_PAGES if is_batch else settings.MAX_SYNC_PDF_PAGES,
                pdf_dpi=settings.PDF_RENDER_DPI,
                enforce_quality_gate=True,
                is_batch=is_batch,
            )
        t_ing = time.perf_counter() - t_ing0
        t_ing_total += t_ing * 1000.0
        STAGE_LATENCY_SECONDS.labels(stage="ingest").observe(t_ing)

        if first_quality is None:
            first_quality = ingest_res.overall_quality
        if len(ingest_res.pages) > 1:
            has_back = True

        pre_cfg = rules.get_preprocessing_config(document_hint)

        for page_item in ingest_res.pages:
            # Stage 2: OpenCV Preprocessing
            t_pre0 = time.perf_counter()
            with stage_span("preprocess"):
                pre_res = run_preprocessing(page_item.image, config=pre_cfg)
            t_pre = (time.perf_counter() - t_pre0) * 1000.0
            t_pre_total += t_pre
            STAGE_LATENCY_SECONDS.labels(stage="preprocess").observe(t_pre / 1000.0)

            # Stage 3: OCR
            t_ocr0 = time.perf_counter()
            with stage_span("ocr"):
                ocr_res = run_ocr(
                    engine=ocr_engine,
                    image=pre_res.processed_image,
                    transform_chain=pre_res.transform_chain,
                    page=page_item.page_index,
                )
            t_ocr = (time.perf_counter() - t_ocr0) * 1000.0
            t_ocr_total += t_ocr
            STAGE_LATENCY_SECONDS.labels(stage="ocr").observe(t_ocr / 1000.0)
            ocr_results.append(ocr_res)

    # Stage 4: Hybrid Entity Resolution
    t_ent0 = time.perf_counter()
    with stage_span("entities"):
        ent_res = run_entity_resolution(
            ocr_results=ocr_results,
            rules=rules,
            ner_wrapper=ner_wrapper,
            document_hint=document_hint,
        )
    STAGE_LATENCY_SECONDS.labels(stage="entities").observe(time.perf_counter() - t_ent0)

    assert first_quality is not None
    quality_info = QualityInfo(
        verdict=first_quality.verdict,
        sharpness=first_quality.metrics.sharpness,
        glare_ratio=first_quality.metrics.glare_ratio,
        contrast_stddev=first_quality.metrics.contrast_stddev,
        document_coverage=first_quality.metrics.document_coverage,
        warnings=first_quality.warnings,
    )

    profile = ocr_engine.get_profile() if ocr_engine else "cpu"
    telemetry = TelemetryInfo(
        profile=profile,
        ingestion_ms=round(t_ing_total, 2),
        preprocessing_ms=round(t_pre_total, 2),
        ocr_ms=round(t_ocr_total, 2),
        ner_regex_ms=ent_res.ner_regex_ms,
    )

    model_versions = {
        "ocr": settings.OCR_ENGINE_VERSION,
        "ner": settings.NER_MODEL_VERSION,
        "rules": rules.version,
    }

    raw_text = "\n".join(r.raw_text for r in ocr_results) if (debug and settings.ENABLE_DEBUG_OUTPUT) else None

    # Stage 5: Deterministic Validation & Confidence Gating
    t_val0 = time.perf_counter()
    with stage_span("validate"):
        response = run_validation(
            request_id=request_id,
            doc_type=ent_res.document_type,
            raw_fields=ent_res.fields,
            quality_info=quality_info,
            rules=rules,
            scopes=scopes,
            telemetry=telemetry,
            model_versions=model_versions,
            schema_version=settings.SCHEMA_VERSION,
            has_back_side=has_back,
            mrz_viz_mismatches=ent_res.mrz_viz_mismatches,
            ambiguous_fields=ent_res.ambiguous_fields,
            raw_ocr_text=raw_text,
            total_started_at=pipeline_started_at,
        )
    STAGE_LATENCY_SECONDS.labels(stage="validate").observe(time.perf_counter() - t_val0)
    return response


@router.post("/extract", response_model=ExtractionResponse)
async def extract_document(
    request: Request,
    auth: AuthDep,
    file: Annotated[UploadFile, File(description="Primary document image or PDF")],
    back_file: Annotated[UploadFile | None, File(description="Optional back side image (UC-2)")] = None,
    document_hint: Annotated[str | None, Form()] = None,
    side: Annotated[str | None, Form()] = None,
    debug: Annotated[bool, Form()] = False,
) -> ExtractionResponse:
    """Synchronous extraction and validation for one document (front/back or PDF)."""
    require_extract_scope(auth)
    ocr_engine = getattr(request.app.state, "ocr_engine", None)
    if ocr_engine is None or not ocr_engine.is_loaded():
        raise ServiceUnavailableError("OCR models are not loaded or ready")

    primary_bytes = await read_upload_limited(file, settings.max_file_bytes)
    files_data: list[tuple[bytes, str | None]] = [(primary_bytes, side)]
    if back_file is not None:
        back_bytes = await read_upload_limited(back_file, settings.max_file_bytes)
        files_data.append((back_bytes, "BACK"))

    loop = asyncio.get_running_loop()
    executor = request.app.state.executor
    gpu_sem: asyncio.Semaphore = request.app.state.gpu_semaphore
    timeout_s = (
        settings.REQUEST_TIMEOUT_S
        if getattr(request.app.state, "active_profile", "cpu") == "gpu"
        else settings.CPU_REQUEST_TIMEOUT_S
    )

    req_id = getattr(request.state, "request_id", "")
    rules = request.app.state.rules
    ner = getattr(request.app.state, "ner", None)

    try:
        async with gpu_sem:
            return await asyncio.wait_for(
                loop.run_in_executor(
                    executor,
                    _execute_sync_pipeline,
                    files_data,
                    req_id,
                    rules,
                    ocr_engine,
                    ner,
                    auth.scopes,
                    document_hint,
                    debug,
                ),
                timeout=timeout_s,
            )
    except TimeoutError as exc:
        raise RequestTimeoutError("Document processing exceeded hard per-request timeout") from exc
