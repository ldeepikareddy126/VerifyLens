"""Batch ingestion, status polling, and immediate deletion endpoints (FR-API-04 to FR-API-07)."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, File, Header, Query, Request, Response, UploadFile

from app.api.batch_store import (
    BatchJobRecord,
    BatchQueueFullError,
    BatchQueuePayload,
    BatchStoreUnavailableError,
    RedisBatchStore,
)
from app.api.models import (
    BatchFileResult,
    BatchStatusResponse,
    BatchSubmitResponse,
    ErrorResponse,
)
from app.api.router_extract import _execute_sync_pipeline
from app.api.uploads import read_upload_limited
from app.core.errors import ErrorCode, FileTooLargeError, ServiceUnavailableError, VerifyLensError
from app.core.logging import get_logger, log_event
from app.core.security import AuthDep, require_extract_scope
from app.core.settings import settings

router = APIRouter(prefix="/api/v1/extract", tags=["batch"])
logger = get_logger("batch")


async def _process_batch_job(
    job: BatchJobRecord,
    files_payloads: list[bytes],
    request_id: str,
    rules: Any,
    ocr_engine: Any,
    ner: Any,
    scopes: frozenset[str],
    executor: Any,
    batch_store: RedisBatchStore,
) -> None:
    job.status = "RUNNING"
    if not await batch_store.update_job(job):
        return
    loop = asyncio.get_running_loop()
    results = list(job.results)
    completed_indexes = {result.file_index for result in results}

    for idx, raw_bytes in enumerate(files_payloads):
        if idx in completed_indexes:
            continue
        if await batch_store.get_job(job.job_id) is None:
            return
        try:
            file_data: list[tuple[bytes, str | None]] = [(raw_bytes, None)]
            res = await loop.run_in_executor(
                executor,
                _execute_sync_pipeline,
                file_data,
                f"{request_id}_{idx}",
                rules,
                ocr_engine,
                ner,
                scopes,
                None,
                False,
                True,
            )
            results.append(BatchFileResult(file_index=idx, status="SUCCEEDED", result=res))
        except VerifyLensError as exc:
            results.append(
                BatchFileResult(
                    file_index=idx,
                    status="FAILED",
                    error=ErrorResponse(
                        request_id=f"{request_id}_{idx}",
                        code=exc.code.value,
                        message=exc.message,
                        details=exc.details,
                    ),
                )
            )
        except Exception as exc:
            log_event(
                logger,
                40,
                "batch_file_processing_failed",
                error_code=ErrorCode.INTERNAL_ERROR.value,
                error_type=type(exc).__name__,
                request_id=f"{request_id}_{idx}",
            )
            results.append(
                BatchFileResult(
                    file_index=idx,
                    status="FAILED",
                    error=ErrorResponse(
                        request_id=f"{request_id}_{idx}",
                        code=ErrorCode.INTERNAL_ERROR.value,
                        message="Internal processing failure",
                    ),
                )
            )
        job.results = results
        if not await batch_store.update_job(job):
            return

    failed_count = sum(result.status == "FAILED" for result in results)
    if failed_count == 0:
        job.status = "COMPLETED"
    elif failed_count == job.total_files:
        job.status = "FAILED"
    else:
        job.status = "PARTIAL"
    await batch_store.update_job(job)


def _log_batch_task_failure(task: asyncio.Task[None]) -> None:
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        log_event(
            logger,
            40,
            "batch_job_processing_failed",
            error_code=ErrorCode.INTERNAL_ERROR.value,
            error_type=type(error).__name__,
        )


@router.post("/batch", response_model=BatchSubmitResponse, status_code=202)
async def submit_batch(
    request: Request,
    auth: AuthDep,
    files: Annotated[list[UploadFile], File(description="Up to 100 files, 200 MB total")],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=256)] = None,
) -> BatchSubmitResponse:
    """Asynchronous batch ingestion of up to 100 files and 200 MB (FR-API-04, FR-API-07)."""
    require_extract_scope(auth)
    ocr_engine = getattr(request.app.state, "ocr_engine", None)
    if ocr_engine is None or not ocr_engine.is_loaded():
        raise ServiceUnavailableError("OCR models are not loaded or ready")
    batch_store = getattr(request.app.state, "batch_store", None)
    if batch_store is None:
        raise ServiceUnavailableError("Batch storage is not configured")

    req_id = getattr(request.state, "request_id", "")

    if idempotency_key:
        try:
            existing = await batch_store.get_by_idempotency_key(auth.subject, idempotency_key)
        except BatchStoreUnavailableError as exc:
            raise ServiceUnavailableError("Batch storage is temporarily unavailable") from exc
        if existing is not None and existing.owner == auth.subject:
            return BatchSubmitResponse(
                request_id=req_id,
                job_id=existing.job_id,
                status=existing.status,
                total_files=existing.total_files,
            )

    if len(files) > settings.MAX_BATCH_FILES:
        raise FileTooLargeError(f"Batch exceeds maximum of {settings.MAX_BATCH_FILES} files")
    if not files:
        raise VerifyLensError(ErrorCode.INVALID_FILE, "Batch must contain at least one file")

    payloads: list[bytes] = []
    total_bytes = 0
    for uf in files:
        content = await read_upload_limited(uf, settings.max_file_bytes)
        total_bytes += len(content)
        if total_bytes > settings.max_batch_bytes:
            raise FileTooLargeError(f"Batch exceeds maximum of {settings.MAX_BATCH_MB} MB")
        payloads.append(content)

    try:
        job, created = await batch_store.create_job(
            total_files=len(payloads),
            ttl_seconds=settings.BATCH_TTL_HOURS * 3600,
            owner=auth.subject,
            idempotency_key=idempotency_key,
            queue_payload=(
                BatchQueuePayload(request_id=req_id, scopes=auth.scopes, files=payloads)
                if settings.BATCH_USE_REDIS_STREAMS
                else None
            ),
            stream_name=settings.BATCH_STREAM_NAME,
            max_queued_jobs=settings.BATCH_MAX_QUEUED_JOBS,
        )
    except BatchQueueFullError as exc:
        raise ServiceUnavailableError("Batch queue is at capacity") from exc
    except BatchStoreUnavailableError as exc:
        raise ServiceUnavailableError("Batch storage is temporarily unavailable") from exc

    if not created:
        return BatchSubmitResponse(
            request_id=req_id,
            job_id=job.job_id,
            status=job.status,
            total_files=job.total_files,
        )

    if settings.BATCH_USE_REDIS_STREAMS:
        return BatchSubmitResponse(
            request_id=req_id,
            job_id=job.job_id,
            status=job.status,
            total_files=job.total_files,
        )

    task = asyncio.create_task(
        _process_batch_job(
            job=job,
            files_payloads=payloads,
            request_id=req_id,
            rules=request.app.state.rules,
            ocr_engine=ocr_engine,
            ner=getattr(request.app.state, "ner", None),
            scopes=auth.scopes,
            executor=request.app.state.executor,
            batch_store=batch_store,
        )
    )
    task.add_done_callback(_log_batch_task_failure)

    return BatchSubmitResponse(
        request_id=req_id,
        job_id=job.job_id,
        status=job.status,
        total_files=job.total_files,
    )


@router.get("/batch/{job_id}", response_model=BatchStatusResponse)
async def get_batch_status(
    request: Request,
    auth: AuthDep,
    job_id: str,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 25,
) -> BatchStatusResponse:
    """Return batch job state, counts, and paged per-file results."""
    require_extract_scope(auth)
    batch_store = getattr(request.app.state, "batch_store", None)
    if batch_store is None:
        raise ServiceUnavailableError("Batch storage is not configured")
    req_id = getattr(request.state, "request_id", "")
    try:
        job = await batch_store.get_job(job_id)
    except BatchStoreUnavailableError as exc:
        raise ServiceUnavailableError("Batch storage is temporarily unavailable") from exc
    if job is None or job.owner != auth.subject:
        raise VerifyLensError(ErrorCode.NOT_FOUND, "Batch job not found or expired", status_code=404)

    start = (page - 1) * page_size
    paged = job.results[start : start + page_size]
    failed = sum(1 for r in job.results if r.status == "FAILED")

    return BatchStatusResponse(
        request_id=req_id,
        job_id=job.job_id,
        status=job.status,
        total_files=job.total_files,
        completed_files=len(job.results),
        failed_files=failed,
        page=page,
        page_size=page_size,
        results=paged,
    )


@router.delete("/batch/{job_id}", status_code=204)
async def delete_batch_job(
    request: Request,
    auth: AuthDep,
    job_id: str,
) -> Response:
    """Purge batch job data immediately (FR-API-05, NFR-SEC-05)."""
    require_extract_scope(auth)
    batch_store = getattr(request.app.state, "batch_store", None)
    if batch_store is None:
        raise ServiceUnavailableError("Batch storage is not configured")
    try:
        job = await batch_store.get_job(job_id)
        deleted = (
            job is not None
            and job.owner == auth.subject
            and await batch_store.delete_job(job_id, stream_name=settings.BATCH_STREAM_NAME)
        )
    except BatchStoreUnavailableError as exc:
        raise ServiceUnavailableError("Batch storage is temporarily unavailable") from exc
    if not deleted:
        raise VerifyLensError(ErrorCode.NOT_FOUND, "Batch job not found", status_code=404)
    return Response(status_code=204)
