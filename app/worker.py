"""Redis Streams batch worker entry point."""

from __future__ import annotations

import asyncio
import os
import socket
from typing import Any

from app.api.batch_queue import BatchQueueMessage, RedisStreamBatchQueue
from app.api.batch_store import BatchJobRecord, RedisBatchStore
from app.api.models import BatchFileResult, ErrorResponse
from app.api.router_batch import _process_batch_job
from app.core.errors import ErrorCode
from app.core.logging import get_logger, log_event
from app.core.settings import settings

logger = get_logger("batch_worker")


async def _fail_remaining_files(job: BatchJobRecord, store: RedisBatchStore, request_id: str) -> None:
    completed = {result.file_index for result in job.results}
    for file_index in range(job.total_files):
        if file_index not in completed:
            job.results.append(
                BatchFileResult(
                    file_index=file_index,
                    status="FAILED",
                    error=ErrorResponse(
                        request_id=f"{request_id}_{file_index}",
                        code=ErrorCode.SERVICE_UNAVAILABLE.value,
                        message="Batch worker could not complete this file",
                    ),
                )
            )
    job.results.sort(key=lambda result: result.file_index)
    job.status = "PARTIAL" if any(result.status == "SUCCEEDED" for result in job.results) else "FAILED"
    await store.update_job(job)


async def _handle_message(app: Any, queue: RedisStreamBatchQueue, message: BatchQueueMessage) -> float:
    store: RedisBatchStore = app.state.batch_store
    attempts = await queue.record_attempt(message.message_id)
    job = await store.get_job(message.job_id)
    if job is None:
        await queue.acknowledge(message.message_id)
        return 0
    if job.status in {"COMPLETED", "PARTIAL", "FAILED", "EXPIRED"}:
        await queue.acknowledge(message.message_id)
        await store.delete_job_payload(job.job_id)
        return 0

    try:
        payload = await store.get_job_payload(job.job_id)
        if payload is None or len(payload.files) != job.total_files:
            await _fail_remaining_files(job, store, payload.request_id if payload else message.job_id)
            await queue.acknowledge(message.message_id)
            await store.delete_job_payload(job.job_id)
            return 0
        await _process_batch_job(
            job=job,
            files_payloads=payload.files,
            request_id=payload.request_id,
            rules=app.state.rules,
            ocr_engine=app.state.ocr_engine,
            ner=getattr(app.state, "ner", None),
            scopes=payload.scopes,
            executor=app.state.executor,
            batch_store=store,
        )
    except Exception as exc:
        log_event(
            logger,
            40,
            "batch_worker_attempt_failed",
            error_code=ErrorCode.SERVICE_UNAVAILABLE.value,
            error_type=type(exc).__name__,
            attempt=attempts,
        )
        if attempts > settings.BATCH_MAX_RETRIES:
            latest = await store.get_job(job.job_id)
            if latest is not None:
                await _fail_remaining_files(latest, store, message.job_id)
            await queue.acknowledge(message.message_id)
            await store.delete_job_payload(job.job_id)
            return 0
        return float(min(2 ** (attempts - 1), 60))

    latest = await store.get_job(job.job_id)
    if latest is None or latest.status in {"COMPLETED", "PARTIAL", "FAILED"}:
        await queue.acknowledge(message.message_id)
        await store.delete_job_payload(job.job_id)
    return 0


async def run_worker() -> None:
    """Run one worker consumer; unacknowledged jobs are reclaimed after a crash."""
    from app.main import create_app

    if not settings.BATCH_USE_REDIS_STREAMS:
        raise RuntimeError("Set VERIFYLENS_BATCH_USE_REDIS_STREAMS=true to run the batch worker")

    app = create_app()
    async with app.router.lifespan_context(app):
        if app.state.redis is None or app.state.batch_store is None:
            raise RuntimeError("Redis batch storage is required to run the batch worker")
        if not app.state.ocr_engine.is_loaded():
            raise RuntimeError("OCR must be loaded before the batch worker starts")

        queue = RedisStreamBatchQueue(
            redis=app.state.redis,
            stream_name=settings.BATCH_STREAM_NAME,
            consumer_group=settings.BATCH_CONSUMER_GROUP,
            block_ms=settings.BATCH_WORKER_BLOCK_MS,
            claim_idle_ms=settings.BATCH_CLAIM_IDLE_MS,
            retention_seconds=settings.BATCH_TTL_HOURS * 3600,
        )
        consumer = f"{socket.gethostname()}-{os.getpid()}"
        while True:
            try:
                message = await queue.next_message(consumer)
                if message is not None:
                    retry_delay = await _handle_message(app, queue, message)
                    if retry_delay:
                        await asyncio.sleep(retry_delay)
            except Exception as exc:
                log_event(
                    logger,
                    40,
                    "batch_worker_loop_failed",
                    error_code=ErrorCode.SERVICE_UNAVAILABLE.value,
                    error_type=type(exc).__name__,
                )
                await asyncio.sleep(1)


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
