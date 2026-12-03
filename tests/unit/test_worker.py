"""Durable batch worker retry behavior."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import app.worker as batch_worker
from app.api.batch_queue import BatchQueueMessage
from app.api.batch_store import BatchJobRecord, BatchQueuePayload


class FakeStore:
    def __init__(self) -> None:
        self.job = BatchJobRecord(
            job_id="job_123",
            status="QUEUED",
            total_files=1,
            created_at=1,
            ttl_seconds=3600,
            owner="test",
        )
        self.deleted_payloads: list[str] = []

    async def get_job(self, _job_id: str) -> BatchJobRecord:
        return self.job

    async def get_job_payload(self, _job_id: str) -> BatchQueuePayload:
        return BatchQueuePayload(request_id="request_123", scopes=frozenset(), files=[b"file"])

    async def delete_job_payload(self, job_id: str) -> None:
        self.deleted_payloads.append(job_id)

    async def update_job(self, job: BatchJobRecord) -> bool:
        self.job = job
        return True


class FakeQueue:
    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        self.acknowledged: list[str] = []

    async def record_attempt(self, _message_id: str) -> int:
        return self.attempts

    async def acknowledge(self, message_id: str) -> None:
        self.acknowledged.append(message_id)


def test_worker_retries_transient_processing_failure_with_backoff(monkeypatch) -> None:
    async def run() -> None:
        monkeypatch.setattr(batch_worker.settings, "BATCH_MAX_RETRIES", 3)

        async def fail_processing(**_kwargs: object) -> None:
            raise RuntimeError("temporary storage failure")

        monkeypatch.setattr(batch_worker, "_process_batch_job", fail_processing)
        store = FakeStore()
        queue = FakeQueue(attempts=3)
        app = SimpleNamespace(
            state=SimpleNamespace(
                batch_store=store,
                rules=None,
                ocr_engine=None,
                ner=None,
                executor=None,
            )
        )

        delay = await batch_worker._handle_message(
            app,
            queue,
            BatchQueueMessage(message_id="1-0", job_id="job_123"),
        )

        assert delay == 4.0
        assert queue.acknowledged == []
        assert store.deleted_payloads == []

    asyncio.run(run())


def test_worker_marks_job_failed_after_retry_limit(monkeypatch) -> None:
    async def run() -> None:
        monkeypatch.setattr(batch_worker.settings, "BATCH_MAX_RETRIES", 3)

        async def fail_processing(**_kwargs: object) -> None:
            raise RuntimeError("persistent storage failure")

        monkeypatch.setattr(batch_worker, "_process_batch_job", fail_processing)
        store = FakeStore()
        queue = FakeQueue(attempts=4)
        app = SimpleNamespace(
            state=SimpleNamespace(
                batch_store=store,
                rules=None,
                ocr_engine=None,
                ner=None,
                executor=None,
            )
        )

        delay = await batch_worker._handle_message(
            app,
            queue,
            BatchQueueMessage(message_id="1-0", job_id="job_123"),
        )

        assert delay == 0
        assert queue.acknowledged == ["1-0"]
        assert store.deleted_payloads == ["job_123"]
        assert store.job.status == "FAILED"
        assert len(store.job.results) == 1

    asyncio.run(run())
