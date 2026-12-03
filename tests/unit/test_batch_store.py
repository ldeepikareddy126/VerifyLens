"""Redis-backed batch-store behavior."""

from __future__ import annotations

import asyncio

import pytest

from app.api.batch_store import BatchQueueFullError, BatchQueuePayload, RedisBatchStore


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.streams: dict[str, list[dict[str, str]]] = {}

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def eval(self, script: str, key_count: int, *args: object) -> str | int:
        if "XADD" in script:
            job_key, idempotency_ref, job_idem_key, payload_key, stream_key, stream_id_key = map(str, args[:6])
            payload, _ttl, enabled, job_id, idempotency_value, queue_enabled, queue_payload, max_queued = args[6:]
            existing = self.values.get(str(idempotency_ref))
            if enabled == "1" and existing and f"verifylens:batch:{existing}" in self.values:
                return existing
            if queue_enabled == "1" and len(self.streams.get(stream_key, [])) >= int(str(max_queued)):
                return "__QUEUE_FULL__"
            self.values[job_key] = str(payload)
            if enabled == "1":
                self.values[idempotency_ref] = str(job_id)
                self.values[job_idem_key] = str(idempotency_value)
            if queue_enabled == "1":
                self.values[payload_key] = str(queue_payload)
                stream_id = f"{len(self.streams.get(stream_key, [])) + 1}-0"
                self.values[stream_id_key] = stream_id
                self.streams.setdefault(stream_key, []).append({"id": stream_id, "job_id": str(job_id)})
            return str(job_id)

        job_key, job_idem_key, payload_key, stream_id_key, stream_key, job_id = map(str, args)
        idempotency_ref = self.values.get(job_idem_key)
        if idempotency_ref and self.values.get(idempotency_ref) == job_id:
            del self.values[idempotency_ref]
        payload = self.values.pop(job_key, None)
        if payload is None:
            return 0
        self.values.pop(job_idem_key, None)
        self.values.pop(payload_key, None)
        stream_id = self.values.pop(stream_id_key, None)
        if stream_id is not None:
            self.streams[stream_key] = [entry for entry in self.streams[stream_key] if entry["id"] != stream_id]
        return 1

    async def set(self, key: str, value: str, *, xx: bool, keepttl: bool) -> bool:
        if xx and key not in self.values:
            return False
        self.values[key] = value
        return True

    async def delete(self, key: str) -> int:
        return int(self.values.pop(key, None) is not None)


def test_idempotency_is_atomic_and_scoped_to_owner() -> None:
    async def run() -> None:
        redis = FakeRedis()
        store = RedisBatchStore(redis, "unit-test-key")
        first, created = await store.create_job(1, 3600, "client-a", "request-1")
        repeated, repeated_created = await store.create_job(1, 3600, "client-a", "request-1")
        other_owner, other_created = await store.create_job(1, 3600, "client-b", "request-1")

        stored_value = redis.values[store._job_key(first.job_id)]
        assert stored_value != first.to_json()
        assert "client-a" not in stored_value
        assert (await store.get_job(first.job_id)).owner == "client-a"
        assert created is True
        assert repeated_created is False
        assert repeated.job_id == first.job_id
        assert other_created is True
        assert other_owner.job_id != first.job_id

        assert await store.delete_job(first.job_id) is True
        assert await store.get_by_idempotency_key("client-a", "request-1") is None

    asyncio.run(run())


def test_stream_job_and_encrypted_payload_are_created_atomically() -> None:
    async def run() -> None:
        redis = FakeRedis()
        store = RedisBatchStore(redis, "unit-test-key")
        input_file = b"fictional identity document bytes"
        payload = BatchQueuePayload(
            request_id="request-123",
            scopes=frozenset({"extract"}),
            files=[input_file],
        )

        job, created = await store.create_job(
            total_files=1,
            ttl_seconds=3600,
            owner="client-a",
            idempotency_key="request-2",
            queue_payload=payload,
        )
        stored = redis.values[store._payload_key(job.job_id)]
        stream_entries = redis.streams["verifylens:batch:jobs"]

        assert created is True
        assert input_file.decode() not in stored
        assert len(stream_entries) == 1
        assert stream_entries[0]["job_id"] == job.job_id
        assert set(stream_entries[0]) == {"id", "job_id"}
        assert await store.get_job_payload(job.job_id) == payload

        repeated, repeated_created = await store.create_job(
            total_files=1,
            ttl_seconds=3600,
            owner="client-a",
            idempotency_key="request-2",
            queue_payload=payload,
        )
        assert repeated_created is False
        assert repeated.job_id == job.job_id
        assert len(stream_entries) == 1
        assert await store.delete_job(job.job_id) is True
        assert redis.streams["verifylens:batch:jobs"] == []

    asyncio.run(run())


def test_stream_queue_capacity_rejects_job_without_persisting_payload() -> None:
    async def run() -> None:
        redis = FakeRedis()
        store = RedisBatchStore(redis, "unit-test-key")
        payload = BatchQueuePayload(request_id="request", scopes=frozenset(), files=[b"file"])
        await store.create_job(1, 3600, "client-a", queue_payload=payload, max_queued_jobs=1)

        with pytest.raises(BatchQueueFullError):
            await store.create_job(1, 3600, "client-b", queue_payload=payload, max_queued_jobs=1)

        assert len(redis.streams["verifylens:batch:jobs"]) == 1
        assert len([key for key in redis.values if key.startswith("verifylens:batch:payload:")]) == 1

    asyncio.run(run())
