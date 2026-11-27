"""Redis-backed batch-store behavior."""

from __future__ import annotations

import asyncio

from app.api.batch_store import RedisBatchStore


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def eval(self, script: str, key_count: int, *args: object) -> str | int:
        if key_count == 3:
            job_key, idempotency_ref, job_idem_key, payload, _ttl, enabled, job_id, idempotency_value = args
            existing = self.values.get(str(idempotency_ref))
            if enabled == "1" and existing and f"verifylens:batch:{existing}" in self.values:
                return existing
            self.values[str(job_key)] = str(payload)
            if enabled == "1":
                self.values[str(idempotency_ref)] = str(job_id)
                self.values[str(job_idem_key)] = str(idempotency_value)
            return str(job_id)

        job_key, job_idem_key, job_id = str(args[0]), str(args[1]), str(args[2])
        idempotency_ref = self.values.get(job_idem_key)
        if idempotency_ref and self.values.get(idempotency_ref) == job_id:
            del self.values[idempotency_ref]
        payload = self.values.pop(job_key, None)
        if payload is None:
            return 0
        self.values.pop(job_idem_key, None)
        return 1

    async def set(self, key: str, value: str, *, xx: bool, keepttl: bool) -> bool:
        if xx and key not in self.values:
            return False
        self.values[key] = value
        return True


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
