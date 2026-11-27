"""Redis-backed batch job state with fixed retention and idempotent submission."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from app.api.models import BatchFileResult, BatchJobState

_CREATE_JOB_SCRIPT = """
local enabled = ARGV[3]
if enabled == '1' then
    local existing = redis.call('GET', KEYS[2])
    if existing and redis.call('EXISTS', 'verifylens:batch:' .. existing) == 1 then
        return existing
    end
end
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
if enabled == '1' then
    redis.call('SET', KEYS[2], ARGV[4], 'EX', ARGV[2])
    redis.call('SET', KEYS[3], ARGV[5], 'EX', ARGV[2])
end
return ARGV[4]
"""

_DELETE_JOB_SCRIPT = """
if redis.call('EXISTS', KEYS[1]) == 0 then
    return 0
end
local idempotency_ref = redis.call('GET', KEYS[2])
if idempotency_ref then
    if redis.call('GET', idempotency_ref) == ARGV[1] then
        redis.call('DEL', idempotency_ref)
    end
end
redis.call('DEL', KEYS[1], KEYS[2])
return 1
"""


class BatchStoreUnavailableError(Exception):
    """Redis could not complete a batch-state operation."""


@dataclass
class BatchJobRecord:
    """Short-lived batch job state and results (TTL-governed, deleted on request)."""

    job_id: str
    status: BatchJobState
    total_files: int
    created_at: float
    ttl_seconds: int
    owner: str
    idempotency_ref: str | None = None
    results: list[BatchFileResult] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "job_id": self.job_id,
                "status": self.status,
                "total_files": self.total_files,
                "created_at": self.created_at,
                "ttl_seconds": self.ttl_seconds,
                "owner": self.owner,
                "idempotency_ref": self.idempotency_ref,
                "results": [result.model_dump(mode="json") for result in self.results],
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, value: str) -> BatchJobRecord:
        data = json.loads(value)
        data["results"] = [BatchFileResult.model_validate(result) for result in data["results"]]
        return cls(**data)


class RedisBatchStore:
    """Redis store for batch state; document bytes are never stored in Redis."""

    def __init__(self, redis: Any, encryption_key: str) -> None:
        self._redis = redis
        derived_key = base64.urlsafe_b64encode(hashlib.sha256(encryption_key.encode()).digest())
        self._cipher = Fernet(derived_key)

    def _encrypt(self, record: BatchJobRecord) -> str:
        return self._cipher.encrypt(record.to_json().encode()).decode()

    def _decrypt(self, value: str) -> BatchJobRecord:
        raw = self._cipher.decrypt(value.encode()).decode()
        return BatchJobRecord.from_json(raw)

    @staticmethod
    def _job_key(job_id: str) -> str:
        return f"verifylens:batch:{job_id}"

    @staticmethod
    def _idempotency_key(owner: str, key: str) -> str:
        digest = hashlib.sha256(f"{owner}\0{key}".encode()).hexdigest()
        return f"verifylens:batch:idempotency:{digest}"

    async def get_by_idempotency_key(self, owner: str, key: str) -> BatchJobRecord | None:
        ref = self._idempotency_key(owner, key)
        try:
            job_id = await self._redis.get(ref)
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store read failed") from exc
        if job_id is None:
            return None
        decoded_id = job_id.decode() if isinstance(job_id, bytes) else str(job_id)
        return await self.get_job(decoded_id)

    async def create_job(
        self,
        total_files: int,
        ttl_seconds: int,
        owner: str,
        idempotency_key: str | None = None,
    ) -> tuple[BatchJobRecord, bool]:
        import time
        import uuid

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        idempotency_ref = self._idempotency_key(owner, idempotency_key) if idempotency_key else None
        record = BatchJobRecord(
            job_id=job_id,
            status="QUEUED",
            total_files=total_files,
            created_at=time.time(),
            ttl_seconds=ttl_seconds,
            owner=owner,
            idempotency_ref=idempotency_ref,
        )
        unused_idempotency_key = f"verifylens:batch:idempotency:none:{job_id}"
        job_idempotency_key = f"verifylens:batch:job-idem:{job_id}"
        try:
            result = await self._redis.eval(
                _CREATE_JOB_SCRIPT,
                3,
                self._job_key(job_id),
                idempotency_ref or unused_idempotency_key,
                job_idempotency_key,
                self._encrypt(record),
                ttl_seconds,
                "1" if idempotency_ref else "0",
                job_id,
                idempotency_ref or "",
            )
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store write failed") from exc

        created_id = result.decode() if isinstance(result, bytes) else str(result)
        if created_id != job_id:
            existing = await self.get_job(created_id)
            if existing is None:
                raise BatchStoreUnavailableError("Idempotent batch job expired during lookup")
            return existing, False
        return record, True

    async def get_job(self, job_id: str) -> BatchJobRecord | None:
        try:
            value = await self._redis.get(self._job_key(job_id))
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store read failed") from exc
        if value is None:
            return None
        try:
            encrypted = value.decode() if isinstance(value, bytes) else value
            return self._decrypt(encrypted)
        except (UnicodeDecodeError, TypeError, ValueError, KeyError, InvalidToken) as exc:
            raise BatchStoreUnavailableError("Redis batch record is invalid") from exc

    async def update_job(self, job: BatchJobRecord) -> bool:
        try:
            return bool(await self._redis.set(self._job_key(job.job_id), self._encrypt(job), xx=True, keepttl=True))
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store update failed") from exc

    async def delete_job(self, job_id: str) -> bool:
        try:
            return bool(
                await self._redis.eval(
                    _DELETE_JOB_SCRIPT,
                    2,
                    self._job_key(job_id),
                    f"verifylens:batch:job-idem:{job_id}",
                    job_id,
                )
            )
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store delete failed") from exc
