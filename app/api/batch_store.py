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
if ARGV[6] == '1' and redis.call('XLEN', KEYS[5]) >= tonumber(ARGV[8]) then
    return '__QUEUE_FULL__'
end
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
if enabled == '1' then
    redis.call('SET', KEYS[2], ARGV[4], 'EX', ARGV[2])
    redis.call('SET', KEYS[3], ARGV[5], 'EX', ARGV[2])
end
if ARGV[6] == '1' then
    redis.call('SET', KEYS[4], ARGV[7], 'EX', ARGV[2])
    local stream_id = redis.call('XADD', KEYS[5], '*', 'job_id', ARGV[4])
    redis.call('SET', KEYS[6], stream_id, 'EX', ARGV[2])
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
local stream_id = redis.call('GET', KEYS[4])
if stream_id then
    redis.call('XDEL', KEYS[5], stream_id)
end
redis.call('DEL', KEYS[1], KEYS[2], KEYS[3], KEYS[4])
return 1
"""


class BatchStoreUnavailableError(Exception):
    """Redis could not complete a batch-state operation."""


class BatchQueueFullError(BatchStoreUnavailableError):
    """The durable batch queue reached its configured admission limit."""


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


@dataclass(frozen=True)
class BatchQueuePayload:
    """Encrypted, expiring input required by a durable batch worker."""

    request_id: str
    scopes: frozenset[str]
    files: list[bytes]


class RedisBatchStore:
    """Redis store for encrypted, TTL-bound batch state and input payloads."""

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

    @staticmethod
    def _payload_key(job_id: str) -> str:
        return f"verifylens:batch:payload:{job_id}"

    @staticmethod
    def _stream_id_key(job_id: str) -> str:
        return f"verifylens:batch:stream-id:{job_id}"

    def _encrypt_queue_payload(self, payload: BatchQueuePayload) -> str:
        data = {
            "request_id": payload.request_id,
            "scopes": sorted(payload.scopes),
            "files": [base64.b64encode(file_bytes).decode("ascii") for file_bytes in payload.files],
        }
        return self._cipher.encrypt(json.dumps(data, separators=(",", ":")).encode()).decode()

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
        queue_payload: BatchQueuePayload | None = None,
        stream_name: str = "verifylens:batch:jobs",
        max_queued_jobs: int = 10_000,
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
        encrypted_payload = self._encrypt_queue_payload(queue_payload) if queue_payload is not None else ""
        try:
            result = await self._redis.eval(
                _CREATE_JOB_SCRIPT,
                6,
                self._job_key(job_id),
                idempotency_ref or unused_idempotency_key,
                job_idempotency_key,
                self._payload_key(job_id),
                stream_name,
                self._stream_id_key(job_id),
                self._encrypt(record),
                ttl_seconds,
                "1" if idempotency_ref else "0",
                job_id,
                idempotency_ref or "",
                "1" if queue_payload is not None else "0",
                encrypted_payload,
                max_queued_jobs,
            )
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store write failed") from exc

        created_id = result.decode() if isinstance(result, bytes) else str(result)
        if created_id == "__QUEUE_FULL__":
            raise BatchQueueFullError("Redis batch queue reached its configured capacity")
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

    async def get_job_payload(self, job_id: str) -> BatchQueuePayload | None:
        try:
            value = await self._redis.get(self._payload_key(job_id))
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch payload read failed") from exc
        if value is None:
            return None
        try:
            encrypted = value.decode() if isinstance(value, bytes) else value
            data = json.loads(self._cipher.decrypt(encrypted.encode()).decode())
            files = data["files"]
            scopes = data["scopes"]
            if (
                not isinstance(data["request_id"], str)
                or not isinstance(files, list)
                or not all(isinstance(item, str) for item in files)
                or not isinstance(scopes, list)
                or not all(isinstance(item, str) for item in scopes)
            ):
                raise ValueError("Invalid batch payload shape")
            return BatchQueuePayload(
                request_id=data["request_id"],
                scopes=frozenset(scopes),
                files=[base64.b64decode(item, validate=True) for item in files],
            )
        except (UnicodeDecodeError, TypeError, ValueError, KeyError, InvalidToken) as exc:
            raise BatchStoreUnavailableError("Redis batch payload is invalid") from exc

    async def delete_job_payload(self, job_id: str) -> None:
        try:
            await self._redis.delete(self._payload_key(job_id), self._stream_id_key(job_id))
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch payload delete failed") from exc

    async def update_job(self, job: BatchJobRecord) -> bool:
        try:
            return bool(await self._redis.set(self._job_key(job.job_id), self._encrypt(job), xx=True, keepttl=True))
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store update failed") from exc

    async def delete_job(
        self,
        job_id: str,
        stream_name: str = "verifylens:batch:jobs",
    ) -> bool:
        try:
            return bool(
                await self._redis.eval(
                    _DELETE_JOB_SCRIPT,
                    5,
                    self._job_key(job_id),
                    f"verifylens:batch:job-idem:{job_id}",
                    self._payload_key(job_id),
                    self._stream_id_key(job_id),
                    stream_name,
                    job_id,
                )
            )
        except Exception as exc:
            raise BatchStoreUnavailableError("Redis batch-store delete failed") from exc
