"""Redis Streams consumer-group operations for durable batch jobs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from redis.exceptions import ResponseError

_ATTEMPT_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""


@dataclass(frozen=True)
class BatchQueueMessage:
    """A stream entry containing only a batch job identifier."""

    message_id: str
    job_id: str


class RedisStreamBatchQueue:
    """At-least-once queue with consumer-group recovery and bounded stream retention."""

    def __init__(
        self,
        redis: Any,
        stream_name: str,
        consumer_group: str,
        block_ms: int,
        claim_idle_ms: int,
        retention_seconds: int,
    ) -> None:
        self._redis = redis
        self._stream_name = stream_name
        self._consumer_group = consumer_group
        self._block_ms = block_ms
        self._claim_idle_ms = claim_idle_ms
        self._retention_seconds = retention_seconds
        self._group_ready = False

    async def ensure_consumer_group(self) -> None:
        if self._group_ready:
            return
        try:
            await self._redis.xgroup_create(
                self._stream_name,
                self._consumer_group,
                id="0",
                mkstream=True,
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._group_ready = True

    @staticmethod
    def _message(entry: Any) -> BatchQueueMessage | None:
        message_id, fields = entry
        job_id = fields.get("job_id")
        if isinstance(job_id, bytes):
            job_id = job_id.decode()
        if not isinstance(job_id, str) or not job_id:
            return None
        if isinstance(message_id, bytes):
            message_id = message_id.decode()
        return BatchQueueMessage(message_id=str(message_id), job_id=job_id)

    async def next_message(self, consumer: str) -> BatchQueueMessage | None:
        await self.ensure_consumer_group()
        pending = await self._redis.xreadgroup(
            self._consumer_group,
            consumer,
            {self._stream_name: "0"},
            count=1,
        )
        if pending:
            for _stream, entries in pending:
                for entry in entries:
                    message = self._message(entry)
                    if message is not None:
                        return message

        claimed = await self._redis.xautoclaim(
            self._stream_name,
            self._consumer_group,
            consumer,
            min_idle_time=self._claim_idle_ms,
            start_id="0-0",
            count=1,
        )
        if len(claimed) > 1 and claimed[1]:
            message = self._message(claimed[1][0])
            if message is not None:
                return message

        response = await self._redis.xreadgroup(
            self._consumer_group,
            consumer,
            {self._stream_name: ">"},
            count=1,
            block=self._block_ms,
        )
        if not response:
            return None
        for _stream, entries in response:
            for entry in entries:
                message = self._message(entry)
                if message is not None:
                    return message
        return None

    async def record_attempt(self, message_id: str) -> int:
        digest = hashlib.sha256(message_id.encode()).hexdigest()
        return int(
            await self._redis.eval(
                _ATTEMPT_SCRIPT,
                1,
                f"verifylens:batch:attempt:{digest}",
                self._retention_seconds,
            )
        )

    async def acknowledge(self, message_id: str) -> None:
        await self._redis.xack(self._stream_name, self._consumer_group, message_id)
        await self._redis.xdel(self._stream_name, message_id)
        digest = hashlib.sha256(message_id.encode()).hexdigest()
        await self._redis.delete(f"verifylens:batch:attempt:{digest}")
