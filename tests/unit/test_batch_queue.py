"""Redis Streams batch consumer-group behavior."""

from __future__ import annotations

import asyncio

from app.api.batch_queue import RedisStreamBatchQueue


class FakeStreamRedis:
    def __init__(self) -> None:
        self.created_groups: list[tuple[str, str]] = []
        self.acked: list[tuple[str, str, str]] = []
        self.deleted: list[tuple[str, str]] = []
        self.attempts: dict[str, int] = {}
        self.read_count = 0
        self.claim_count = 0
        self.pending_response: list[tuple[str, list[tuple[str, dict[str, str]]]]] = []

    async def xgroup_create(self, stream: str, group: str, **_kwargs: object) -> None:
        self.created_groups.append((stream, group))

    async def xautoclaim(self, *_args: object, **_kwargs: object) -> tuple[str, list[object], list[object]]:
        self.claim_count += 1
        return "0-0", [], []

    async def xreadgroup(
        self,
        _group: str,
        _consumer: str,
        streams: dict[str, str],
        **_kwargs: object,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        if next(iter(streams.values())) == "0":
            return self.pending_response
        self.read_count += 1
        return [("stream", [("1-0", {"job_id": "job_123"})])]

    async def eval(self, _script: str, _key_count: int, key: str, _ttl: int) -> int:
        self.attempts[key] = self.attempts.get(key, 0) + 1
        return self.attempts[key]

    async def xack(self, stream: str, group: str, message_id: str) -> int:
        self.acked.append((stream, group, message_id))
        return 1

    async def xdel(self, stream: str, message_id: str) -> int:
        self.deleted.append((stream, message_id))
        return 1

    async def delete(self, key: str) -> int:
        self.attempts.pop(key, None)
        return 1


def test_stream_queue_reads_group_messages_and_tracks_attempts() -> None:
    async def run() -> None:
        redis = FakeStreamRedis()
        queue = RedisStreamBatchQueue(
            redis=redis,
            stream_name="verifylens:batch:jobs",
            consumer_group="verifylens-workers",
            block_ms=10,
            claim_idle_ms=1000,
            retention_seconds=3600,
        )

        message = await queue.next_message("worker-1")
        assert message is not None
        assert (message.message_id, message.job_id) == ("1-0", "job_123")
        assert redis.created_groups == [("verifylens:batch:jobs", "verifylens-workers")]
        assert redis.read_count == 1
        assert await queue.record_attempt(message.message_id) == 1
        assert await queue.record_attempt(message.message_id) == 2

        await queue.acknowledge(message.message_id)
        assert redis.acked == [("verifylens:batch:jobs", "verifylens-workers", "1-0")]
        assert redis.deleted == [("verifylens:batch:jobs", "1-0")]

    asyncio.run(run())


def test_stream_queue_resumes_own_pending_before_claiming_or_reading_new_jobs() -> None:
    async def run() -> None:
        redis = FakeStreamRedis()
        redis.pending_response = [("stream", [("2-0", {"job_id": "job_pending"})])]
        queue = RedisStreamBatchQueue(
            redis=redis,
            stream_name="verifylens:batch:jobs",
            consumer_group="verifylens-workers",
            block_ms=10,
            claim_idle_ms=1000,
            retention_seconds=3600,
        )

        message = await queue.next_message("worker-1")

        assert message is not None
        assert (message.message_id, message.job_id) == ("2-0", "job_pending")
        assert redis.claim_count == 0
        assert redis.read_count == 0

    asyncio.run(run())
