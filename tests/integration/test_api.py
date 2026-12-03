"""API contract and integration tests (TST-07, TST-08)."""

from __future__ import annotations

import time

from app.api.batch_store import BatchJobRecord
from app.core.settings import settings


def test_health_and_schema_endpoints(api_client) -> None:
    live = api_client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"

    ready = api_client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    schema = api_client.get("/api/v1/schema/PAN")
    assert schema.status_code == 200
    data = schema.json()
    assert data["document_type"] == "PAN"
    assert "document_number" in data["mandatory_fields"]


def test_extract_and_quality_and_errors(api_client, sharp_png_bytes) -> None:
    # Quality pre-check
    q_resp = api_client.post(
        "/api/v1/quality",
        files={"file": ("pan.png", sharp_png_bytes, "image/png")},
        headers={"X-Request-ID": "req_custom_123"},
    )
    assert q_resp.status_code == 200
    assert q_resp.headers["X-Request-ID"] == "req_custom_123"
    assert q_resp.json()["quality"]["verdict"] in ("PASS", "WARN")

    # Synchronous extraction
    ex_resp = api_client.post(
        "/api/v1/extract",
        files={"file": ("pan.png", sharp_png_bytes, "image/png")},
        headers={"X-Request-ID": "req_pan_001"},
    )
    assert ex_resp.status_code == 200
    body = ex_resp.json()
    assert body["request_id"] == "req_pan_001"
    assert body["status"] == "VERIFIED"
    assert body["document_type"] == "PAN"
    assert body["fields"]["document_number"]["value"] == "ABCPS1234K"

    # Unsupported media type -> 415
    bad_resp = api_client.post(
        "/api/v1/extract",
        files={"file": ("bad.bin", b"NOT_AN_IMAGE_PAYLOAD_123456", "application/octet-stream")},
    )
    assert bad_resp.status_code == 415
    assert bad_resp.json()["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_batch_status_and_deletion_are_owner_scoped(api_client) -> None:
    class FakeBatchStore:
        def __init__(self) -> None:
            self.job: BatchJobRecord | None = BatchJobRecord(
                job_id="job_test",
                status="QUEUED",
                total_files=1,
                created_at=time.time(),
                ttl_seconds=3600,
                owner="anonymous-dev",
            )

        async def get_job(self, job_id: str) -> BatchJobRecord | None:
            return self.job if self.job is not None and job_id == self.job.job_id else None

        async def delete_job(self, job_id: str, stream_name: str = "verifylens:batch:jobs") -> bool:
            if self.job is None or job_id != self.job.job_id:
                return False
            self.job = None
            return True

    store = FakeBatchStore()
    api_client.app.state.batch_store = store

    assert api_client.get("/api/v1/extract/batch/job_test").status_code == 200
    assert store.job is not None
    store.job.owner = "another-client"
    assert api_client.get("/api/v1/extract/batch/job_test").status_code == 404
    assert store.job is not None
    store.job.owner = "anonymous-dev"
    assert api_client.delete("/api/v1/extract/batch/job_test").status_code == 204


def test_batch_submit_queues_encrypted_worker_payload_in_stream_mode(api_client, sharp_png_bytes, monkeypatch) -> None:
    class FakeBatchStore:
        def __init__(self) -> None:
            self.job: BatchJobRecord | None = None
            self.payload = None
            self.stream_name = ""

        async def create_job(self, **kwargs):
            self.payload = kwargs["queue_payload"]
            self.stream_name = kwargs["stream_name"]
            self.job = BatchJobRecord(
                job_id="job_stream",
                status="QUEUED",
                total_files=kwargs["total_files"],
                created_at=time.time(),
                ttl_seconds=kwargs["ttl_seconds"],
                owner=kwargs["owner"],
            )
            return self.job, True

    store = FakeBatchStore()
    api_client.app.state.batch_store = store
    monkeypatch.setattr(settings, "BATCH_USE_REDIS_STREAMS", True)

    response = api_client.post(
        "/api/v1/extract/batch",
        files=[("files", ("specimen.png", sharp_png_bytes, "image/png"))],
    )

    assert response.status_code == 202
    assert response.json()["status"] == "QUEUED"
    assert store.payload is not None
    assert store.payload.files == [sharp_png_bytes]
    assert store.stream_name == settings.BATCH_STREAM_NAME


def test_metrics_endpoint_requires_auth_when_auth_is_configured(api_client, monkeypatch) -> None:
    monkeypatch.setattr(settings, "API_KEYS", ["metrics-client-key"])
    monkeypatch.setattr(settings, "ADMIN_API_KEYS", [])
    monkeypatch.setattr(settings, "JWT_SECRET", "")

    assert api_client.get("/metrics").status_code == 401
    response = api_client.get("/metrics", headers={"X-API-Key": "metrics-client-key"})
    assert response.status_code == 200
