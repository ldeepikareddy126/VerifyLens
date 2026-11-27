"""Per-credential request rate limiting."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.middleware import RateLimitMiddleware


def test_rate_limit_is_per_credential_and_exempts_health() -> None:
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, requests_per_minute=1)

    @app.get("/resource")
    async def resource() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/health/live")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app) as client:
        assert client.get("/resource", headers={"X-API-Key": "key-a"}).status_code == 200
        assert client.get("/resource", headers={"X-API-Key": "key-a"}).status_code == 429
        assert client.get("/resource", headers={"X-API-Key": "key-b"}).status_code == 200
        assert client.get("/health/live", headers={"X-API-Key": "key-a"}).status_code == 200
