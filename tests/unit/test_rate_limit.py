"""Per-credential request rate limiting."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.middleware import RateLimitMiddleware


class SharedRedis:
    def __init__(self) -> None:
        self.counters: dict[str, int] = {}

    async def eval(self, _script: str, _key_count: int, key: str, _ttl: int) -> int:
        self.counters[key] = self.counters.get(key, 0) + 1
        return self.counters[key]


class UnavailableRedis:
    async def eval(self, *_args: object) -> int:
        raise OSError("Redis unavailable")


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


def test_rate_limit_uses_shared_redis_counters_across_app_instances() -> None:
    redis = SharedRedis()
    apps = []
    for _ in range(2):
        app = FastAPI()
        app.state.redis = redis
        app.add_middleware(RateLimitMiddleware, requests_per_minute=1, redis_required=True)
        app.get("/resource")(lambda: {"ok": True})
        apps.append(TestClient(app))

    with apps[0] as first, apps[1] as second:
        assert first.get("/resource", headers={"X-API-Key": "shared-key"}).status_code == 200
        limited = second.get("/resource", headers={"X-API-Key": "shared-key"})
        assert limited.status_code == 429
        assert limited.headers["Retry-After"]
        assert all("shared-key" not in key for key in redis.counters)


def test_production_rate_limit_fails_closed_when_redis_is_unavailable() -> None:
    app = FastAPI()
    app.state.redis = UnavailableRedis()
    app.add_middleware(RateLimitMiddleware, requests_per_minute=10, redis_required=True)
    app.get("/resource")(lambda: {"ok": True})

    with TestClient(app) as client:
        response = client.get("/resource", headers={"X-API-Key": "key"})

    assert response.status_code == 503
    assert response.json()["code"] == "SERVICE_UNAVAILABLE"
