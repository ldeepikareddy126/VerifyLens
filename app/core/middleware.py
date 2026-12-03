"""Request ID, concurrency limiting, and timeout middleware (FR-API-02, NFR-PERF-06, NFR-REL-02)."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import ORJSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.core.errors import ErrorCode
from app.core.logging import get_logger, log_event, request_id_var
from app.core.metrics import (
    END_TO_END_LATENCY_SECONDS,
    IN_FLIGHT_REQUESTS,
    RATE_LIMIT_429_TOTAL,
    REQUESTS_TOTAL,
)

logger = get_logger("middleware")
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,64}\Z")
_BATCH_JOB_PATH_PATTERN = re.compile(r"/api/v1/extract/batch/[^/]+\Z")
_SCHEMA_PATH_PATTERN = re.compile(r"/api/v1/schema/[^/]+\Z")
_RATE_LIMIT_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""


def _normalize_request_id(value: str | None) -> str:
    """Keep caller-provided request IDs bounded and safe for logs and response headers."""
    candidate = value.strip() if value else ""
    if _REQUEST_ID_PATTERN.fullmatch(candidate):
        return candidate
    return f"req_{uuid.uuid4().hex[:12]}"


def _metric_endpoint_label(path: str, route_path: str | None = None) -> str:
    """Return bounded-cardinality route labels without exposing arbitrary URL path data."""
    if route_path:
        return route_path
    if _BATCH_JOB_PATH_PATTERN.fullmatch(path):
        return "/api/v1/extract/batch/{job_id}"
    if _SCHEMA_PATH_PATTERN.fullmatch(path):
        return "/api/v1/schema/{document_type}"
    if path in {
        "/api/v1/extract",
        "/api/v1/extract/batch",
        "/api/v1/quality",
        "/health/live",
        "/health/ready",
        "/metrics",
    }:
        return path
    return "unmatched"


def _endpoint_for_request(request: Request) -> str:
    route_path = getattr(request.scope.get("route"), "path", None)
    return _metric_endpoint_label(request.url.path, route_path)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns/echoes X-Request-ID and logs request completion without PII."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = _normalize_request_id(request.headers.get("X-Request-ID"))
        token = request_id_var.set(req_id)
        request.state.request_id = req_id
        start = time.perf_counter()

        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start) * 1000.0
            response.headers["X-Request-ID"] = req_id

            if not request.url.path.startswith("/health") and request.url.path != "/metrics":
                endpoint = _endpoint_for_request(request)
                profile = getattr(request.app.state, "active_profile", "cpu")
                END_TO_END_LATENCY_SECONDS.labels(
                    endpoint=endpoint,
                    profile=profile,
                ).observe(duration_ms / 1000.0)
                REQUESTS_TOTAL.labels(
                    endpoint=endpoint,
                    status=str(response.status_code),
                    error_code="",
                ).inc()
                log_event(
                    logger,
                    20,
                    "request_completed",
                    endpoint=endpoint,
                    method=request.method,
                    http_status=response.status_code,
                    duration_ms=round(duration_ms, 2),
                )
            return response
        finally:
            request_id_var.reset(token)


class ConcurrencyLimitMiddleware(BaseHTTPMiddleware):
    """Enforces MAX_CONCURRENT_REQUESTS; sheds excess load with 429 within 50ms (NFR-PERF-06)."""

    def __init__(self, app: ASGIApp, max_concurrent: int = 4) -> None:
        super().__init__(app)
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        # Never shed health or metrics probes
        if request.url.path.startswith("/health") or request.url.path == "/metrics":
            return await call_next(request)

        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=0.025)
        except TimeoutError:
            req_id = getattr(request.state, "request_id", request_id_var.get(""))
            endpoint = _endpoint_for_request(request)
            RATE_LIMIT_429_TOTAL.labels(endpoint=endpoint).inc()
            REQUESTS_TOTAL.labels(
                endpoint=endpoint,
                status="429",
                error_code=ErrorCode.TOO_MANY_REQUESTS.value,
            ).inc()
            return ORJSONResponse(
                status_code=429,
                headers={"Retry-After": "1", "X-Request-ID": req_id},
                content={
                    "request_id": req_id,
                    "code": ErrorCode.TOO_MANY_REQUESTS.value,
                    "message": "Concurrency limit reached; retry shortly",
                },
            )

        IN_FLIGHT_REQUESTS.inc()
        try:
            return await call_next(request)
        finally:
            IN_FLIGHT_REQUESTS.dec()
            self._semaphore.release()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce per-credential limits using shared Redis counters when available."""

    def __init__(
        self,
        app: ASGIApp,
        requests_per_minute: int = 600,
        redis_required: bool = False,
    ) -> None:
        super().__init__(app)
        self._limit = requests_per_minute
        self._redis_required = redis_required
        self._buckets: dict[str, tuple[float, int]] = {}
        self._last_cleanup = time.monotonic()

    @staticmethod
    def _identity(request: Request) -> str:
        credential = request.headers.get("X-API-Key") or request.headers.get("Authorization")
        if credential:
            return hashlib.sha256(credential.encode()).hexdigest()
        client_host = request.client.host if request.client else "unknown"
        return f"anonymous:{client_host}"

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.url.path.startswith("/health"):
            return await call_next(request)

        identity = self._identity(request)
        redis = getattr(request.app.state, "redis", None)
        if redis is not None:
            window = int(time.time() // 60)
            identity_hash = hashlib.sha256(identity.encode()).hexdigest()
            redis_key = f"verifylens:ratelimit:{identity_hash}:{window}"
            try:
                count = await redis.eval(_RATE_LIMIT_SCRIPT, 1, redis_key, 65)
            except Exception as exc:
                log_event(
                    logger,
                    40,
                    "rate_limit_backend_unavailable",
                    error_code=ErrorCode.SERVICE_UNAVAILABLE.value,
                    error_type=type(exc).__name__,
                )
                if self._redis_required:
                    return self._unavailable_response(request)
            else:
                if int(count) > self._limit:
                    retry_after = max(1, int(60 - (time.time() % 60)))
                    return self._limited_response(request, retry_after)
                return await call_next(request)
        elif self._redis_required:
            return self._unavailable_response(request)

        now = time.monotonic()
        if now - self._last_cleanup >= 60:
            self._buckets = {identity: bucket for identity, bucket in self._buckets.items() if now - bucket[0] < 60}
            self._last_cleanup = now

        window_start, count = self._buckets.get(identity, (now, 0))
        if now - window_start >= 60:
            window_start, count = now, 0
        if count >= self._limit:
            return self._limited_response(request, max(1, int(60 - (now - window_start))))

        self._buckets[identity] = (window_start, count + 1)
        return await call_next(request)

    @staticmethod
    def _limited_response(request: Request, retry_after: int) -> ORJSONResponse:
        req_id = getattr(request.state, "request_id", request_id_var.get(""))
        endpoint = _endpoint_for_request(request)
        RATE_LIMIT_429_TOTAL.labels(endpoint=endpoint).inc()
        REQUESTS_TOTAL.labels(
            endpoint=endpoint,
            status="429",
            error_code=ErrorCode.TOO_MANY_REQUESTS.value,
        ).inc()
        return ORJSONResponse(
            status_code=429,
            headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
            content={
                "request_id": req_id,
                "code": ErrorCode.TOO_MANY_REQUESTS.value,
                "message": "Per-credential request limit reached",
            },
        )

    @staticmethod
    def _unavailable_response(request: Request) -> ORJSONResponse:
        req_id = getattr(request.state, "request_id", request_id_var.get(""))
        return ORJSONResponse(
            status_code=503,
            headers={"X-Request-ID": req_id},
            content={
                "request_id": req_id,
                "code": ErrorCode.SERVICE_UNAVAILABLE.value,
                "message": "Rate limiting backend is temporarily unavailable",
            },
        )
