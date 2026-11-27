"""Request metadata must not leak into logs or create unbounded metric labels."""

from __future__ import annotations

import re
from typing import Any

from fastapi import FastAPI, Response
from starlette.requests import Request

from app.core import middleware
from app.core.middleware import (
    RequestContextMiddleware,
    _metric_endpoint_label,
    _normalize_request_id,
)


def test_nfr_sec_03_untrusted_request_ids_are_replaced() -> None:
    invalid_values = ("deepika@example.com", "name\nforged-log-entry", "x" * 65, "\u202e")

    for value in invalid_values:
        normalized = _normalize_request_id(value)
        assert re.fullmatch(r"req_[0-9a-f]{12}", normalized)
        assert value not in normalized


def test_nfr_sec_03_valid_request_id_is_preserved() -> None:
    assert _normalize_request_id("client-req_123") == "client-req_123"


def test_nfr_obs_01_metric_endpoint_labels_use_templates_or_fixed_fallbacks() -> None:
    path = "/api/v1/extract/batch/secret-job-id"
    assert _metric_endpoint_label(path) == "/api/v1/extract/batch/{job_id}"
    assert _metric_endpoint_label(path, "/api/v1/extract/batch/{job_id}") == "/api/v1/extract/batch/{job_id}"
    assert _metric_endpoint_label("/private/secret/path") == "unmatched"


async def test_nfr_sec_03_middleware_normalizes_request_id_before_logging_and_echoing(monkeypatch: Any) -> None:
    incoming_id = "deepika@example.com"
    logged_events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        middleware,
        "log_event",
        lambda _logger, _level, _message, **fields: logged_events.append(fields),
    )
    app = FastAPI()
    request = Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/health/live",
            "raw_path": b"/health/live",
            "query_string": b"",
            "headers": [(b"x-request-id", incoming_id.encode())],
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 12345),
            "root_path": "",
            "app": app,
        }
    )

    async def call_next(_request: Request) -> Response:
        return Response()

    response = await RequestContextMiddleware(app).dispatch(request, call_next)
    normalized_id = response.headers["X-Request-ID"]
    assert re.fullmatch(r"req_[0-9a-f]{12}", normalized_id)
    assert request.state.request_id == normalized_id
    assert incoming_id not in repr(logged_events)
