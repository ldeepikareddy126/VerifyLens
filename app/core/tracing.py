"""PII-free OpenTelemetry stage tracing helpers (NFR-OBS-01, NFR-SEC-04)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

_TRACER = trace.get_tracer("verifylens.pipeline")


@contextmanager
def stage_span(stage_name: str) -> Iterator[None]:
    """Emit a low-cardinality OpenTelemetry span for a pipeline stage without any PII."""
    with _TRACER.start_as_current_span(
        f"verifylens.stage.{stage_name}",
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        span.set_attribute("verifylens.stage", stage_name)
        try:
            yield
        except Exception:
            span.set_status(Status(StatusCode.ERROR))
            raise
