"""Pipeline spans must only record bounded, non-sensitive stage metadata."""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from app.core import tracing


def test_stage_span_records_generic_error_without_exception_details(monkeypatch) -> None:
    class Span:
        attributes: dict[str, str] = {}
        status = None

        def set_attribute(self, key: str, value: str) -> None:
            self.attributes[key] = value

        def set_status(self, status: object) -> None:
            self.status = status

    class Tracer:
        span = Span()
        name = ""
        options: dict[str, object] = {}

        @contextmanager
        def start_as_current_span(self, name: str, **kwargs: object):
            self.name = name
            self.options = kwargs
            yield self.span

    tracer = Tracer()
    monkeypatch.setattr(tracing, "_TRACER", tracer)

    with pytest.raises(ValueError, match="sensitive document value"), tracing.stage_span("ocr"):
        raise ValueError("sensitive document value")

    assert tracer.name == "verifylens.stage.ocr"
    assert tracer.span.attributes == {"verifylens.stage": "ocr"}
    assert tracer.options == {"record_exception": False, "set_status_on_exception": False}
    assert tracer.span.status is not None
