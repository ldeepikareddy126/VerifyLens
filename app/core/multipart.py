"""Memory-only, size-bounded multipart parsing for document uploads."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import starlette.requests
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException, MultiPartParser

from app.core.settings import settings


class MemoryOnlyMultiPartParser(MultiPartParser):
    """Reject oversized parts before Starlette's spooled files can roll to disk."""

    max_file_size = settings.max_file_bytes

    def __init__(
        self,
        headers: Headers,
        stream: AsyncGenerator[bytes, None],
        *,
        max_files: int | float = 1000,
        max_fields: int | float = 1000,
        max_part_size: int = 1024 * 1024,
    ) -> None:
        super().__init__(
            headers,
            stream,
            max_files=min(max_files, settings.MAX_BATCH_FILES),
            max_fields=min(max_fields, 10),
        )
        self._max_form_field_bytes = min(max_part_size, 64 * 1024)
        self._total_part_bytes = 0
        self._current_file_bytes = 0

    def on_part_begin(self) -> None:
        super().on_part_begin()
        self._current_file_bytes = 0

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        part_size = end - start
        self._total_part_bytes += part_size
        if self._total_part_bytes > settings.max_batch_bytes:
            raise MultiPartException("VERIFYLENS_BATCH_TOO_LARGE")
        if self._current_part.file is not None:
            self._current_file_bytes += part_size
            if self._current_file_bytes > settings.max_file_bytes:
                raise MultiPartException("VERIFYLENS_FILE_TOO_LARGE")
        elif len(self._current_part.data) + part_size > self._max_form_field_bytes:
            raise MultiPartException("VERIFYLENS_FORM_FIELD_TOO_LARGE")
        super().on_part_data(data, start, end)


def install_memory_only_multipart_parser() -> None:
    """Ensure Starlette request.form() uses the bounded parser."""
    setattr(starlette.requests, "MultiPartParser", MemoryOnlyMultiPartParser)  # noqa: B010
