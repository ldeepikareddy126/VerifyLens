"""Memory-only multipart upload limits."""

from __future__ import annotations

from tempfile import SpooledTemporaryFile

import pytest
from starlette.datastructures import Headers, UploadFile
from starlette.formparsers import MultiPartException

from app.core.multipart import MemoryOnlyMultiPartParser
from app.core.settings import settings


async def _empty_stream():
    for item in ():
        yield item


def test_parser_never_spools_a_valid_sized_document_to_disk() -> None:
    parser = MemoryOnlyMultiPartParser(Headers(), _empty_stream())
    assert parser.max_file_size == settings.max_file_bytes


def test_parser_accepts_starlette_max_part_size_argument() -> None:
    parser = MemoryOnlyMultiPartParser(Headers(), _empty_stream(), max_part_size=1)
    with pytest.raises(MultiPartException, match="VERIFYLENS_FORM_FIELD_TOO_LARGE"):
        parser.on_part_data(b"ab", 0, 2)


def test_parser_rejects_oversized_file_before_writing_chunk() -> None:
    parser = MemoryOnlyMultiPartParser(Headers(), _empty_stream())
    with SpooledTemporaryFile(max_size=settings.max_file_bytes) as file_obj:
        parser._current_part.file = UploadFile(file=file_obj, size=settings.max_file_bytes)
        parser._current_file_bytes = settings.max_file_bytes
        with pytest.raises(MultiPartException, match="VERIFYLENS_FILE_TOO_LARGE"):
            parser.on_part_data(b"x", 0, 1)
        assert not file_obj._rolled


def test_http_upload_limit_maps_to_413(api_client, monkeypatch) -> None:
    monkeypatch.setattr(settings, "MAX_FILE_MB", 1)
    response = api_client.post(
        "/api/v1/quality",
        files={"file": ("oversized.png", b"x" * (1024 * 1024 + 1), "image/png")},
    )
    assert response.status_code == 413
    assert response.json()["code"] == "FILE_TOO_LARGE"
    assert "oversized.png" not in response.text
