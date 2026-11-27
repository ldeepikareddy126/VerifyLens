"""Bounded multipart upload reads."""

from __future__ import annotations

import asyncio
from io import BytesIO

import pytest
from starlette.datastructures import UploadFile

from app.api.uploads import read_upload_limited
from app.core.errors import FileTooLargeError


def test_read_upload_limited_accepts_exact_limit() -> None:
    upload = UploadFile(file=BytesIO(b"1234"))
    assert asyncio.run(read_upload_limited(upload, 4)) == b"1234"


def test_read_upload_limited_rejects_over_limit() -> None:
    upload = UploadFile(file=BytesIO(b"12345"))
    with pytest.raises(FileTooLargeError):
        asyncio.run(read_upload_limited(upload, 4))
