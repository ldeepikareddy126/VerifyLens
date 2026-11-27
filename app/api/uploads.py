"""Bounded reads for multipart uploads."""

from __future__ import annotations

from fastapi import UploadFile

from app.core.errors import FileTooLargeError


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload only up to its configured limit plus one sentinel byte."""
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise FileTooLargeError(f"File exceeds {max_bytes // (1024 * 1024)} MB limit")
    return data
