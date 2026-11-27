"""Unit tests for Stage 1 magic-byte detection, header dimension checks, and decoding (TST-01)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.core.errors import InvalidFileError, UnsupportedMediaTypeError
from app.ingest.decoder import (
    _get_exif_orientation,
    decode_image,
    detect_file_type,
    read_image_dimensions_from_header,
    validate_dimensions,
)


def _make_png(width: int, height: int) -> bytes:
    img = Image.new("RGB", (width, height), color=(200, 200, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_magic_byte_detection() -> None:
    png_bytes = _make_png(400, 400)
    assert detect_file_type(png_bytes) == "PNG"
    assert detect_file_type(b"\xff\xd8\xff\xe0" + b"\x00" * 20) == "JPEG"
    assert detect_file_type(b"%PDF-1.4\n" + b"\x00" * 20) == "PDF"
    assert detect_file_type(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 10) == "WEBP"
    assert detect_file_type(b"II*\x00" + b"\x00" * 20) == "TIFF"

    with pytest.raises(UnsupportedMediaTypeError):
        detect_file_type(b"MZ\x90\x00" + b"\x00" * 20)


def test_dimension_validation_and_decode() -> None:
    png = _make_png(500, 350)
    w, h = read_image_dimensions_from_header(png, "PNG")
    assert (w, h) == (500, 350)
    validate_dimensions(w, h)

    arr = decode_image(png, "PNG")
    assert arr.shape == (350, 500, 3)

    with pytest.raises(InvalidFileError):
        validate_dimensions(200, 200)  # below 300x300
    with pytest.raises(InvalidFileError):
        validate_dimensions(5000, 5000)  # above 4096x4096


def test_tst_01_corrupt_exif_metadata_is_not_silently_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_open(_stream: io.BytesIO) -> None:
        raise OSError("corrupt EXIF")

    monkeypatch.setattr("app.ingest.decoder.Image.open", fail_open)
    with pytest.raises(InvalidFileError, match="Could not read EXIF orientation"):
        _get_exif_orientation(b"invalid image bytes")
