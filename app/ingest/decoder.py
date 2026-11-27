"""In-memory file type detection, header dimension checks, and decoding (FR-ING-01 to FR-ING-05)."""

from __future__ import annotations

import io
import struct
from typing import Literal

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from app.core.errors import (
    FileTooLargeError,
    InvalidFileError,
    UnsupportedMediaTypeError,
)

FileType = Literal["JPEG", "PNG", "WEBP", "TIFF", "PDF"]

DEFAULT_MIN_DIM = 300
DEFAULT_MAX_DIM = 4096
DEFAULT_MAX_PIXELS = 16_777_216


def detect_file_type(data: bytes) -> FileType:
    """Detect media type strictly from magic bytes (FR-ING-01)."""
    if len(data) < 12:
        raise InvalidFileError("File is too short or empty")

    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    if data[:5] == b"%PDF-":
        return "PDF"

    raise UnsupportedMediaTypeError("Unsupported media type based on file signature")


def _read_png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[12:16] != b"IHDR":
        raise InvalidFileError("Corrupt PNG header")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _read_jpeg_dimensions(data: bytes) -> tuple[int, int]:
    idx = 2
    length = len(data)
    while idx < length - 9:
        if data[idx] != 0xFF:
            idx += 1
            continue
        marker = data[idx + 1]
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            idx += 2
            continue
        if idx + 4 > length:
            break
        seg_len = struct.unpack(">H", data[idx + 2 : idx + 4])[0]
        if marker in (
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        ):
            if idx + 9 > length:
                break
            height, width = struct.unpack(">HH", data[idx + 5 : idx + 9])
            return int(width), int(height)
        if seg_len < 2:
            break
        idx += 2 + seg_len
    raise InvalidFileError("Could not read JPEG dimensions from header")


def read_image_dimensions_from_header(data: bytes, file_type: FileType) -> tuple[int, int]:
    """Read image (width, height) from header without full pixel decoding (FR-ING-03)."""
    try:
        if file_type == "PNG":
            return _read_png_dimensions(data)
        if file_type == "JPEG":
            return _read_jpeg_dimensions(data)
        # Fallback for WEBP/TIFF: Pillow Image.open reads headers lazily without decoding
        with Image.open(io.BytesIO(data)) as img:
            return int(img.width), int(img.height)
    except InvalidFileError:
        raise
    except Exception as exc:
        raise InvalidFileError("Corrupt or unreadable image header") from exc


def validate_dimensions(
    width: int,
    height: int,
    min_dim: int = DEFAULT_MIN_DIM,
    max_dim: int = DEFAULT_MAX_DIM,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> None:
    """Enforce dimension and total pixel caps to block decompression bombs (FR-ING-03)."""
    if width < min_dim or height < min_dim or width > max_dim or height > max_dim:
        raise InvalidFileError(
            f"Image dimensions {width}x{height} outside allowed range [{min_dim}x{min_dim}, {max_dim}x{max_dim}]"
        )
    if width * height > max_pixels:
        raise InvalidFileError("Image exceeds maximum total pixel cap")


def _get_exif_orientation(data: bytes) -> int:
    try:
        with Image.open(io.BytesIO(data)) as img:
            exif = img.getexif()
            if not exif:
                return 1
            for tag_id, val in exif.items():
                if ExifTags.TAGS.get(tag_id) == "Orientation":
                    return int(val)
    except Exception as exc:
        raise InvalidFileError("Could not read EXIF orientation") from exc
    return 1


def _apply_exif_orientation_cv(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return cv2.flip(image, 1)
    if orientation == 3:
        return cv2.rotate(image, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(image, 0)
    if orientation == 5:
        return cv2.flip(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), 1)
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)
    if orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def decode_image(
    data: bytes,
    file_type: FileType,
    min_dim: int = DEFAULT_MIN_DIM,
    max_dim: int = DEFAULT_MAX_DIM,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> np.ndarray:
    """Decode image entirely in memory, apply EXIF orientation, discard metadata (FR-ING-04, FR-ING-05)."""
    width, height = read_image_dimensions_from_header(data, file_type)
    validate_dimensions(width, height, min_dim=min_dim, max_dim=max_dim, max_pixels=max_pixels)

    orientation = _get_exif_orientation(data) if file_type in ("JPEG", "TIFF", "WEBP") else 1

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        # Fallback via Pillow for edge-case TIFF/WEBP variants
        try:
            with Image.open(io.BytesIO(data)) as pil_img:
                oriented_image = ImageOps.exif_transpose(pil_img).convert("RGB")
                return cv2.cvtColor(np.array(oriented_image), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise InvalidFileError("Failed to decode image bytes") from exc

    if orientation != 1:
        img = _apply_exif_orientation_cv(img, orientation)
    return img


def decode_pdf(
    data: bytes,
    max_pages: int = 4,
    dpi: int = 250,
    max_dim: int = DEFAULT_MAX_DIM,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> list[np.ndarray]:
    """Rasterize PDF pages to in-memory BGR arrays using PyMuPDF (FR-ING-03, FR-ING-04)."""
    import fitz

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidFileError("Corrupt or unreadable PDF") from exc

    try:
        if doc.needs_pass:
            raise InvalidFileError("Encrypted PDFs are not supported")
        if doc.page_count == 0:
            raise InvalidFileError("PDF contains zero pages")
        if doc.page_count > max_pages:
            raise FileTooLargeError(f"PDF exceeds maximum allowed {max_pages} pages")

        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        images: list[np.ndarray] = []

        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            rect = page.rect
            est_w = int(rect.width * zoom)
            est_h = int(rect.height * zoom)
            if est_w > max_dim or est_h > max_dim or (est_w * est_h) > max_pixels:
                scale = min(max_dim / max(rect.width, 1.0), max_dim / max(rect.height, 1.0))
                page_matrix = fitz.Matrix(scale, scale)
            else:
                page_matrix = matrix

            pix = page.get_pixmap(matrix=page_matrix, alpha=False)
            if pix.width < 100 or pix.height < 100:
                raise InvalidFileError("PDF page dimensions too small")
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if pix.n == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            images.append(bgr)
        return images
    finally:
        doc.close()
