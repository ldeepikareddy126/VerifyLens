"""Stage 1 Ingestion & Quality Gate orchestrator (FR-ING-01 to FR-ING-09)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.errors import FileTooLargeError, QualityRejectedError
from app.core.metrics import QUALITY_VERDICT_TOTAL
from app.ingest.decoder import FileType, decode_image, decode_pdf, detect_file_type
from app.ingest.quality import QualityResult, compute_quality
from app.ingest.rotation import correct_rotation, detect_rotation


@dataclass
class IngestedPage:
    """Single ingested and quality-checked page."""

    image: np.ndarray
    page_index: int
    side: str | None
    quality: QualityResult


@dataclass
class IngestResult:
    """Output of Stage 1 ingestion."""

    pages: list[IngestedPage]
    file_type: FileType
    overall_quality: QualityResult


def run_ingestion(
    data: bytes,
    max_file_bytes: int,
    quality_limits: dict[str, Any],
    quality_thresholds: dict[str, Any],
    side: str | None = None,
    is_batch: bool = False,
    max_pdf_pages: int = 4,
    pdf_dpi: int = 250,
    enforce_quality_gate: bool = True,
) -> IngestResult:
    """Run magic-byte check, size check, in-memory decode, orientation fix, and quality gate."""
    if len(data) > max_file_bytes:
        raise FileTooLargeError(f"File exceeds {max_file_bytes // (1024 * 1024)} MB limit")

    file_type = detect_file_type(data)

    min_dim = int(quality_limits.get("min_width", 300))
    max_dim = int(quality_limits.get("max_width", 4096))
    max_pixels = int(quality_limits.get("max_total_pixels", 16_777_216))
    eval_width = int(quality_limits.get("normalized_eval_width", 640))

    if file_type == "PDF":
        raw_images = decode_pdf(
            data,
            max_pages=20 if is_batch else max_pdf_pages,
            dpi=pdf_dpi,
            max_dim=max_dim,
            max_pixels=max_pixels,
        )
    else:
        raw_images = [
            decode_image(
                data,
                file_type=file_type,
                min_dim=min_dim,
                max_dim=max_dim,
                max_pixels=max_pixels,
            )
        ]

    pages: list[IngestedPage] = []
    for idx, img in enumerate(raw_images):
        rot_angle = detect_rotation(img)
        if rot_angle != 0:
            img = correct_rotation(img, rot_angle)

        q_res = compute_quality(img, quality_thresholds, eval_width=eval_width)
        QUALITY_VERDICT_TOTAL.labels(verdict=q_res.verdict).inc()

        if enforce_quality_gate and q_res.verdict == "REJECT":
            raise QualityRejectedError(
                message="Image failed quality gate",
                retake_hints=q_res.retake_hints,
            )

        pages.append(
            IngestedPage(
                image=img,
                page_index=idx,
                side=side,
                quality=q_res,
            )
        )

    return IngestResult(
        pages=pages,
        file_type=file_type,
        overall_quality=pages[0].quality,
    )
