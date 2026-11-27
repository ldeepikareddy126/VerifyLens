"""Quality gate metrics and PASS/WARN/REJECT classification (FR-ING-07, FR-ING-08)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np

from app.core.errors import ErrorCode

QualityVerdict = Literal["PASS", "WARN", "REJECT"]


@dataclass(frozen=True)
class QualityMetrics:
    """Image quality measurements computed on a normalized grayscale copy."""

    sharpness: float
    glare_ratio: float
    contrast_stddev: float
    document_coverage: float


@dataclass(frozen=True)
class QualityResult:
    """Quality gate verdict, metrics, warnings, and retake hints."""

    verdict: QualityVerdict
    metrics: QualityMetrics
    warnings: list[str] = field(default_factory=list)
    retake_hints: list[str] = field(default_factory=list)


def compute_quality_metrics(image: np.ndarray, eval_width: int = 640) -> QualityMetrics:
    """Compute sharpness, glare, contrast, and document coverage on a normalized grayscale image."""
    h, w = image.shape[:2]
    if w > 0 and w != eval_width:
        scale = eval_width / float(w)
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (eval_width, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = image

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized

    # 1. Sharpness: variance of Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(laplacian.var())

    # 2. Glare: ratio of near-saturated pixels (> 250)
    glare_ratio = float(np.count_nonzero(gray > 250)) / float(gray.size)

    # 3. Contrast: standard deviation of luminance
    contrast_stddev = float(gray.std())

    # 4. Document coverage: largest contour area relative to frame area
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_area = float(gray.shape[0] * gray.shape[1])
    if contours and frame_area > 0:
        largest_area = max(cv2.contourArea(c) for c in contours)
        x, y, cw, ch = cv2.boundingRect(max(contours, key=cv2.contourArea))
        bbox_area = float(cw * ch)
        document_coverage = min(1.0, max(largest_area, bbox_area * 0.7) / frame_area)
    else:
        document_coverage = 0.0

    return QualityMetrics(
        sharpness=round(sharpness, 2),
        glare_ratio=round(glare_ratio, 4),
        contrast_stddev=round(contrast_stddev, 2),
        document_coverage=round(document_coverage, 4),
    )


def classify_quality(metrics: QualityMetrics, thresholds: dict[str, Any]) -> QualityResult:
    """Classify quality metrics into PASS, WARN, or REJECT with actionable hints."""
    sharp_cfg = thresholds.get("sharpness", {"reject": 35.0, "warn": 100.0})
    glare_cfg = thresholds.get("glare_ratio", {"reject": 0.25, "warn": 0.10})
    contrast_cfg = thresholds.get("contrast_stddev", {"reject": 15.0, "warn": 30.0})
    cov_cfg = thresholds.get("document_coverage", {"reject": 0.20, "warn": 0.40})

    warnings: list[str] = []
    retake_hints: list[str] = []
    rejected = False

    if metrics.sharpness < float(sharp_cfg["reject"]):
        rejected = True
        warnings.append(ErrorCode.LOW_SHARPNESS.value)
        retake_hints.append("Image is too blurry; hold steady and refocus before retaking.")
    elif metrics.sharpness < float(sharp_cfg["warn"]):
        warnings.append(ErrorCode.LOW_SHARPNESS.value)
        retake_hints.append("Image sharpness is low; ensure clear focus.")

    if metrics.glare_ratio > float(glare_cfg["reject"]):
        rejected = True
        warnings.append(ErrorCode.GLARE.value)
        retake_hints.append("Strong flash glare detected; tilt the card slightly or disable flash.")
    elif metrics.glare_ratio > float(glare_cfg["warn"]):
        warnings.append(ErrorCode.GLARE.value)
        retake_hints.append("Minor glare detected; avoid direct overhead lighting.")

    if metrics.contrast_stddev < float(contrast_cfg["reject"]):
        rejected = True
        warnings.append(ErrorCode.LOW_CONTRAST.value)
        retake_hints.append("Image contrast is too low; move to a better-lit area.")
    elif metrics.contrast_stddev < float(contrast_cfg["warn"]):
        warnings.append(ErrorCode.LOW_CONTRAST.value)

    if metrics.document_coverage < float(cov_cfg["reject"]):
        rejected = True
        warnings.append(ErrorCode.SMALL_DOCUMENT.value)
        retake_hints.append("Document is too small in frame; move closer so it fills at least 40%.")
    elif metrics.document_coverage < float(cov_cfg["warn"]):
        warnings.append(ErrorCode.SMALL_DOCUMENT.value)

    verdict: QualityVerdict = "REJECT" if rejected else ("WARN" if warnings else "PASS")
    return QualityResult(
        verdict=verdict,
        metrics=metrics,
        warnings=warnings,
        retake_hints=retake_hints,
    )


def compute_quality(image: np.ndarray, thresholds: dict[str, Any], eval_width: int = 640) -> QualityResult:
    """Compute metrics and classify image quality."""
    metrics = compute_quality_metrics(image, eval_width=eval_width)
    return classify_quality(metrics, thresholds)
