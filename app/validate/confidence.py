"""Composite field confidence calculation and calibration (FR-VAL-05, FR-VAL-07)."""

from __future__ import annotations

import math


def geometric_mean(values: list[float]) -> float:
    """Compute geometric mean over a non-empty list of probabilities in [0, 1]."""
    if not values:
        return 0.0
    clamped = [max(1e-6, min(1.0, v)) for v in values]
    log_sum = sum(math.log(v) for v in clamped)
    return math.exp(log_sum / len(clamped))


def compute_field_confidence(
    ocr_confidences: list[float],
    ner_confidence: float | None = None,
    corrections_applied: int = 0,
    correction_penalty: float = 0.08,
) -> float:
    """Combine OCR token confidences (geometric mean), NER probability, and correction penalties."""
    base = geometric_mean(ocr_confidences) if ocr_confidences else (ner_confidence or 0.0)
    if ner_confidence is not None and ocr_confidences:
        base = 0.7 * base + 0.3 * max(0.0, min(1.0, ner_confidence))
    penalized = base - (corrections_applied * correction_penalty)
    return round(max(0.0, min(1.0, penalized)), 4)


def calibrate_confidence(raw_confidence: float, temperature: float = 1.0) -> float:
    """Apply temperature scaling calibration on [0, 1] confidence."""
    clamped = max(1e-6, min(1.0 - 1e-6, raw_confidence))
    if abs(temperature - 1.0) < 1e-6:
        return round(clamped, 4)
    logit = math.log(clamped / (1.0 - clamped))
    scaled = 1.0 / (1.0 + math.exp(-logit / temperature))
    return round(max(0.0, min(1.0, scaled)), 4)


def is_field_review_required(
    confidence: float,
    threshold: float = 0.85,
    soft_rule_failed: bool = False,
) -> bool:
    """Determine if a field requires human review (FR-VAL-05)."""
    return confidence < threshold or soft_rule_failed
