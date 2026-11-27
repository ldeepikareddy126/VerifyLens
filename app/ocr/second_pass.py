"""Targeted second-pass OCR re-recognition on low-confidence critical fields (FR-OCR-06)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.ocr.interface import OcrEngine, OcrToken


@dataclass(frozen=True)
class CriticalFieldSpec:
    """Specification for targeted second-pass crop recognition."""

    field_name: str
    bbox: list[int]
    allowlist: str
    current_confidence: float


def targeted_rerecognition(
    engine: OcrEngine,
    image: np.ndarray,
    field: CriticalFieldSpec,
    threshold: float = 0.85,
    remaining_budget_ms: float = 50.0,
) -> OcrToken | None:
    """Re-run recognition on a cropped box at higher scale with character allowlist (FR-OCR-06).

    Bounded to one retry per field and skipped if the latency budget is exhausted.
    """
    if field.current_confidence >= threshold:
        return None
    if remaining_budget_ms < 15.0:
        return None

    tokens = engine.read_region(image, field.bbox, allowlist=field.allowlist)
    if not tokens:
        return None

    best_text = " ".join(t.text.strip() for t in tokens if t.text.strip())
    mean_conf = sum(t.confidence for t in tokens) / len(tokens)
    if mean_conf > field.current_confidence and best_text:
        return OcrToken(
            text=best_text,
            bbox=field.bbox,
            quad=[
                [field.bbox[0], field.bbox[1]],
                [field.bbox[2], field.bbox[1]],
                [field.bbox[2], field.bbox[3]],
                [field.bbox[0], field.bbox[3]],
            ],
            confidence=round(mean_conf, 4),
        )
    return None
