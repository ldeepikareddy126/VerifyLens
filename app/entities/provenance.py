"""Field provenance tracking (FR-ENT-14)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.ocr.interface import OcrToken

ExtractionSource = Literal["ANCHOR_REGEX", "NER", "MRZ"]


@dataclass
class FieldCandidate:
    """Intermediate extracted field candidate with provenance and confidence."""

    field_name: str
    value: str
    source: ExtractionSource
    bbox: list[int]
    ocr_confidences: list[float] = field(default_factory=list)
    ner_confidence: float | None = None
    corrections_applied: int = 0
    flags: list[str] = field(default_factory=list)
    page: int = 0
    precision: str = "DAY"


def union_bbox(tokens: list[OcrToken]) -> list[int]:
    """Compute union bounding box [x_min, y_min, x_max, y_max] of a token list."""
    if not tokens:
        return [0, 0, 0, 0]
    return [
        min(t.bbox[0] for t in tokens),
        min(t.bbox[1] for t in tokens),
        max(t.bbox[2] for t in tokens),
        max(t.bbox[3] for t in tokens),
    ]
