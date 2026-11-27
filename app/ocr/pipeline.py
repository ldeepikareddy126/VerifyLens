"""Stage 3 OCR pipeline orchestrator (FR-OCR-01 to FR-OCR-09)."""

from __future__ import annotations

import numpy as np

from app.core.errors import NoTextDetectedError
from app.ocr.interface import OcrEngine, OcrResult
from app.ocr.reading_order import rebuild_reading_order
from app.preprocess.coordinate_map import TransformChain


def run_ocr(
    engine: OcrEngine,
    image: np.ndarray,
    transform_chain: TransformChain | None = None,
    page: int = 0,
) -> OcrResult:
    """Run OCR on preprocessed image, map boxes to original coordinates, and rebuild reading order."""
    tokens = engine.read(image)
    if not tokens:
        raise NoTextDetectedError("OCR found no text in the document")

    for tok in tokens:
        tok.page = page
        if transform_chain is not None:
            tok.bbox = transform_chain.map_bbox_to_original(tok.bbox)
            tok.quad = [list(transform_chain.map_point_to_original(pt[0], pt[1])) for pt in tok.quad]

    lines = rebuild_reading_order(tokens, page=page)
    if not lines:
        raise NoTextDetectedError("OCR found no readable lines in the document")

    raw_text = "\n".join(line.text for line in lines)
    return OcrResult(
        lines=lines,
        tokens=tokens,
        raw_text=raw_text,
        profile=engine.get_profile(),
    )
