"""Reading order reconstruction from spatial OCR tokens (FR-OCR-04)."""

from __future__ import annotations

import statistics

from app.ocr.interface import OcrLine, OcrToken


def _union_bbox(tokens: list[OcrToken]) -> list[int]:
    return [
        min(t.bbox[0] for t in tokens),
        min(t.bbox[1] for t in tokens),
        max(t.bbox[2] for t in tokens),
        max(t.bbox[3] for t in tokens),
    ]


def rebuild_reading_order(tokens: list[OcrToken], page: int = 0) -> list[OcrLine]:
    """Bucket tokens into lines (vertical tolerance = 0.5 * median line height) and sort left-to-right."""
    if not tokens:
        return []

    heights = [max(1, t.bbox[3] - t.bbox[1]) for t in tokens]
    median_height = statistics.median(heights)
    y_tolerance = max(4.0, 0.5 * median_height)

    # Sort tokens top-to-bottom by vertical center
    sorted_tokens = sorted(tokens, key=lambda t: (t.bbox[1] + t.bbox[3]) / 2.0)

    buckets: list[list[OcrToken]] = []
    bucket_centers: list[float] = []

    for tok in sorted_tokens:
        cy = (tok.bbox[1] + tok.bbox[3]) / 2.0
        placed = False
        for idx, b_cy in enumerate(bucket_centers):
            if abs(cy - b_cy) <= y_tolerance:
                buckets[idx].append(tok)
                # Update running mean center for the line
                bucket_centers[idx] = sum((t.bbox[1] + t.bbox[3]) / 2.0 for t in buckets[idx]) / len(buckets[idx])
                placed = True
                break
        if not placed:
            buckets.append([tok])
            bucket_centers.append(cy)

    lines: list[OcrLine] = []
    for bucket in buckets:
        bucket.sort(key=lambda t: t.bbox[0])
        joined_text = " ".join(t.text.strip() for t in bucket if t.text.strip())
        if not joined_text:
            continue
        mean_conf = sum(t.confidence for t in bucket) / len(bucket)
        lines.append(
            OcrLine(
                text=joined_text,
                tokens=bucket,
                bbox=_union_bbox(bucket),
                confidence=round(mean_conf, 4),
                page=page,
            )
        )

    return lines
