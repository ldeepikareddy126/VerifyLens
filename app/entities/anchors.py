"""Spatial key-value anchor association (FR-ENT-02)."""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from app.ocr.interface import OcrLine, OcrToken


@dataclass(frozen=True)
class AnchorMatch:
    """Matched anchor label and its associated value text and tokens."""

    value_text: str
    tokens: list[OcrToken]
    bbox: list[int]
    line_index: int
    page: int


def _line_matches_anchor(line_text: str, anchors: list[str], max_dist: int = 2) -> str | None:
    line_up = line_text.upper()
    for anchor in anchors:
        anc_up = anchor.upper()
        if anc_up in line_up:
            return anchor
        # Check fuzzy match on prefix words
        a_len = len(anc_up)
        if len(line_up) >= a_len:
            prefix = line_up[: a_len + 2].strip(" :.-")
            if Levenshtein.distance(anc_up, prefix[: len(anc_up)]) <= max_dist:
                return anchor
    return None


def find_anchor_value(
    ocr_lines: list[OcrLine],
    anchor_labels: list[str],
) -> AnchorMatch | None:
    """Fuzzy-match label anchors and extract nearest value to the right or below within 3x line height."""
    if not ocr_lines or not anchor_labels:
        return None

    for idx, line in enumerate(ocr_lines):
        matched_label = _line_matches_anchor(line.text, anchor_labels)
        if not matched_label:
            continue

        # 1. Try same-line value to the right of the anchor label
        label_up = matched_label.upper()
        line_up = line.text.upper()
        pos = line_up.find(label_up)
        after = ""
        split_x_ratio = 0.4
        if pos != -1:
            after = line.text[pos + len(matched_label) :].lstrip(" :.-/\t")
            split_x_ratio = (pos + len(matched_label)) / max(1, len(line.text))
        elif ":" in line.text:
            left, right = line.text.split(":", 1)
            after = right.strip()
            split_x_ratio = len(left) / max(1, len(line.text))

        if len(after) >= 2:
            anchor_end_x = line.bbox[0] + int((line.bbox[2] - line.bbox[0]) * split_x_ratio)
            right_tokens = [t for t in line.tokens if t.bbox[2] > anchor_end_x]
            used_tokens = right_tokens or line.tokens
            return AnchorMatch(
                value_text=after.strip(),
                tokens=used_tokens,
                bbox=[
                    min(t.bbox[0] for t in used_tokens),
                    min(t.bbox[1] for t in used_tokens),
                    max(t.bbox[2] for t in used_tokens),
                    max(t.bbox[3] for t in used_tokens),
                ],
                line_index=idx,
                page=line.page,
            )

        # 2. Otherwise look directly below within 3x line height
        line_height = max(10, line.bbox[3] - line.bbox[1])
        max_y = line.bbox[3] + (3 * line_height)
        for next_idx in range(idx + 1, min(idx + 4, len(ocr_lines))):
            cand = ocr_lines[next_idx]
            if cand.page != line.page:
                break
            if cand.bbox[1] <= max_y and cand.text.strip():
                return AnchorMatch(
                    value_text=cand.text.strip(),
                    tokens=cand.tokens,
                    bbox=list(cand.bbox),
                    line_index=next_idx,
                    page=cand.page,
                )

    return None
