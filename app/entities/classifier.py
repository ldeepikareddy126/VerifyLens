"""Document type classifier with fuzzy keyword scoring and layout cues (FR-ENT-01)."""

from __future__ import annotations

import re

from rapidfuzz.distance import Levenshtein

from app.core.errors import UnsupportedDocumentError
from app.ocr.interface import OcrLine
from app.rules.loader import DocumentTypeConfig


def _fuzzy_phrase_present(phrase: str, line_text: str, max_edit_dist: int = 2) -> bool:
    phrase_up = phrase.upper()
    line_up = line_text.upper()
    if phrase_up in line_up:
        return True
    # Sliding window word-level fuzzy match
    p_words = phrase_up.split()
    l_words = line_up.split()
    if not p_words or len(l_words) < len(p_words):
        return False
    for i in range(len(l_words) - len(p_words) + 1):
        window = " ".join(l_words[i : i + len(p_words)])
        if Levenshtein.distance(phrase_up, window) <= max_edit_dist:
            return True
    return False


def classify_document(
    ocr_lines: list[OcrLine],
    doc_configs: dict[str, DocumentTypeConfig],
    document_hint: str | None = None,
    confidence_floor: float = 0.25,
) -> tuple[str, float]:
    """Classify document type from OCR lines using fuzzy keywords and layout cues (FR-ENT-01)."""
    if document_hint and document_hint.upper() in doc_configs:
        return document_hint.upper(), 1.0

    if not ocr_lines:
        raise UnsupportedDocumentError("No OCR lines available for classification")

    full_text = "\n".join(line.text for line in ocr_lines)
    upper_text = full_text.upper()

    scores: dict[str, float] = {}
    for doc_type, cfg in doc_configs.items():
        score = 0.0
        max_kw = max(1, len(cfg.keywords))
        matched_kw = 0
        for kw in cfg.keywords:
            if any(_fuzzy_phrase_present(kw, ln.text, max_edit_dist=2) for ln in ocr_lines):
                matched_kw += 1
        score += (matched_kw / max_kw) * 0.65

        # Layout & regex cue tie-breaker
        if cfg.compiled_number_regex.search(upper_text.replace(" ", "")) or re.search(
            cfg.document_number_regex.strip("^$"), upper_text
        ):
            score += 0.25

        if cfg.has_mrz and any(ln.text.count("<") >= 6 for ln in ocr_lines):
            score += 0.20

        scores[doc_type] = min(1.0, round(score, 4))

    best_type = max(scores, key=lambda k: scores[k])
    best_score = scores[best_type]
    if best_score < confidence_floor:
        raise UnsupportedDocumentError("Document type not recognized with enough confidence")

    return best_type, best_score
