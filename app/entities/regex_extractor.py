"""Configuration-driven regex extractors (FR-ENT-03)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ocr.interface import OcrLine, OcrToken


@dataclass(frozen=True)
class RegexMatch:
    """Matched regex value with source tokens."""

    value: str
    tokens: list[OcrToken]
    bbox: list[int]
    page: int


# Compiled shared patterns for dates, pincodes, nationalities, and document numbers
_DATE_PATTERN = re.compile(r"\b(?:\d{2}[/\-.]\d{2}[/\-.]\d{4}|\d{2}\s+[A-Za-z]{3,9}\s+\d{4}|(?:19|20)\d{2})\b")
_PINCODE_PATTERN = re.compile(r"\b[1-9][0-9]{5}\b")
_PAN_SEARCH_PATTERN = re.compile(r"\b[A-Z0-9]{5}(?=[A-Z0-9]{0,4}\d{2})[A-Z0-9]{5}\b")
_AADHAAR_SEARCH_PATTERN = re.compile(r"\b(?:[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}|X{4}\s?X{4}\s?[0-9]{4})\b")
_PASSPORT_SEARCH_PATTERN = re.compile(r"\b[A-PR-WY][0-9A-Z]{7}\b")
_DL_SEARCH_PATTERN = re.compile(r"\b[A-Z]{2}[0-9]{2}[ -]?[0-9]{4}[0-9]{7}\b")
_VOTER_SEARCH_PATTERN = re.compile(r"\b[A-Z]{3}[0-9]{7}\b")


class RegexExtractor:
    """Extracts structured identifiers and dates using pre-compiled patterns."""

    _DOC_PATTERNS: dict[str, re.Pattern[str]] = {
        "PAN": _PAN_SEARCH_PATTERN,
        "AADHAAR": _AADHAAR_SEARCH_PATTERN,
        "PASSPORT": _PASSPORT_SEARCH_PATTERN,
        "DRIVING_LICENSE": _DL_SEARCH_PATTERN,
        "VOTER_ID": _VOTER_SEARCH_PATTERN,
    }

    def extract_document_number(self, lines: list[OcrLine], doc_type: str) -> RegexMatch | None:
        pattern = self._DOC_PATTERNS.get(doc_type)
        if pattern is None:
            return None
        for line in lines:
            m = pattern.search(line.text.upper())
            if m:
                return RegexMatch(
                    value=m.group(0),
                    tokens=line.tokens,
                    bbox=list(line.bbox),
                    page=line.page,
                )
        return None

    def extract_date(self, text: str, tokens: list[OcrToken], page: int = 0) -> RegexMatch | None:
        m = _DATE_PATTERN.search(text)
        if not m:
            return None
        bbox = (
            [
                min(t.bbox[0] for t in tokens),
                min(t.bbox[1] for t in tokens),
                max(t.bbox[2] for t in tokens),
                max(t.bbox[3] for t in tokens),
            ]
            if tokens
            else [0, 0, 0, 0]
        )
        return RegexMatch(value=m.group(0), tokens=tokens, bbox=bbox, page=page)

    def extract_pincode(self, lines: list[OcrLine]) -> RegexMatch | None:
        for line in lines:
            m = _PINCODE_PATTERN.search(line.text)
            if m:
                return RegexMatch(
                    value=m.group(0),
                    tokens=line.tokens,
                    bbox=list(line.bbox),
                    page=line.page,
                )
        return None
