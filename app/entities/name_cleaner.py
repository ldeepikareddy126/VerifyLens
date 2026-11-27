"""Name cleaning and relation-prefix stripping (FR-ENT-08)."""

from __future__ import annotations

import re

_RELATION_PREFIX_RE = re.compile(
    r"^(?:S/O|D/O|W/O|C/O|S\.O\.|D\.O\.|W\.O\.|C\.O\.|SON OF|DAUGHTER OF|WIFE OF|CARE OF)\s*[:\-]?\s*",
    re.IGNORECASE,
)
_SALUTATION_RE = re.compile(
    r"^(?:SHRI|SMT|KUMARI|MR|MRS|MS|DR|PROF)\.?\s+",
    re.IGNORECASE,
)
_STRAY_SYMBOLS_RE = re.compile(r"[^A-Za-z .'\-]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_name(raw: str) -> str:
    """Strip relation prefixes, salutations, stray symbols, and collapse whitespace (FR-ENT-08)."""
    text = raw.strip()
    # Repeatedly strip prefixes/salutations in case both appear (e.g., "S/O Shri Ramesh")
    for _ in range(3):
        prev = text
        text = _RELATION_PREFIX_RE.sub("", text).strip()
        text = _SALUTATION_RE.sub("", text).strip()
        if text == prev:
            break
    text = _STRAY_SYMBOLS_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip(" .-'")
    return text
