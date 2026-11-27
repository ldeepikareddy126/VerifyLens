"""Value sanitization and normalization (DAT-03, FR-VAL-09)."""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WHITESPACE_RE = re.compile(r"\s+")

IDENTIFIER_FIELDS: frozenset[str] = frozenset(
    {"document_number", "pincode", "nationality", "mrz_raw", "document_type", "gender"}
)


def sanitize_text(value: str, uppercase: bool = False) -> str:
    """Apply Unicode NFKC normalization, strip control characters, and collapse whitespace."""
    normalized = unicodedata.normalize("NFKC", value)
    cleaned = _CONTROL_CHAR_RE.sub("", normalized)
    collapsed = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return collapsed.upper() if uppercase else collapsed


def sanitize_field_value(field_name: str, value: str) -> str:
    """Sanitize a field value according to DAT-03 (identifiers uppercase, names keep case)."""
    return sanitize_text(value, uppercase=(field_name in IDENTIFIER_FIELDS))
