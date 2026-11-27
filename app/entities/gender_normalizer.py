"""English and Hindi Devanagari gender normalization (FR-ENT-12)."""

from __future__ import annotations

_GENDER_MAP: dict[str, str] = {
    "M": "MALE",
    "MALE": "MALE",
    "पुरुष": "MALE",
    "F": "FEMALE",
    "FEMALE": "FEMALE",
    "महिला": "FEMALE",
    "स्त्री": "FEMALE",
    "T": "TRANSGENDER",
    "TG": "TRANSGENDER",
    "TRANSGENDER": "TRANSGENDER",
    "TRANS": "TRANSGENDER",
    "ट्रांसजेंडर": "TRANSGENDER",
    "अन्य": "TRANSGENDER",
}


def normalize_gender(text: str) -> str:
    """Normalize English or Hindi gender string into standard enum."""
    cleaned = text.strip().upper()
    if cleaned in _GENDER_MAP:
        return _GENDER_MAP[cleaned]
    for token in cleaned.replace("/", " ").replace(":", " ").split():
        if token in _GENDER_MAP:
            return _GENDER_MAP[token]
    # Check Devanagari substrings directly
    raw_stripped = text.strip()
    for key, val in _GENDER_MAP.items():
        if not key.isascii() and key in raw_stripped:
            return val
    return "UNSPECIFIED"
