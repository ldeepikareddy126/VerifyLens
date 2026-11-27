"""Positional and checksum-guided OCR post-correction (FR-ENT-06, FR-ENT-07)."""

from __future__ import annotations

from collections.abc import Callable

from app.core.errors import ErrorCode

_TO_LETTER: dict[str, str] = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}
_TO_DIGIT: dict[str, str] = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}

_CONFUSION_MAP: dict[str, list[str]] = {
    "0": ["8", "6", "9"],
    "1": ["7", "4"],
    "2": ["7", "3"],
    "3": ["8", "5"],
    "4": ["9", "1"],
    "5": ["6", "3", "8"],
    "6": ["5", "8", "0"],
    "7": ["1", "2"],
    "8": ["0", "3", "6", "9"],
    "9": ["4", "8", "0"],
}


def positional_correction(value: str, doc_type: str) -> tuple[str, int, list[str]]:
    """Apply character swaps only where the document position class demands it (FR-ENT-06).

    Returns (corrected_value, corrections_count, flags).
    """
    cleaned = value.replace(" ", "").strip().upper()
    chars = list(cleaned)
    corrections = 0

    if doc_type == "PAN" and len(chars) == 10:
        # Positions 0..4 and 9 are letters; 5..8 are digits
        for idx in (0, 1, 2, 3, 4, 9):
            if chars[idx] in _TO_LETTER:
                chars[idx] = _TO_LETTER[chars[idx]]
                corrections += 1
        for idx in (5, 6, 7, 8):
            if chars[idx] in _TO_DIGIT:
                chars[idx] = _TO_DIGIT[chars[idx]]
                corrections += 1

    elif doc_type == "AADHAAR" and len(chars) == 12 and not cleaned.startswith("XXXX"):
        for idx, ch in enumerate(chars):
            if ch in _TO_DIGIT:
                chars[idx] = _TO_DIGIT[ch]
                corrections += 1

    elif doc_type == "PASSPORT" and len(chars) == 8:
        # 1 letter followed by 7 digits
        if chars[0] in _TO_LETTER:
            chars[0] = _TO_LETTER[chars[0]]
            corrections += 1
        for idx in range(1, 8):
            if chars[idx] in _TO_DIGIT:
                chars[idx] = _TO_DIGIT[chars[idx]]
                corrections += 1

    flags = [ErrorCode.OCR_CORRECTED.value] if corrections > 0 else []
    return "".join(chars), corrections, flags


def checksum_guided_correction(
    value: str,
    checksum_fn: Callable[[str], bool],
    confusion_map: dict[str, list[str]] | None = None,
) -> tuple[str, bool, str | None]:
    """Try single-character confusion substitutions when checksum fails (FR-ENT-07).

    Accepts ONLY if exactly one candidate passes. Never guesses when multiple pass.
    Returns (resulting_value, was_corrected, flag_or_error_code).
    """
    cleaned = value.replace(" ", "").strip().upper()
    if checksum_fn(cleaned):
        return cleaned, False, None

    cmap = confusion_map or _CONFUSION_MAP
    passing_candidates: list[str] = []

    for idx, ch in enumerate(cleaned):
        for alt in cmap.get(ch, []):
            candidate = cleaned[:idx] + alt + cleaned[idx + 1 :]
            if checksum_fn(candidate):
                passing_candidates.append(candidate)
                if len(passing_candidates) > 1:
                    # Ambiguous: multiple candidates pass, return original without guessing
                    return cleaned, False, ErrorCode.AMBIGUOUS_CORRECTION.value

    if len(passing_candidates) == 1:
        return passing_candidates[0], True, ErrorCode.OCR_CORRECTED.value

    return cleaned, False, None
