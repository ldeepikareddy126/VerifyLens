"""Deterministic checksums: Verhoeff (Aadhaar), ICAO 9303 (Passport), PAN structure (FR-VAL-04)."""

from __future__ import annotations

import re

# Verhoeff multiplication table D (Appendix B)
_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

# Verhoeff permutation table P (Appendix B)
_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_REGEX = re.compile(r"^[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]$")
_AADHAAR_REGEX = re.compile(r"^[2-9][0-9]{11}$")
_AADHAAR_MASKED_REGEX = re.compile(r"^X{4}\s?X{4}\s?[0-9]{4}$")
_PASSPORT_REGEX = re.compile(r"^[A-PR-WY][1-9][0-9]{5}[1-9]$")


def verhoeff_valid(number: str) -> bool:
    """Validate an Aadhaar number using the Verhoeff dihedral-group checksum (Appendix B)."""
    cleaned = number.replace(" ", "").strip()
    if len(cleaned) != 12 or not cleaned.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(cleaned)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_compute_digit(partial_11: str) -> str:
    """Compute the 12th Verhoeff check digit for an 11-digit Aadhaar prefix."""
    if len(partial_11) != 11 or not partial_11.isdigit():
        raise ValueError("Expected 11-digit string")
    c = 0
    for i, ch in enumerate(reversed(partial_11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def icao_char_value(ch: str) -> int:
    """Map ICAO 9303 character to integer value: 0-9 -> 0-9, A-Z -> 10-35, '<' -> 0."""
    if ch == "<":
        return 0
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    raise ValueError(f"Invalid MRZ character: {ch!r}")


def icao_compute_check_digit(field: str) -> str:
    """Compute ICAO 9303 check digit using repeating weights 7, 3, 1 modulo 10 (Appendix C)."""
    weights = (7, 3, 1)
    total = 0
    for idx, ch in enumerate(field):
        total += icao_char_value(ch) * weights[idx % 3]
    return str(total % 10)


def icao_check_digit_valid(field: str, check_digit: str) -> bool:
    """Validate an ICAO 9303 field against its check digit."""
    if len(check_digit) != 1 or not check_digit.isdigit():
        return False
    try:
        return icao_compute_check_digit(field) == check_digit
    except ValueError:
        return False


def is_valid_pan_format(pan: str) -> bool:
    """Check PAN format ^[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]$."""
    return bool(_PAN_REGEX.match(pan.strip().upper()))


def is_valid_aadhaar_format(aadhaar: str) -> tuple[bool, bool]:
    """Return (is_valid_format, is_masked)."""
    cleaned = aadhaar.strip().upper()
    if _AADHAAR_MASKED_REGEX.match(cleaned):
        return True, True
    digits = cleaned.replace(" ", "")
    return bool(_AADHAAR_REGEX.match(digits)), False


def is_valid_passport_format(passport_no: str) -> bool:
    """Check Indian passport number format ^[A-PR-WY][1-9][0-9]{5}[1-9]$."""
    return bool(_PASSPORT_REGEX.match(passport_no.strip().upper()))
