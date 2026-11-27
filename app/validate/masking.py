"""Aadhaar response masking and scope-gated unmasking (FR-VAL-08, NFR-SEC-04)."""

from __future__ import annotations

from app.core.security import SCOPE_AADHAAR_UNMASK


def should_unmask_aadhaar(scopes: frozenset[str] | set[str]) -> bool:
    """Return True only when caller holds explicit aadhaar:unmask scope."""
    return SCOPE_AADHAAR_UNMASK in scopes


def mask_aadhaar(number: str) -> str:
    """Mask first 8 digits of a 12-digit Aadhaar number as 'XXXX XXXX 1234'."""
    cleaned = number.replace(" ", "").strip().upper()
    if len(cleaned) >= 4:
        return f"XXXX XXXX {cleaned[-4:]}"
    return "XXXX XXXX XXXX"
