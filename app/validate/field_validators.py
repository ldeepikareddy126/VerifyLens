"""Deterministic field-level validators (FR-VAL-02, Section 7.1, 7.3)."""

from __future__ import annotations

import re
from datetime import date

from app.core.errors import ErrorCode
from app.rules.loader import RulesConfig
from app.validate.checksums import (
    icao_check_digit_valid,
    is_valid_aadhaar_format,
    is_valid_pan_format,
    is_valid_passport_format,
    verhoeff_valid,
)

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z .'\-]{1,79}$")
_PLACE_RE = re.compile(r"^[A-Za-z][A-Za-z .,'\-\(\)]{1,59}$")
_PINCODE_RE = re.compile(r"^[1-9][0-9]{5}$")
_NATIONALITY_RE = re.compile(r"^[A-Z]{3}$")
_VALID_GENDERS: frozenset[str] = frozenset({"MALE", "FEMALE", "TRANSGENDER", "UNSPECIFIED"})


def validate_document_number(
    value: str,
    doc_type: str,
    rules: RulesConfig,
) -> tuple[bool, ErrorCode | None, str | None, bool]:
    """Validate document_number format & checksum.

    Returns (is_valid, error_code, error_message, is_masked).
    """
    cleaned = value.strip().upper()

    if doc_type == "AADHAAR":
        fmt_ok, is_masked = is_valid_aadhaar_format(cleaned)
        if not fmt_ok:
            return False, ErrorCode.INVALID_FORMAT, "Aadhaar format is invalid", False
        if is_masked:
            return True, None, None, True
        digits = cleaned.replace(" ", "")
        if not verhoeff_valid(digits):
            return False, ErrorCode.INVALID_CHECKSUM, "Aadhaar check digit does not match", False
        return True, None, None, False

    if doc_type == "PAN":
        if not is_valid_pan_format(cleaned):
            return False, ErrorCode.INVALID_FORMAT, "PAN format is invalid", False
        return True, None, None, False

    if doc_type == "PASSPORT":
        if not is_valid_passport_format(cleaned):
            return False, ErrorCode.INVALID_FORMAT, "Passport number format is invalid", False
        return True, None, None, False

    if doc_type == "DRIVING_LICENSE":
        doc_cfg = rules.document_types.get("DRIVING_LICENSE")
        if doc_cfg:
            if doc_cfg.compiled_number_regex.match(cleaned):
                return True, None, None, False
            for old_re in doc_cfg.compiled_older_regexes:
                if old_re.match(cleaned):
                    return True, None, None, False
        return False, ErrorCode.INVALID_FORMAT, "Driving licence format is invalid", False

    if doc_type == "VOTER_ID":
        doc_cfg = rules.document_types.get("VOTER_ID")
        if doc_cfg and doc_cfg.compiled_number_regex.match(cleaned):
            return True, None, None, False
        return False, ErrorCode.INVALID_FORMAT, "Voter ID (EPIC) format is invalid", False

    return False, ErrorCode.INVALID_FORMAT, "Unsupported document type for number validation", False


def validate_name(value: str, field_name: str = "full_name") -> tuple[bool, ErrorCode | None, str | None]:
    """Validate person or father/spouse name (Section 7.1)."""
    stripped = value.strip()
    if not (2 <= len(stripped) <= 80) or not _NAME_RE.match(stripped):
        return False, ErrorCode.INVALID_FORMAT, f"{field_name} contains invalid characters or length"
    return True, None, None


def validate_date_iso(
    value: str,
    precision: str = "DAY",
    allow_year_only: bool = False,
    check_age_bounds: bool = False,
) -> tuple[bool, ErrorCode | None, str | None]:
    """Validate ISO 8601 date (YYYY-MM-DD or YYYY when precision == YEAR)."""
    today = date.today()
    if precision == "YEAR":
        if not allow_year_only:
            return False, ErrorCode.INVALID_FORMAT, "Full date required for this document type"
        if not re.match(r"^(19|20)\d{2}$", value.strip()):
            return False, ErrorCode.INVALID_FORMAT, "Year-only date must be 4 digits"
        yr = int(value.strip())
        if check_age_bounds and not (0 <= today.year - yr <= 120):
            return False, ErrorCode.DATE_LOGIC_CONFLICT, "Birth year outside valid human age range"
        return True, None, None

    try:
        parsed = date.fromisoformat(value.strip())
    except ValueError:
        return False, ErrorCode.INVALID_FORMAT, "Date is not a valid ISO 8601 calendar date"

    if check_age_bounds:
        age = today.year - parsed.year - ((today.month, today.day) < (parsed.month, parsed.day))
        if age < 0 or age > 120:
            return False, ErrorCode.DATE_LOGIC_CONFLICT, "Date of birth outside 0-120 age range"

    return True, None, None


def validate_gender(value: str) -> tuple[bool, ErrorCode | None, str | None]:
    if value.strip().upper() not in _VALID_GENDERS:
        return False, ErrorCode.INVALID_FORMAT, "Gender must be one of MALE, FEMALE, TRANSGENDER, UNSPECIFIED"
    return True, None, None


def validate_address(value: str) -> tuple[bool, ErrorCode | None, str | None]:
    stripped = value.strip()
    if not (10 <= len(stripped) <= 300):
        return False, ErrorCode.INVALID_FORMAT, "Address length must be between 10 and 300 characters"
    return True, None, None


def validate_pincode(value: str) -> tuple[bool, ErrorCode | None, str | None]:
    if not _PINCODE_RE.match(value.strip()):
        return False, ErrorCode.INVALID_FORMAT, "PIN code must be 6 digits starting with 1-9"
    return True, None, None


def validate_state_or_region(value: str, rules: RulesConfig) -> tuple[bool, ErrorCode | None, str | None]:
    cleaned = value.strip()
    canonical = rules.state_aliases.get(cleaned.upper(), cleaned)
    valid_lower = {s.lower() for s in rules.valid_states}
    if canonical.lower() in valid_lower or _NATIONALITY_RE.match(cleaned.upper()):
        return True, None, None
    return False, ErrorCode.INVALID_FORMAT, "State or region is not a recognized Indian state/UT"


def validate_nationality(value: str) -> tuple[bool, ErrorCode | None, str | None]:
    if not _NATIONALITY_RE.match(value.strip().upper()):
        return False, ErrorCode.INVALID_FORMAT, "Nationality must be an ISO 3166 alpha-3 code"
    return True, None, None


def validate_place_of_birth(value: str) -> tuple[bool, ErrorCode | None, str | None]:
    stripped = value.strip()
    if not (2 <= len(stripped) <= 60) or not _PLACE_RE.match(stripped):
        return False, ErrorCode.INVALID_FORMAT, "Place of birth has invalid format or length"
    return True, None, None


def validate_mrz_raw(value: str) -> tuple[bool, ErrorCode | None, str | None]:
    """Validate TD3/TD2/TD1 MRZ line lengths and ICAO 9303 check digits (Appendix C)."""
    lines = [ln.strip().upper() for ln in value.strip().splitlines() if ln.strip()]
    if len(lines) == 2 and len(lines[0]) == 44 and len(lines[1]) == 44:
        l2 = lines[1]
        checks = [
            (l2[0:9], l2[9]),
            (l2[13:19], l2[19]),
            (l2[21:27], l2[27]),
            (l2[28:42], l2[42]),
            (l2[0:10] + l2[13:20] + l2[21:43], l2[43]),
        ]
        for seg, cd in checks:
            if not icao_check_digit_valid(seg, cd):
                return False, ErrorCode.INVALID_CHECKSUM, "MRZ ICAO 9303 check digit failed"
        return True, None, None

    if len(lines) == 2 and len(lines[0]) == 36 and len(lines[1]) == 36:
        l2 = lines[1]
        if not (
            icao_check_digit_valid(l2[0:9], l2[9])
            and icao_check_digit_valid(l2[13:19], l2[19])
            and icao_check_digit_valid(l2[21:27], l2[27])
        ):
            return False, ErrorCode.INVALID_CHECKSUM, "TD2 MRZ check digit failed"
        return True, None, None

    if len(lines) == 3 and all(len(ln) == 30 for ln in lines):
        l1, l2 = lines[0], lines[1]
        if not (
            icao_check_digit_valid(l1[5:14], l1[14])
            and icao_check_digit_valid(l2[0:6], l2[6])
            and icao_check_digit_valid(l2[8:14], l2[14])
        ):
            return False, ErrorCode.INVALID_CHECKSUM, "TD1 MRZ check digit failed"
        return True, None, None

    return False, ErrorCode.INVALID_FORMAT, "MRZ does not match TD3, TD2, or TD1 structure"


def validate_issuing_authority(value: str, rules: RulesConfig) -> tuple[bool, ErrorCode | None, str | None]:
    stripped = value.strip()
    if not stripped:
        return False, ErrorCode.INVALID_FORMAT, "Issuing authority cannot be empty"
    _ = rules  # Lookup list available for enrichment/scoring
    return True, None, None


def validate_single_field(
    field_name: str,
    value: str,
    doc_type: str,
    rules: RulesConfig,
    precision: str = "DAY",
) -> tuple[bool, ErrorCode | None, str | None]:
    """Dispatch field validation by field name."""
    if field_name == "document_number":
        ok, code, msg, _ = validate_document_number(value, doc_type, rules)
        return ok, code, msg
    if field_name in ("full_name", "father_or_spouse_name"):
        return validate_name(value, field_name)
    if field_name == "date_of_birth":
        return validate_date_iso(
            value,
            precision=precision,
            allow_year_only=(doc_type == "AADHAAR"),
            check_age_bounds=True,
        )
    if field_name in ("issue_date", "expiry_date"):
        return validate_date_iso(value, precision="DAY", allow_year_only=False, check_age_bounds=False)
    if field_name == "gender":
        return validate_gender(value)
    if field_name == "address_full":
        return validate_address(value)
    if field_name == "pincode":
        return validate_pincode(value)
    if field_name == "state_or_region":
        return validate_state_or_region(value, rules)
    if field_name == "nationality":
        return validate_nationality(value)
    if field_name == "place_of_birth":
        return validate_place_of_birth(value)
    if field_name == "mrz_raw":
        return validate_mrz_raw(value)
    if field_name == "issuing_authority":
        return validate_issuing_authority(value, rules)
    return True, None, None
