"""MRZ locator, OCR-B repair, TD3/TD2/TD1 parser, and visual-zone cross-check (FR-ENT-13)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.ocr.interface import OcrLine, OcrToken
from app.validate.checksums import icao_check_digit_valid

_DIGIT_FROM_LETTER: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
}
_LETTER_FROM_DIGIT: dict[str, str] = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}


@dataclass
class MrzParseResult:
    """Parsed fields from TD3, TD2, or TD1 Machine Readable Zone."""

    format_type: str  # TD3, TD2, TD1
    mrz_raw: str
    document_number: str
    full_name: str
    nationality: str
    date_of_birth: str  # YYYY-MM-DD
    gender: str
    expiry_date: str  # YYYY-MM-DD
    check_digits_valid: bool
    tokens: list[OcrToken] = field(default_factory=list)
    bbox: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    page: int = 0


def _repair_digits(seg: str) -> str:
    return "".join(_DIGIT_FROM_LETTER.get(ch, ch) for ch in seg)


def _repair_letters(seg: str) -> str:
    return "".join(_LETTER_FROM_DIGIT.get(ch, ch) for ch in seg)


def _mrz_date_to_iso(yymmdd: str, is_expiry: bool = False) -> str | None:
    repaired = _repair_digits(yymmdd)
    if len(repaired) != 6 or not repaired.isdigit():
        return None
    yy = int(repaired[0:2])
    mm = int(repaired[2:4])
    dd = int(repaired[4:6])
    if not (1 <= mm <= 12 and 1 <= dd <= 31):
        return None
    century = 2000
    if (is_expiry and yy > 60) or (not is_expiry and yy >= 30):
        century = 1900
    year = century + yy
    return f"{year:04d}-{mm:02d}-{dd:02d}"


def _mrz_sex_to_gender(ch: str) -> str:
    if ch == "M":
        return "MALE"
    if ch == "F":
        return "FEMALE"
    return "UNSPECIFIED"


def detect_mrz_lines(ocr_lines: list[OcrLine]) -> tuple[list[str], list[OcrToken], list[int], int]:
    """Locate MRZ zone by '<' filler-character pattern."""
    mrz_ocr_lines = [
        ln for ln in ocr_lines if ln.text.count("<") >= 4 or len(ln.text.replace(" ", "")) >= 28 and "<" in ln.text
    ]
    if len(mrz_ocr_lines) < 2:
        return [], [], [0, 0, 0, 0], 0

    cleaned = [re.sub(r"\s+", "", ln.text.upper()) for ln in mrz_ocr_lines[-3:]]
    tokens = [t for ln in mrz_ocr_lines[-3:] for t in ln.tokens]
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
    page = mrz_ocr_lines[-1].page
    return cleaned, tokens, bbox, page


def parse_mrz(
    lines: list[str],
    tokens: list[OcrToken] | None = None,
    bbox: list[int] | None = None,
    page: int = 0,
) -> MrzParseResult | None:
    """Parse TD3 (2x44), TD2 (2x36), or TD1 (3x30) MRZ lines."""
    norm = [re.sub(r"[^A-Z0-9<]", "<", ln.strip().upper()) for ln in lines if ln.strip()]
    toks = tokens or []
    box = bbox or [0, 0, 0, 0]

    # TD3: 2 lines of 44
    if len(norm) >= 2 and len(norm[-2]) >= 40 and len(norm[-1]) >= 40:
        l1 = norm[-2].ljust(44, "<")[:44]
        l2 = norm[-1].ljust(44, "<")[:44]

        name_raw = l1[5:44]
        name_parts = name_raw.split("<<", 1)
        surname = _repair_letters(name_parts[0].replace("<", " ").strip())
        given = _repair_letters(name_parts[1].replace("<", " ").strip()) if len(name_parts) > 1 else ""
        full_name = f"{given} {surname}".strip() if given else surname

        doc_num_raw = l2[0:9]
        doc_cd = _repair_digits(l2[9])
        nationality = _repair_letters(l2[10:13]).replace("<", "")
        dob_raw = _repair_digits(l2[13:19])
        dob_cd = _repair_digits(l2[19])
        sex = l2[20]
        exp_raw = _repair_digits(l2[21:27])
        exp_cd = _repair_digits(l2[27])
        pers_raw = l2[28:42]
        pers_cd = _repair_digits(l2[42])
        comp_cd = _repair_digits(l2[43])

        repaired_l2 = (
            doc_num_raw
            + doc_cd
            + nationality.ljust(3, "<")
            + dob_raw
            + dob_cd
            + sex
            + exp_raw
            + exp_cd
            + pers_raw
            + pers_cd
            + comp_cd
        )

        valid_checks = (
            icao_check_digit_valid(doc_num_raw, doc_cd)
            and icao_check_digit_valid(dob_raw, dob_cd)
            and icao_check_digit_valid(exp_raw, exp_cd)
            and icao_check_digit_valid(pers_raw, pers_cd)
            and icao_check_digit_valid(
                doc_num_raw + doc_cd + dob_raw + dob_cd + exp_raw + exp_cd + pers_raw + pers_cd, comp_cd
            )
        )

        return MrzParseResult(
            format_type="TD3",
            mrz_raw=f"{l1}\n{repaired_l2}",
            document_number=doc_num_raw.replace("<", ""),
            full_name=full_name,
            nationality=nationality,
            date_of_birth=_mrz_date_to_iso(dob_raw, is_expiry=False) or "",
            gender=_mrz_sex_to_gender(sex),
            expiry_date=_mrz_date_to_iso(exp_raw, is_expiry=True) or "",
            check_digits_valid=valid_checks,
            tokens=toks,
            bbox=box,
            page=page,
        )

    # TD2: 2 lines of 36
    if len(norm) >= 2 and 34 <= len(norm[-2]) <= 38 and 34 <= len(norm[-1]) <= 38:
        l1 = norm[-2].ljust(36, "<")[:36]
        l2 = norm[-1].ljust(36, "<")[:36]
        name_parts = l1[5:36].split("<<", 1)
        surname = _repair_letters(name_parts[0].replace("<", " ").strip())
        given = _repair_letters(name_parts[1].replace("<", " ").strip()) if len(name_parts) > 1 else ""
        full_name = f"{given} {surname}".strip() if given else surname
        doc_num_raw, doc_cd = l2[0:9], _repair_digits(l2[9])
        nationality = _repair_letters(l2[10:13]).replace("<", "")
        dob_raw, dob_cd = _repair_digits(l2[13:19]), _repair_digits(l2[19])
        sex = l2[20]
        exp_raw, exp_cd = _repair_digits(l2[21:27]), _repair_digits(l2[27])
        valid_checks = (
            icao_check_digit_valid(doc_num_raw, doc_cd)
            and icao_check_digit_valid(dob_raw, dob_cd)
            and icao_check_digit_valid(exp_raw, exp_cd)
        )
        return MrzParseResult(
            format_type="TD2",
            mrz_raw=f"{l1}\n{l2}",
            document_number=doc_num_raw.replace("<", ""),
            full_name=full_name,
            nationality=nationality,
            date_of_birth=_mrz_date_to_iso(dob_raw, is_expiry=False) or "",
            gender=_mrz_sex_to_gender(sex),
            expiry_date=_mrz_date_to_iso(exp_raw, is_expiry=True) or "",
            check_digits_valid=valid_checks,
            tokens=toks,
            bbox=box,
            page=page,
        )

    # TD1: 3 lines of 30
    if len(norm) == 3 and all(28 <= len(ln) <= 32 for ln in norm):
        l1 = norm[0].ljust(30, "<")[:30]
        l2 = norm[1].ljust(30, "<")[:30]
        l3 = norm[2].ljust(30, "<")[:30]
        doc_num_raw, doc_cd = l1[5:14], _repair_digits(l1[14])
        dob_raw, dob_cd = _repair_digits(l2[0:6]), _repair_digits(l2[6])
        sex = l2[7]
        exp_raw, exp_cd = _repair_digits(l2[8:14]), _repair_digits(l2[14])
        nationality = _repair_letters(l2[15:18]).replace("<", "")
        name_parts = l3.split("<<", 1)
        surname = _repair_letters(name_parts[0].replace("<", " ").strip())
        given = _repair_letters(name_parts[1].replace("<", " ").strip()) if len(name_parts) > 1 else ""
        full_name = f"{given} {surname}".strip() if given else surname
        valid_checks = (
            icao_check_digit_valid(doc_num_raw, doc_cd)
            and icao_check_digit_valid(dob_raw, dob_cd)
            and icao_check_digit_valid(exp_raw, exp_cd)
        )
        return MrzParseResult(
            format_type="TD1",
            mrz_raw=f"{l1}\n{l2}\n{l3}",
            document_number=doc_num_raw.replace("<", ""),
            full_name=full_name,
            nationality=nationality,
            date_of_birth=_mrz_date_to_iso(dob_raw, is_expiry=False) or "",
            gender=_mrz_sex_to_gender(sex),
            expiry_date=_mrz_date_to_iso(exp_raw, is_expiry=True) or "",
            check_digits_valid=valid_checks,
            tokens=toks,
            bbox=box,
            page=page,
        )

    return None


def cross_check_mrz_viz(mrz: MrzParseResult, viz_fields: dict[str, str]) -> list[str]:
    """Compare MRZ values against printed visual zone (FR-ENT-13, Section 7.4)."""
    mismatches: list[str] = []
    if (
        "document_number" in viz_fields
        and mrz.document_number
        and viz_fields["document_number"].strip().upper() != mrz.document_number.strip().upper()
    ):
        mismatches.append("document_number")
    if (
        "date_of_birth" in viz_fields
        and mrz.date_of_birth
        and viz_fields["date_of_birth"].strip() != mrz.date_of_birth.strip()
    ):
        mismatches.append("date_of_birth")
    if "expiry_date" in viz_fields and mrz.expiry_date and viz_fields["expiry_date"].strip() != mrz.expiry_date.strip():
        mismatches.append("expiry_date")
    if "full_name" in viz_fields and mrz.full_name:
        v_tokens = set(viz_fields["full_name"].upper().split())
        m_tokens = set(mrz.full_name.upper().split())
        if v_tokens and m_tokens and not (v_tokens & m_tokens):
            mismatches.append("full_name")
    return mismatches
