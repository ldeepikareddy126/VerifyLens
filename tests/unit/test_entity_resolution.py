"""Unit tests for Stage 4 Entity Resolution (classifier, OCR correction, cleaning, dates, gender)."""

from __future__ import annotations

from app.entities.classifier import classify_document
from app.entities.date_parser import parse_date
from app.entities.gender_normalizer import normalize_gender
from app.entities.name_cleaner import clean_name
from app.entities.ocr_correction import checksum_guided_correction, positional_correction
from app.entities.pipeline import _tokens_for_entity_span, run_entity_resolution
from app.ocr.interface import OcrLine, OcrResult, OcrToken
from app.validate.checksums import icao_compute_check_digit, verhoeff_compute_digit, verhoeff_valid


def test_clean_name() -> None:
    assert clean_name("S/O: Shri Ramesh Kumar") == "Ramesh Kumar"
    assert clean_name("D/O Smt.   Anita   Devi!!") == "Anita Devi"
    assert clean_name("Mr. Rohan Sharma") == "Rohan Sharma"


def test_parse_date_all_formats() -> None:
    assert parse_date("14/07/1998").iso_date == "1998-07-14"
    assert parse_date("14-07-1998").precision == "DAY"
    assert parse_date("14.07.1998").iso_date == "1998-07-14"
    assert parse_date("14 Jul 1998").iso_date == "1998-07-14"
    yr = parse_date("1998")
    assert yr is not None and yr.iso_date == "1998" and yr.precision == "YEAR"


def test_normalize_gender() -> None:
    assert normalize_gender("M") == "MALE"
    assert normalize_gender("पुरुष") == "MALE"
    assert normalize_gender("Female") == "FEMALE"
    assert normalize_gender("महिला") == "FEMALE"
    assert normalize_gender("Transgender") == "TRANSGENDER"


def test_positional_and_checksum_correction() -> None:
    # PAN: 0/O and 1/I confusion in letter vs digit positions
    corrected, count, flags = positional_correction("ABCP5I234K", "PAN")
    assert corrected == "ABCPS1234K"
    assert count == 2
    assert "OCR_CORRECTED" in flags

    # Checksum-guided correction on Aadhaar (unique candidate)
    prefix = "23456723456"
    valid_aadhaar = prefix + verhoeff_compute_digit(prefix)
    # Introduce single confusion: replace '5' with '8' (no other 5/8 confusion passes Verhoeff)
    idx_5 = valid_aadhaar.index("5")
    corrupted = valid_aadhaar[:idx_5] + "8" + valid_aadhaar[idx_5 + 1 :]
    res, was_corr, flag = checksum_guided_correction(
        corrupted,
        verhoeff_valid,
        confusion_map={"8": ["5"], "5": ["8"]},
    )
    assert was_corr
    assert res == valid_aadhaar
    assert flag == "OCR_CORRECTED"


def test_classify_document(rules_config) -> None:
    tok = OcrToken("INCOME TAX DEPARTMENT", [10, 10, 200, 30], [[10, 10], [200, 10], [200, 30], [10, 30]], 0.99)
    lines = [
        OcrLine("INCOME TAX DEPARTMENT", [tok], [10, 10, 200, 30], 0.99),
        OcrLine("PERMANENT ACCOUNT NUMBER ABCPS1234K", [tok], [10, 40, 200, 60], 0.99),
    ]
    doc_type, conf = classify_document(lines, rules_config.document_types)
    assert doc_type == "PAN"
    assert conf > 0.5


def test_fr_ent_04_ner_entity_span_maps_to_source_tokens_for_provenance() -> None:
    name = OcrToken("Ramesh", [80, 40, 145, 58], [[80, 40], [145, 40], [145, 58], [80, 58]], 0.91)
    surname = OcrToken("Kumar", [151, 40, 205, 58], [[151, 40], [205, 40], [205, 58], [151, 58]], 0.88)
    line = OcrLine("Name: Ramesh Kumar", [name, surname], [80, 40, 205, 58], 0.895)

    entity_tokens = _tokens_for_entity_span(line, start_char=6, end_char=18)

    assert entity_tokens == [name, surname]


def test_fr_ent_13_mrz_without_source_tokens_has_no_invented_ocr_confidence(rules_config) -> None:
    first_line = "P<INDSHARMA<<ROHAN<<<<<<<<<<<<<<<<<<<<<<<<<<"
    document_raw = "A1234567<"
    document_check = icao_compute_check_digit(document_raw)
    dob_raw = "980714"
    dob_check = icao_compute_check_digit(dob_raw)
    expiry_raw = "320101"
    expiry_check = icao_compute_check_digit(expiry_raw)
    personal_raw = "<" * 14
    personal_check = icao_compute_check_digit(personal_raw)
    composite_check = icao_compute_check_digit(
        document_raw + document_check + dob_raw + dob_check + expiry_raw + expiry_check + personal_raw + personal_check
    )
    second_line = (
        f"{document_raw}{document_check}IND{dob_raw}{dob_check}M"
        f"{expiry_raw}{expiry_check}{personal_raw}{personal_check}{composite_check}"
    )
    lines = [
        OcrLine(first_line, [], [0, 0, 440, 20], 0.0),
        OcrLine(second_line, [], [0, 22, 440, 42], 0.0),
    ]

    result = run_entity_resolution(
        [OcrResult(lines=lines, raw_text="\n".join(line.text for line in lines))],
        rules=rules_config,
        document_hint="PASSPORT",
    )

    assert result.fields["mrz_raw"]["ocr_confidences"] == []
    assert result.fields["nationality"]["ocr_confidences"] == []
