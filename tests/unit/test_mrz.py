"""Unit tests for MRZ parsing (TD3, TD2, TD1) and VIZ cross-check (TST-01, TST-02)."""

from __future__ import annotations

from app.entities.mrz_parser import cross_check_mrz_viz, parse_mrz
from app.validate.checksums import icao_compute_check_digit


def test_parse_td3_mrz_valid_and_cross_check() -> None:
    l1 = "P<INDSHARMA<<ROHAN<<<<<<<<<<<<<<<<<<<<<<<<<<"
    doc_raw = "A1234567<"
    doc_cd = icao_compute_check_digit(doc_raw)
    dob_raw = "980714"
    dob_cd = icao_compute_check_digit(dob_raw)
    exp_raw = "320101"
    exp_cd = icao_compute_check_digit(exp_raw)
    pers_raw = "<" * 14
    pers_cd = icao_compute_check_digit(pers_raw)
    comp_cd = icao_compute_check_digit(doc_raw + doc_cd + dob_raw + dob_cd + exp_raw + exp_cd + pers_raw + pers_cd)
    l2 = f"{doc_raw}{doc_cd}IND{dob_raw}{dob_cd}M{exp_raw}{exp_cd}{pers_raw}{pers_cd}{comp_cd}"

    res = parse_mrz([l1, l2])
    assert res is not None
    assert res.format_type == "TD3"
    assert res.check_digits_valid is True
    assert res.document_number == "A1234567"
    assert res.date_of_birth == "1998-07-14"
    assert res.expiry_date == "2032-01-01"
    assert res.nationality == "IND"

    mismatches = cross_check_mrz_viz(
        res,
        {
            "document_number": "A1234567",
            "date_of_birth": "1998-07-14",
            "expiry_date": "2032-01-01",
            "full_name": "ROHAN SHARMA",
        },
    )
    assert mismatches == []

    mismatches_bad = cross_check_mrz_viz(res, {"document_number": "A9999999"})
    assert "document_number" in mismatches_bad
