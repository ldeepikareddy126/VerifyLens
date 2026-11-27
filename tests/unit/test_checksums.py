"""Unit and property-based tests for Verhoeff, ICAO 9303, and PAN checksums (TST-01, TST-02)."""

from __future__ import annotations

from app.validate.checksums import (
    icao_check_digit_valid,
    icao_compute_check_digit,
    is_valid_aadhaar_format,
    is_valid_pan_format,
    is_valid_passport_format,
    verhoeff_compute_digit,
    verhoeff_valid,
)


def test_verhoeff_valid_and_mutations() -> None:
    prefix = "23456789012"
    full = prefix + verhoeff_compute_digit(prefix)
    assert verhoeff_valid(full)

    # Every single-digit change must fail Verhoeff (Appendix B)
    for pos in range(12):
        for new_d in "0123456789":
            if new_d != full[pos]:
                mutated = full[:pos] + new_d + full[pos + 1 :]
                assert not verhoeff_valid(mutated)

    # Every adjacent swap of different digits must fail Verhoeff (Appendix B)
    for pos in range(11):
        if full[pos] != full[pos + 1]:
            swapped = full[:pos] + full[pos + 1] + full[pos] + full[pos + 2 :]
            assert not verhoeff_valid(swapped)


def test_icao_9303_check_digit() -> None:
    doc = "L898902C<"
    cd = icao_compute_check_digit(doc)
    assert icao_check_digit_valid(doc, cd)
    for alt in "0123456789":
        if alt != cd:
            assert not icao_check_digit_valid(doc, alt)


def test_pan_and_aadhaar_and_passport_formats() -> None:
    assert is_valid_pan_format("ABCPS1234K")
    assert not is_valid_pan_format("ABCPZ12345")
    assert not is_valid_pan_format("ABCZS1234K")  # Z is not a valid 4th char entity type

    assert is_valid_aadhaar_format("234567890126") == (True, False)
    assert is_valid_aadhaar_format("XXXX XXXX 1234") == (True, True)
    assert is_valid_aadhaar_format("134567890126") == (False, False)  # cannot start with 1

    assert is_valid_passport_format("A1234567")
    assert not is_valid_passport_format("Q1234567")  # Q excluded
