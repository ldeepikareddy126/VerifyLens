"""Tests for the document-level evaluation metrics (TST-04, TST-05)."""

from __future__ import annotations

import pytest

from eval.metrics import (
    bootstrap_f1_ci,
    bootstrap_paired_difference_ci,
    compute_cer,
    compute_ece,
    compute_field_f1,
    compute_macro_field_f1,
    compute_preprocessing_benefit,
    compute_wer,
    is_field_correct,
)


def test_tst_04_cer_and_wer_match_hand_computed_examples() -> None:
    assert compute_cer("sitting", "kitten") == pytest.approx(3 / 6)
    assert compute_wer("one wrong word", "one right word") == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="ground_truth"):
        compute_cer("", "")
    with pytest.raises(ValueError, match="ground_truth"):
        compute_wer("", "")


def test_tst_05_field_comparison_normalizes_ids_dates_and_fuzzy_text() -> None:
    assert is_field_correct("1234 5678-90", "1234567890", "document_number")
    assert is_field_correct("14/07/1998", "1998-07-14", "date_of_birth")
    assert is_field_correct("Ramesh Kumr", "Ramesh Kumar", "full_name", allow_fuzzy_text=True)
    assert not is_field_correct("ABCPS1234K", "ABCPS1234M", "document_number")


def test_tst_05_wrong_value_counts_as_false_positive_and_false_negative() -> None:
    scores = compute_field_f1(
        [{"document_number": "ABCPS1234K"}],
        [{"document_number": "ABCPS1234M"}],
        field_name="document_number",
    )
    assert scores == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_tst_05_macro_f1_and_document_bootstrap_are_deterministic() -> None:
    predictions = [
        {"document_number": "A1", "full_name": "Ramesh Kumr"},
        {"document_number": "B2", "full_name": "Anita Devi"},
    ]
    ground_truths = [
        {"document_number": "A1", "full_name": "Ramesh Kumar"},
        {"document_number": "B2", "full_name": "Anita Devi"},
    ]
    assert compute_macro_field_f1(predictions, ground_truths) == 1.0
    assert bootstrap_f1_ci(predictions, ground_truths, n_bootstrap=100, seed=7) == (1.0, 1.0)


def test_tst_05_bootstrap_requires_valid_paired_documents_and_samples() -> None:
    with pytest.raises(ValueError, match="At least one document"):
        bootstrap_f1_ci([], [])
    with pytest.raises(ValueError, match="at least one"):
        bootstrap_paired_difference_ci([0.2], [0.1], n_bootstrap=0)
    with pytest.raises(ValueError, match="equal length"):
        compute_preprocessing_benefit([0.2], [0.1, 0.05])
    with pytest.raises(ValueError, match="At least one paired"):
        compute_preprocessing_benefit([], [])


def test_tst_05_paired_preprocessing_difference_and_ece() -> None:
    assert bootstrap_paired_difference_ci([0.2, 0.4], [0.1, 0.2], n_bootstrap=100) == (0.1, 0.2)
    assert compute_preprocessing_benefit([0.2, 0.4], [0.1, 0.2]) == 0.5
    assert compute_ece([0.9, 0.2], [1, 0]) == pytest.approx(0.15)
    assert compute_ece([], []) is None


def test_tst_05_ece_rejects_mismatched_or_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        compute_ece([0.8], [])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_ece([1.2], [1])
