"""Regression test for synthetic validator false-verification cases."""

from __future__ import annotations

from eval.benchmark import run_adversarial_benchmark


def test_tst_06_synthetic_validator_records_are_not_false_verified() -> None:
    report = run_adversarial_benchmark(count=1000)
    assert report["false_verification_rate"] < 0.02
    assert report["wrongly_verified"] == 0
    assert len(report["dataset_sha256"]) == 64
