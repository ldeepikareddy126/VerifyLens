"""Unit tests for Stage 1 quality gate metrics and classification (TST-01)."""

from __future__ import annotations

import numpy as np

from app.core.errors import ErrorCode
from app.ingest.quality import QualityMetrics, classify_quality, compute_quality


def test_quality_classification_pass_warn_reject(rules_config) -> None:
    thresholds = rules_config.quality_thresholds

    res_pass = classify_quality(
        QualityMetrics(sharpness=250.0, glare_ratio=0.01, contrast_stddev=50.0, document_coverage=0.75),
        thresholds,
    )
    assert res_pass.verdict == "PASS"
    assert res_pass.warnings == []

    res_warn = classify_quality(
        QualityMetrics(sharpness=70.0, glare_ratio=0.01, contrast_stddev=50.0, document_coverage=0.75),
        thresholds,
    )
    assert res_warn.verdict == "WARN"
    assert ErrorCode.LOW_SHARPNESS.value in res_warn.warnings

    res_reject = classify_quality(
        QualityMetrics(sharpness=10.0, glare_ratio=0.40, contrast_stddev=5.0, document_coverage=0.10),
        thresholds,
    )
    assert res_reject.verdict == "REJECT"
    assert len(res_reject.retake_hints) >= 2


def test_compute_quality_blank_image(rules_config) -> None:
    blank = np.full((400, 600, 3), 128, dtype=np.uint8)
    res = compute_quality(blank, rules_config.quality_thresholds)
    assert res.verdict == "REJECT"
    assert res.metrics.sharpness == 0.0
