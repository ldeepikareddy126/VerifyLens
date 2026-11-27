"""Unit tests for Stage 5 validators, cross-field rules, masking, and status (TST-01)."""

from __future__ import annotations

import time

from app.core.security import SCOPE_AADHAAR_UNMASK, SCOPE_EXTRACT
from app.validate.checksums import verhoeff_compute_digit
from app.validate.models import QualityInfo, TelemetryInfo
from app.validate.pipeline import run_validation


def test_aadhaar_masked_by_default_and_unmasked_with_scope(rules_config) -> None:
    prefix = "23456789012"
    valid_aadhaar = prefix + verhoeff_compute_digit(prefix)
    raw_fields = {
        "document_number": {
            "value": valid_aadhaar,
            "confidence": 0.97,
            "source": "ANCHOR_REGEX",
            "bbox": [0, 0, 10, 10],
        },
        "full_name": {"value": "ANANYA RAO", "confidence": 0.95, "source": "NER", "bbox": [0, 0, 10, 10]},
        "date_of_birth": {"value": "1995-05-10", "confidence": 0.96, "source": "ANCHOR_REGEX", "bbox": [0, 0, 10, 10]},
        "gender": {"value": "FEMALE", "confidence": 0.95, "source": "ANCHOR_REGEX", "bbox": [0, 0, 10, 10]},
    }
    q = QualityInfo(verdict="PASS", sharpness=300.0, warnings=[])

    # Default scope -> masked
    res_masked = run_validation(
        request_id="req_test1",
        doc_type="AADHAAR",
        raw_fields=raw_fields,
        quality_info=q,
        rules=rules_config,
        scopes=frozenset({SCOPE_EXTRACT}),
        telemetry=TelemetryInfo(profile="cpu"),
        model_versions={"ocr": "test", "ner": "test", "rules": "2026.11"},
    )
    assert res_masked.status == "VERIFIED"
    assert res_masked.fields["document_number"].value == f"XXXX XXXX {valid_aadhaar[-4:]}"

    # With aadhaar:unmask scope -> full number
    res_unmasked = run_validation(
        request_id="req_test2",
        doc_type="AADHAAR",
        raw_fields=raw_fields,
        quality_info=q,
        rules=rules_config,
        scopes=frozenset({SCOPE_EXTRACT, SCOPE_AADHAAR_UNMASK}),
        telemetry=TelemetryInfo(profile="cpu"),
        model_versions={"ocr": "test", "ner": "test", "rules": "2026.11"},
    )
    assert res_unmasked.fields["document_number"].value == valid_aadhaar


def test_pan_surname_mismatch_is_soft_review_required(rules_config) -> None:
    raw_fields = {
        "document_number": {
            "value": "ABCPS1234K",
            "confidence": 0.98,
            "source": "ANCHOR_REGEX",
            "bbox": [0, 0, 10, 10],
        },
        "full_name": {"value": "ROHAN VERMA", "confidence": 0.96, "source": "NER", "bbox": [0, 0, 10, 10]},
        "father_or_spouse_name": {"value": "VIKRAM VERMA", "confidence": 0.95, "source": "NER", "bbox": [0, 0, 10, 10]},
        "date_of_birth": {"value": "1998-07-14", "confidence": 0.97, "source": "ANCHOR_REGEX", "bbox": [0, 0, 10, 10]},
    }
    res = run_validation(
        request_id="req_pan_soft",
        doc_type="PAN",
        raw_fields=raw_fields,
        quality_info=QualityInfo(verdict="PASS", sharpness=300.0, warnings=[]),
        rules=rules_config,
        scopes=frozenset({SCOPE_EXTRACT}),
        telemetry=TelemetryInfo(profile="cpu"),
        model_versions={"ocr": "test", "ner": "test", "rules": "2026.11"},
    )
    assert res.status == "REVIEW_REQUIRED"
    assert res.review_required is True
    assert any(e.code == "PAN_SURNAME_MISMATCH" and e.severity == "SOFT" for e in res.validation_errors)


def test_fr_val_07_different_ocr_confidences_produce_different_field_confidences(rules_config) -> None:
    quality = QualityInfo(verdict="PASS", sharpness=300.0, warnings=[])
    model_versions = {"ocr": "test", "ner": "test", "rules": rules_config.version}
    field_confidences: list[float] = []

    for confidence in (0.55, 0.95):
        response = run_validation(
            request_id=f"confidence-{confidence}",
            doc_type="PAN",
            raw_fields={
                "document_number": {
                    "value": "ABCPS1234K",
                    "ocr_confidences": [confidence],
                    "source": "ANCHOR_REGEX",
                    "bbox": [1, 2, 30, 12],
                }
            },
            quality_info=quality,
            rules=rules_config,
            scopes=frozenset({SCOPE_EXTRACT}),
            telemetry=TelemetryInfo(profile="cpu", ingestion_ms=12.0, preprocessing_ms=8.0, ocr_ms=20.0),
            model_versions=model_versions,
        )
        field_confidences.append(response.fields["document_number"].confidence)
        assert response.telemetry.validation_ms > 0
        assert response.telemetry.total_latency_ms >= response.telemetry.validation_ms

    assert field_confidences[0] != field_confidences[1]


def test_tst_04_total_telemetry_uses_elapsed_pipeline_time(rules_config) -> None:
    started_at = time.perf_counter()
    time.sleep(0.01)
    response = run_validation(
        request_id="timed-validation",
        doc_type="PAN",
        raw_fields={},
        quality_info=QualityInfo(verdict="PASS", sharpness=300.0, warnings=[]),
        rules=rules_config,
        scopes=frozenset({SCOPE_EXTRACT}),
        telemetry=TelemetryInfo(profile="cpu", ingestion_ms=5.0),
        model_versions={"ocr": "test", "ner": "test", "rules": rules_config.version},
        total_started_at=started_at,
    )
    assert response.telemetry.total_latency_ms >= 10.0
    assert response.telemetry.validation_ms > 0
