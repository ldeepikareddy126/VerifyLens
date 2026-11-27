"""Stage 5 Validation & Confidence Gating orchestrator (FR-VAL-01 to FR-VAL-10)."""

from __future__ import annotations

import time
from typing import Any

from app.core.errors import ErrorCode
from app.core.metrics import FIELD_CONFIDENCE, REVIEW_REQUIRED_TOTAL
from app.rules.loader import RulesConfig, RuleSeverity
from app.validate.confidence import compute_field_confidence, is_field_review_required
from app.validate.cross_field import run_cross_field_validations
from app.validate.field_validators import validate_single_field
from app.validate.masking import mask_aadhaar, should_unmask_aadhaar
from app.validate.models import (
    ExtractedField,
    ExtractionResponse,
    QualityInfo,
    TelemetryInfo,
    ValidationErrorItem,
)
from app.validate.sanitizer import sanitize_field_value
from app.validate.status import determine_document_status


def run_validation(
    request_id: str,
    doc_type: str,
    raw_fields: dict[str, dict[str, Any]],
    quality_info: QualityInfo,
    rules: RulesConfig,
    scopes: frozenset[str] | set[str],
    telemetry: TelemetryInfo,
    model_versions: dict[str, str],
    schema_version: str = "1.0",
    has_back_side: bool = False,
    mrz_viz_mismatches: list[str] | None = None,
    ambiguous_fields: set[str] | None = None,
    raw_ocr_text: str | None = None,
    total_started_at: float | None = None,
) -> ExtractionResponse:
    """Validate extracted fields, run cross-field rules, mask Aadhaar, and compute status."""
    t0 = time.perf_counter()
    doc_cfg = rules.document_types[doc_type]

    mandatory = list(doc_cfg.mandatory_fields)
    if has_back_side and doc_cfg.mandatory_back_fields:
        mandatory.extend(doc_cfg.mandatory_back_fields)

    validated_fields: dict[str, ExtractedField] = {}
    validation_errors: list[ValidationErrorItem] = []
    ambiguous = ambiguous_fields or set()

    # 1. Validate each extracted field
    for field_name, raw in raw_fields.items():
        raw_val = raw.get("value")
        if raw_val is None or str(raw_val).strip() == "":
            continue

        precision = str(raw.get("precision", "DAY"))
        sanitized = sanitize_field_value(field_name, str(raw_val))

        ocr_confs: list[float] = raw.get("ocr_confidences", [float(raw.get("confidence", 0.0))])
        ner_conf: float | None = raw.get("ner_confidence")
        corrections_count = int(raw.get("corrections_applied", 0))

        conf = compute_field_confidence(
            ocr_confidences=ocr_confs,
            ner_confidence=ner_conf,
            corrections_applied=corrections_count,
        )
        threshold = rules.get_confidence_threshold(field_name)
        flags: list[str] = list(raw.get("flags", []))

        is_valid, err_code, err_msg = validate_single_field(
            field_name=field_name,
            value=sanitized,
            doc_type=doc_type,
            rules=rules,
            precision=precision,
        )

        # Driving license format failures are SOFT per Section 7.3
        if not is_valid and err_code is not None:
            default_sev: RuleSeverity = (
                "SOFT" if (doc_type == "DRIVING_LICENSE" and field_name == "document_number") else "HARD"
            )
            sev = rules.get_severity(err_code.value, default_sev)
            validation_errors.append(
                ValidationErrorItem(
                    field=field_name,
                    code=err_code.value,
                    severity=sev,
                    message=err_msg or "Validation failed",
                )
            )
            is_valid_flag = False
        else:
            is_valid_flag = True

        if field_name in ambiguous:
            validation_errors.append(
                ValidationErrorItem(
                    field=field_name,
                    code=ErrorCode.AMBIGUOUS_CORRECTION.value,
                    severity=rules.get_severity(ErrorCode.AMBIGUOUS_CORRECTION.value, "SOFT"),
                    message="Multiple checksum-valid corrections exist; none applied",
                )
            )

        low_conf = conf < threshold
        if low_conf and ErrorCode.LOW_CONFIDENCE.value not in flags:
            flags.append(ErrorCode.LOW_CONFIDENCE.value)

        soft_failed_for_field = any(e.field == field_name and e.severity == "SOFT" for e in validation_errors)
        field_review = is_field_review_required(
            confidence=conf,
            threshold=threshold,
            soft_rule_failed=soft_failed_for_field,
        )

        # Mask Aadhaar by default after running validation on full number (FR-VAL-08)
        display_value = sanitized
        if doc_type == "AADHAAR" and field_name == "document_number" and not should_unmask_aadhaar(scopes):
            display_value = mask_aadhaar(sanitized)

        bbox = [int(x) for x in raw.get("bbox", [0, 0, 0, 0])]
        source = raw.get("source", "ANCHOR_REGEX")
        page = int(raw.get("page", 0))

        FIELD_CONFIDENCE.labels(field_name=field_name).observe(conf)

        validated_fields[field_name] = ExtractedField(
            value=display_value,
            confidence=conf,
            valid=is_valid_flag,
            review_required=field_review,
            source=source,
            flags=flags,
            bbox=bbox,
            page=page,
            precision="YEAR"
            if (field_name == "date_of_birth" and precision == "YEAR")
            else ("DAY" if "date" in field_name else None),
        )

    # 2. Check missing mandatory fields
    for m_field in mandatory:
        if m_field not in validated_fields or validated_fields[m_field].value is None:
            validation_errors.append(
                ValidationErrorItem(
                    field=m_field,
                    code=ErrorCode.MISSING_MANDATORY_FIELD.value,
                    severity="HARD",
                    message="Mandatory field not found",
                )
            )

    # 3. Cross-field validations
    cross_errors = run_cross_field_validations(
        doc_type=doc_type,
        fields=validated_fields,
        rules=rules,
        mrz_viz_mismatches=mrz_viz_mismatches,
    )
    validation_errors.extend(cross_errors)

    # Mark fields impacted by soft cross-field errors as review_required
    for err in cross_errors:
        if err.field in validated_fields:
            f = validated_fields[err.field]
            if err.severity == "SOFT":
                f.review_required = True
                if err.code == ErrorCode.MRZ_VIZ_MISMATCH.value and err.code not in f.flags:
                    f.flags.append(err.code)
            elif err.severity == "HARD":
                f.valid = False
                f.review_required = True

    # 4. Determine overall status
    status, review_required = determine_document_status(
        fields=validated_fields,
        validation_errors=validation_errors,
        mandatory_fields=mandatory,
    )

    REVIEW_REQUIRED_TOTAL.labels(document_type=doc_type, status=status).inc()

    val_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    telemetry.validation_ms = val_ms
    telemetry.total_latency_ms = round(
        (time.perf_counter() - total_started_at) * 1000.0 if total_started_at is not None else val_ms,
        2,
    )

    return ExtractionResponse(
        request_id=request_id,
        schema_version=schema_version,
        status=status,
        review_required=review_required,
        document_type=doc_type,
        quality=quality_info,
        fields=validated_fields,
        validation_errors=validation_errors,
        model_versions=model_versions,
        telemetry=telemetry,
        raw_ocr_text=raw_ocr_text,
    )
