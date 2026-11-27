"""Document status and review_required determination (FR-VAL-05, FR-VAL-06)."""

from __future__ import annotations

from app.validate.models import (
    DocumentStatusLiteral,
    ExtractedField,
    ValidationErrorItem,
)


def determine_document_status(
    fields: dict[str, ExtractedField],
    validation_errors: list[ValidationErrorItem],
    mandatory_fields: list[str],
) -> tuple[DocumentStatusLiteral, bool]:
    """Compute final document status and review_required flag per FR-VAL-06.

    - REJECTED if any HARD rule fails or any mandatory field is missing/invalid.
    - REVIEW_REQUIRED if any mandatory field is low-confidence or any SOFT rule fails.
    - VERIFIED only if all mandatory fields are present, valid, and above threshold.
    """
    has_hard_error = any(err.severity == "HARD" for err in validation_errors)
    if has_hard_error:
        return "REJECTED", True

    for m_field in mandatory_fields:
        f = fields.get(m_field)
        if f is None or f.value is None or not f.valid:
            return "REJECTED", True

    has_soft_error = any(err.severity == "SOFT" for err in validation_errors)
    any_review_required = any(f.review_required for f in fields.values())

    if has_soft_error or any_review_required:
        return "REVIEW_REQUIRED", True

    return "VERIFIED", False
