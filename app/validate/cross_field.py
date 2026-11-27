"""Model-level cross-field validation rules (FR-VAL-02, Section 7.3, 7.4)."""

from __future__ import annotations

from datetime import date

from app.core.errors import ErrorCode
from app.rules.loader import RulesConfig
from app.validate.models import ExtractedField, ValidationErrorItem


def _parse_full_date(field: ExtractedField | None) -> date | None:
    if field is None or not field.value or field.precision == "YEAR":
        return None
    try:
        return date.fromisoformat(field.value)
    except ValueError:
        return None


def _compute_age(dob: date, ref_date: date | None = None) -> int:
    today = ref_date or date.today()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def run_cross_field_validations(
    doc_type: str,
    fields: dict[str, ExtractedField],
    rules: RulesConfig,
    mrz_viz_mismatches: list[str] | None = None,
) -> list[ValidationErrorItem]:
    """Evaluate all cross-field rules from SRS Section 7.4."""
    errors: list[ValidationErrorItem] = []
    today = date.today()

    dob = _parse_full_date(fields.get("date_of_birth"))
    issue_dt = _parse_full_date(fields.get("issue_date"))
    expiry_dt = _parse_full_date(fields.get("expiry_date"))

    # 1. Issue date not in the future (HARD)
    if issue_dt is not None and issue_dt > today:
        errors.append(
            ValidationErrorItem(
                field="issue_date",
                code=ErrorCode.DATE_LOGIC_CONFLICT.value,
                severity=rules.get_severity(ErrorCode.DATE_LOGIC_CONFLICT.value, "HARD"),
                message="Issue date cannot be in the future",
            )
        )

    # 2. DOB before issue date before expiry date (HARD)
    if dob is not None and issue_dt is not None and dob >= issue_dt:
        errors.append(
            ValidationErrorItem(
                field="issue_date",
                code=ErrorCode.DATE_LOGIC_CONFLICT.value,
                severity=rules.get_severity(ErrorCode.DATE_LOGIC_CONFLICT.value, "HARD"),
                message="Issue date must be after date of birth",
            )
        )

    if issue_dt is not None and expiry_dt is not None and expiry_dt <= issue_dt:
        errors.append(
            ValidationErrorItem(
                field="expiry_date",
                code=ErrorCode.DATE_LOGIC_CONFLICT.value,
                severity=rules.get_severity(ErrorCode.DATE_LOGIC_CONFLICT.value, "HARD"),
                message="Expiry date must be after issue date",
            )
        )

    if dob is not None and expiry_dt is not None and expiry_dt <= dob:
        errors.append(
            ValidationErrorItem(
                field="expiry_date",
                code=ErrorCode.DATE_LOGIC_CONFLICT.value,
                severity=rules.get_severity(ErrorCode.DATE_LOGIC_CONFLICT.value, "HARD"),
                message="Expiry date must be after date of birth",
            )
        )

    # 3. Age >= min_age (e.g., 18 for Driving Licence) (HARD)
    doc_cfg = rules.document_types.get(doc_type)
    min_age = doc_cfg.min_age if doc_cfg else None
    if min_age is not None and dob is not None:
        ref = issue_dt or today
        if _compute_age(dob, ref) < min_age:
            errors.append(
                ValidationErrorItem(
                    field="date_of_birth",
                    code=ErrorCode.UNDERAGE.value,
                    severity=rules.get_severity(ErrorCode.UNDERAGE.value, "HARD"),
                    message=f"Applicant is under minimum required age of {min_age}",
                )
            )

    # 4. Passport validity of 10 years or less (SOFT)
    if doc_type == "PASSPORT" and issue_dt is not None and expiry_dt is not None:
        max_years = int(rules.cross_field_config.get("passport_max_validity_years", 10))
        # Allow 10 years + a few days for leap years / issue-date rounding
        if (expiry_dt - issue_dt).days > (max_years * 366 + 31):
            errors.append(
                ValidationErrorItem(
                    field="expiry_date",
                    code=ErrorCode.VALIDITY_PERIOD_UNUSUAL.value,
                    severity=rules.get_severity(ErrorCode.VALIDITY_PERIOD_UNUSUAL.value, "SOFT"),
                    message="Passport validity period exceeds expected 10-year maximum",
                )
            )

    # 5. PIN prefix consistent with extracted state (SOFT)
    pin_field = fields.get("pincode")
    state_field = fields.get("state_or_region")
    if pin_field and pin_field.value and state_field and state_field.value and len(pin_field.value) >= 2:
        prefix2 = pin_field.value[:2]
        expected_states = rules.pin_state_mapping.get(prefix2, [])
        if expected_states:
            canonical = rules.state_aliases.get(state_field.value.upper(), state_field.value)
            if canonical.lower() not in {s.lower() for s in expected_states}:
                errors.append(
                    ValidationErrorItem(
                        field="pincode",
                        code=ErrorCode.PIN_STATE_MISMATCH.value,
                        severity=rules.get_severity(ErrorCode.PIN_STATE_MISMATCH.value, "SOFT"),
                        message="PIN code prefix is inconsistent with extracted state",
                    )
                )

    # 6. PAN 5th char matches surname initial for individual ('P') (SOFT)
    if doc_type == "PAN":
        num_field = fields.get("document_number")
        name_field = fields.get("full_name")
        if (
            num_field
            and num_field.value
            and len(num_field.value) == 10
            and num_field.value[3] == "P"
            and name_field
            and name_field.value
        ):
            parts = [p for p in name_field.value.strip().split() if p]
            if parts:
                surname_initial = parts[-1][0].upper()
                if num_field.value[4].upper() != surname_initial:
                    errors.append(
                        ValidationErrorItem(
                            field="document_number",
                            code=ErrorCode.PAN_SURNAME_MISMATCH.value,
                            severity=rules.get_severity(ErrorCode.PAN_SURNAME_MISMATCH.value, "SOFT"),
                            message="5th PAN character does not match extracted surname initial",
                        )
                    )

    # 7. MRZ vs Visual Zone cross-check (SOFT)
    if mrz_viz_mismatches:
        for mismatch_field in mrz_viz_mismatches:
            errors.append(
                ValidationErrorItem(
                    field=mismatch_field,
                    code=ErrorCode.MRZ_VIZ_MISMATCH.value,
                    severity=rules.get_severity(ErrorCode.MRZ_VIZ_MISMATCH.value, "SOFT"),
                    message=f"MRZ {mismatch_field} differs from printed visual zone",
                )
            )

    return errors
