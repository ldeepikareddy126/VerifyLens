"""Pydantic v2 schema models — single source of truth (FR-VAL-01, DAT-01, Section 8.2)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DocumentTypeLiteral = Literal["PAN", "AADHAAR", "PASSPORT", "DRIVING_LICENSE", "VOTER_ID"]
DocumentStatusLiteral = Literal["VERIFIED", "REVIEW_REQUIRED", "REJECTED"]
ExtractionSourceLiteral = Literal["ANCHOR_REGEX", "NER", "MRZ"]
SeverityLiteral = Literal["HARD", "SOFT"]
QualityVerdictLiteral = Literal["PASS", "WARN", "REJECT"]
DatePrecisionLiteral = Literal["DAY", "YEAR"]


class ExtractedField(BaseModel):
    """Structured extracted field with provenance, confidence, and bbox (Section 7.1)."""

    model_config = ConfigDict(strict=True, extra="forbid", protected_namespaces=())

    value: str | None
    confidence: float = Field(ge=0.0, le=1.0)
    valid: bool
    review_required: bool
    source: ExtractionSourceLiteral
    flags: list[str] = Field(default_factory=list)
    bbox: list[int] = Field(min_length=4, max_length=4)
    page: int = Field(default=0, ge=0)
    precision: DatePrecisionLiteral | None = None


class ValidationErrorItem(BaseModel):
    """Deterministic validation failure record (never contains offending value)."""

    model_config = ConfigDict(strict=True, extra="forbid", protected_namespaces=())

    field: str
    code: str
    severity: SeverityLiteral
    message: str


class QualityInfo(BaseModel):
    """Quality gate summary attached to extraction response."""

    model_config = ConfigDict(strict=True, extra="forbid", protected_namespaces=())

    verdict: QualityVerdictLiteral
    sharpness: float
    glare_ratio: float | None = None
    contrast_stddev: float | None = None
    document_coverage: float | None = None
    warnings: list[str] = Field(default_factory=list)


class TelemetryInfo(BaseModel):
    """Per-stage latency telemetry (Section 8.2, 9.1)."""

    model_config = ConfigDict(strict=True, extra="forbid", protected_namespaces=())

    profile: str
    ingestion_ms: float = 0.0
    preprocessing_ms: float = 0.0
    ocr_ms: float = 0.0
    ner_regex_ms: float = 0.0
    validation_ms: float = 0.0
    total_latency_ms: float = 0.0


class ExtractionResponse(BaseModel):
    """Complete schema-validated JSON response (Section 8.2)."""

    model_config = ConfigDict(strict=True, extra="forbid", protected_namespaces=())

    request_id: str
    schema_version: str = "1.0"
    status: DocumentStatusLiteral
    review_required: bool
    document_type: str
    quality: QualityInfo
    fields: dict[str, ExtractedField]
    validation_errors: list[ValidationErrorItem] = Field(default_factory=list)
    model_versions: dict[str, str] = Field(default_factory=dict)
    telemetry: TelemetryInfo
    raw_ocr_text: str | None = None


# Per-document-type typed field models (FR-VAL-01, DAT-01, Section 7.2)
class BaseDocumentFields(BaseModel):
    """Base fields common to all supported Indian identity documents."""

    model_config = ConfigDict(extra="forbid")

    document_number: ExtractedField | None = None
    full_name: ExtractedField | None = None
    father_or_spouse_name: ExtractedField | None = None
    date_of_birth: ExtractedField | None = None
    gender: ExtractedField | None = None
    issue_date: ExtractedField | None = None
    expiry_date: ExtractedField | None = None
    address_full: ExtractedField | None = None
    pincode: ExtractedField | None = None
    state_or_region: ExtractedField | None = None
    nationality: ExtractedField | None = None
    mrz_raw: ExtractedField | None = None
    place_of_birth: ExtractedField | None = None
    issuing_authority: ExtractedField | None = None


class PanDocumentModel(BaseDocumentFields):
    """PAN Card schema (5 core fields)."""


class AadhaarDocumentModel(BaseDocumentFields):
    """Aadhaar Card schema (front, back, masked)."""


class PassportDocumentModel(BaseDocumentFields):
    """Indian Passport schema (up to 15 fields)."""


class DrivingLicenseDocumentModel(BaseDocumentFields):
    """Indian Driving Licence schema."""


class VoterIdDocumentModel(BaseDocumentFields):
    """Indian Voter ID (EPIC) schema."""


DOCUMENT_MODELS: dict[str, type[BaseDocumentFields]] = {
    "PAN": PanDocumentModel,
    "AADHAAR": AadhaarDocumentModel,
    "PASSPORT": PassportDocumentModel,
    "DRIVING_LICENSE": DrivingLicenseDocumentModel,
    "VOTER_ID": VoterIdDocumentModel,
}


def get_schema_definition(doc_type: str, rules: Any) -> dict[str, Any]:
    """Generate /api/v1/schema/{document_type} payload directly from Pydantic & rules (DAT-01)."""
    model_cls = DOCUMENT_MODELS[doc_type]
    doc_cfg = rules.document_types[doc_type]
    json_schema = model_cls.model_json_schema()
    return {
        "document_type": doc_type,
        "display_name": doc_cfg.display_name,
        "mandatory_fields": doc_cfg.mandatory_fields,
        "mandatory_back_fields": doc_cfg.mandatory_back_fields,
        "optional_fields": doc_cfg.optional_fields,
        "document_number_regex": doc_cfg.document_number_regex,
        "checksum": doc_cfg.checksum,
        "json_schema": json_schema,
    }
