"""Precedence resolution between anchor+regex and spaCy NER candidates (FR-ENT-05)."""

from __future__ import annotations

from app.entities.provenance import FieldCandidate

_STRUCTURED_FIELDS: frozenset[str] = frozenset(
    {"document_number", "date_of_birth", "issue_date", "expiry_date", "pincode", "nationality", "mrz_raw"}
)
_FREE_TEXT_FIELDS: frozenset[str] = frozenset(
    {"full_name", "father_or_spouse_name", "address_full", "issuing_authority", "place_of_birth"}
)


def resolve_precedence(
    field_name: str,
    anchor_regex_cand: FieldCandidate | None,
    ner_cand: FieldCandidate | None,
    anchor_valid: bool = True,
    ner_valid: bool = True,
) -> FieldCandidate | None:
    """Apply FR-ENT-05 precedence rules:

    - Structured identifiers and dates: anchor+regex wins over NER.
    - Names and addresses: NER wins over anchor+regex.
    - If both disagree: prefer candidate that passes validation, then higher confidence.
    """
    if anchor_regex_cand is None:
        return ner_cand
    if ner_cand is None:
        return anchor_regex_cand

    if anchor_regex_cand.value.strip().upper() == ner_cand.value.strip().upper():
        return anchor_regex_cand if field_name in _STRUCTURED_FIELDS else ner_cand

    if anchor_valid and not ner_valid:
        return anchor_regex_cand
    if ner_valid and not anchor_valid:
        return ner_cand

    if field_name in _STRUCTURED_FIELDS:
        return anchor_regex_cand
    if field_name in _FREE_TEXT_FIELDS:
        return ner_cand

    a_conf = sum(anchor_regex_cand.ocr_confidences) / max(1, len(anchor_regex_cand.ocr_confidences))
    n_conf = (
        ner_cand.ner_confidence
        if ner_cand.ner_confidence is not None
        else sum(ner_cand.ocr_confidences) / max(1, len(ner_cand.ocr_confidences))
    )
    return anchor_regex_cand if a_conf >= n_conf else ner_cand
