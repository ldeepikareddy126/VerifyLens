"""Stage 4 Hybrid Entity Resolution orchestrator (FR-ENT-01 to FR-ENT-14)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from app.core.errors import ErrorCode
from app.core.metrics import OCR_CORRECTIONS_TOTAL
from app.entities.address_parser import parse_address
from app.entities.anchors import find_anchor_value
from app.entities.classifier import classify_document
from app.entities.date_parser import parse_date
from app.entities.gender_normalizer import normalize_gender
from app.entities.mrz_parser import cross_check_mrz_viz, detect_mrz_lines, parse_mrz
from app.entities.name_cleaner import clean_name
from app.entities.ner_wrapper import NerWrapper
from app.entities.ocr_correction import checksum_guided_correction, positional_correction
from app.entities.precedence import resolve_precedence
from app.entities.provenance import FieldCandidate, union_bbox
from app.entities.regex_extractor import RegexExtractor
from app.ocr.interface import OcrLine, OcrResult, OcrToken
from app.rules.loader import RulesConfig
from app.validate.checksums import verhoeff_valid

_NER_LABEL_TO_FIELD: dict[str, str] = {
    "PERSON_NAME": "full_name",
    "FATHER_SPOUSE_NAME": "father_or_spouse_name",
    "ADDRESS": "address_full",
    "ISSUING_AUTHORITY": "issuing_authority",
    "PLACE_OF_BIRTH": "place_of_birth",
}


def _tokens_for_entity_span(line: OcrLine, start_char: int, end_char: int) -> list[OcrToken]:
    """Map a spaCy character span back to the OCR tokens that supplied its text."""
    if start_char < 0 or end_char <= start_char or end_char > len(line.text):
        return []
    selected: list[OcrToken] = []
    cursor = 0
    for token in line.tokens:
        token_text = token.text.strip()
        token_start = line.text.find(token_text, cursor)
        if token_start < 0:
            continue
        token_end = token_start + len(token_text)
        if token_start < end_char and start_char < token_end:
            selected.append(token)
        cursor = token_end
    return selected


@dataclass
class EntityResolutionResult:
    """Output of Stage 4 entity resolution."""

    document_type: str
    classification_confidence: float
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    mrz_viz_mismatches: list[str] = field(default_factory=list)
    ambiguous_fields: set[str] = field(default_factory=set)
    ner_regex_ms: float = 0.0


def run_entity_resolution(
    ocr_results: list[OcrResult],
    rules: RulesConfig,
    ner_wrapper: NerWrapper | None = None,
    document_hint: str | None = None,
) -> EntityResolutionResult:
    """Classify document and extract all structured fields with provenance."""
    t0 = time.perf_counter()
    all_lines: list[OcrLine] = [ln for res in ocr_results for ln in res.lines]

    doc_type, cls_conf = classify_document(
        ocr_lines=all_lines,
        doc_configs=rules.document_types,
        document_hint=document_hint,
    )
    doc_cfg = rules.document_types[doc_type]
    regex_ext = RegexExtractor()

    candidates: dict[str, FieldCandidate] = {}
    ambiguous_fields: set[str] = set()
    mrz_viz_mismatches: list[str] = []

    # 1. Document number (anchor + regex + positional/checksum correction)
    num_match = regex_ext.extract_document_number(all_lines, doc_type)
    if num_match is None and "document_number" in doc_cfg.anchors:
        anc = find_anchor_value(all_lines, doc_cfg.anchors["document_number"])
        if anc:
            num_val, corr_count, flags = positional_correction(anc.value_text, doc_type)
            num_cand = FieldCandidate(
                field_name="document_number",
                value=num_val,
                source="ANCHOR_REGEX",
                bbox=anc.bbox,
                ocr_confidences=[t.confidence for t in anc.tokens],
                corrections_applied=corr_count,
                flags=flags,
                page=anc.page,
            )
            candidates["document_number"] = num_cand
    elif num_match is not None:
        num_val, corr_count, flags = positional_correction(num_match.value, doc_type)
        if doc_type == "AADHAAR" and not num_val.startswith("XXXX"):
            c_val, was_corr, c_flag = checksum_guided_correction(num_val, verhoeff_valid)
            if was_corr:
                num_val = c_val
                corr_count += 1
                if c_flag and c_flag not in flags:
                    flags.append(c_flag)
            elif c_flag == ErrorCode.AMBIGUOUS_CORRECTION.value:
                ambiguous_fields.add("document_number")

        if corr_count > 0:
            OCR_CORRECTIONS_TOTAL.labels(document_type=doc_type, field_name="document_number").inc()

        candidates["document_number"] = FieldCandidate(
            field_name="document_number",
            value=num_val,
            source="ANCHOR_REGEX",
            bbox=num_match.bbox,
            ocr_confidences=[t.confidence for t in num_match.tokens],
            corrections_applied=corr_count,
            flags=flags,
            page=num_match.page,
        )

    # 2. Anchor-based extraction for dates, gender, names, authority, place
    for field_name, anchor_labels in doc_cfg.anchors.items():
        if field_name in ("document_number", "address_full", "pincode"):
            continue
        anc = find_anchor_value(all_lines, anchor_labels)
        if anc is None:
            continue

        if field_name in ("date_of_birth", "issue_date", "expiry_date"):
            dm = regex_ext.extract_date(anc.value_text, anc.tokens, page=anc.page)
            raw_date = dm.value if dm else anc.value_text
            parsed = parse_date(raw_date)
            if parsed:
                candidates[field_name] = FieldCandidate(
                    field_name=field_name,
                    value=parsed.iso_date,
                    source="ANCHOR_REGEX",
                    bbox=anc.bbox,
                    ocr_confidences=[t.confidence for t in anc.tokens],
                    page=anc.page,
                    precision=parsed.precision,
                )
        elif field_name == "gender":
            norm_g = normalize_gender(anc.value_text)
            candidates[field_name] = FieldCandidate(
                field_name=field_name,
                value=norm_g,
                source="ANCHOR_REGEX",
                bbox=anc.bbox,
                ocr_confidences=[t.confidence for t in anc.tokens],
                page=anc.page,
            )
        elif field_name in ("full_name", "father_or_spouse_name"):
            cleaned = clean_name(anc.value_text)
            if cleaned:
                candidates[field_name] = FieldCandidate(
                    field_name=field_name,
                    value=cleaned,
                    source="ANCHOR_REGEX",
                    bbox=anc.bbox,
                    ocr_confidences=[t.confidence for t in anc.tokens],
                    page=anc.page,
                )
        else:
            candidates[field_name] = FieldCandidate(
                field_name=field_name,
                value=anc.value_text.strip(),
                source="ANCHOR_REGEX",
                bbox=anc.bbox,
                ocr_confidences=[t.confidence for t in anc.tokens],
                page=anc.page,
            )

    # Fallback gender scan across lines if anchor missed
    if "gender" not in candidates and ("gender" in doc_cfg.mandatory_fields or "gender" in doc_cfg.optional_fields):
        for ln in all_lines:
            g = normalize_gender(ln.text)
            if g != "UNSPECIFIED":
                candidates["gender"] = FieldCandidate(
                    field_name="gender",
                    value=g,
                    source="ANCHOR_REGEX",
                    bbox=list(ln.bbox),
                    ocr_confidences=[t.confidence for t in ln.tokens],
                    page=ln.page,
                )
                break

    # 3. Multi-line address & PIN parsing
    addr_anchors = doc_cfg.anchors.get("address_full", [])
    if addr_anchors:
        anc_addr = find_anchor_value(all_lines, addr_anchors)
        if anc_addr is not None:
            addr_res = parse_address(all_lines, anc_addr.line_index, rules)
            if addr_res:
                candidates["address_full"] = FieldCandidate(
                    field_name="address_full",
                    value=addr_res.address_full,
                    source="ANCHOR_REGEX",
                    bbox=addr_res.bbox,
                    ocr_confidences=[t.confidence for t in addr_res.tokens],
                    page=addr_res.page,
                )
                if addr_res.pincode:
                    candidates["pincode"] = FieldCandidate(
                        field_name="pincode",
                        value=addr_res.pincode,
                        source="ANCHOR_REGEX",
                        bbox=addr_res.bbox,
                        ocr_confidences=[t.confidence for t in addr_res.tokens],
                        page=addr_res.page,
                    )
                if addr_res.state_or_region:
                    candidates["state_or_region"] = FieldCandidate(
                        field_name="state_or_region",
                        value=addr_res.state_or_region,
                        source="ANCHOR_REGEX",
                        bbox=addr_res.bbox,
                        ocr_confidences=[t.confidence for t in addr_res.tokens],
                        page=addr_res.page,
                    )

    if "pincode" not in candidates:
        pin_match = regex_ext.extract_pincode(all_lines)
        if pin_match:
            candidates["pincode"] = FieldCandidate(
                field_name="pincode",
                value=pin_match.value,
                source="ANCHOR_REGEX",
                bbox=pin_match.bbox,
                ocr_confidences=[t.confidence for t in pin_match.tokens],
                page=pin_match.page,
            )

    # 4. Run custom spaCy NER on candidate lines (FR-ENT-04, FR-ENT-05)
    if ner_wrapper is not None and ner_wrapper.is_loaded():
        candidate_lines = all_lines[:20]
        ner_entities = ner_wrapper.extract([line.text for line in candidate_lines])
        for ent in ner_entities:
            target_field = _NER_LABEL_TO_FIELD.get(ent.label)
            if not target_field or not 0 <= ent.line_index < len(candidate_lines):
                continue
            line = candidate_lines[ent.line_index]
            source_tokens = _tokens_for_entity_span(line, ent.start_char, ent.end_char)
            val = clean_name(ent.text) if target_field in ("full_name", "father_or_spouse_name") else ent.text
            ner_cand = FieldCandidate(
                field_name=target_field,
                value=val,
                source="NER",
                bbox=union_bbox(source_tokens) if source_tokens else line.bbox,
                ocr_confidences=([token.confidence for token in source_tokens] if source_tokens else [line.confidence]),
                page=line.page,
            )
            resolved = resolve_precedence(target_field, candidates.get(target_field), ner_cand)
            if resolved is not None:
                candidates[target_field] = resolved

    # 5. MRZ parsing and visual-zone cross-check (FR-ENT-13)
    if doc_cfg.has_mrz:
        mrz_lines, mrz_tokens, mrz_bbox, mrz_page = detect_mrz_lines(all_lines)
        if mrz_lines:
            mrz_res = parse_mrz(mrz_lines, tokens=mrz_tokens, bbox=mrz_bbox, page=mrz_page)
            if mrz_res:
                mrz_confs = [t.confidence for t in mrz_tokens]
                candidates["mrz_raw"] = FieldCandidate(
                    field_name="mrz_raw",
                    value=mrz_res.mrz_raw,
                    source="MRZ",
                    bbox=mrz_bbox,
                    ocr_confidences=mrz_confs,
                    page=mrz_page,
                )
                if "nationality" not in candidates and mrz_res.nationality:
                    candidates["nationality"] = FieldCandidate(
                        field_name="nationality",
                        value=mrz_res.nationality,
                        source="MRZ",
                        bbox=mrz_bbox,
                        ocr_confidences=mrz_confs,
                        page=mrz_page,
                    )
                viz_snapshot: dict[str, str] = {
                    k: candidates[k].value
                    for k in ("document_number", "date_of_birth", "expiry_date", "full_name")
                    if k in candidates
                }
                mrz_viz_mismatches = cross_check_mrz_viz(mrz_res, viz_snapshot)

    raw_fields: dict[str, dict[str, Any]] = {}
    for fname, cand in candidates.items():
        raw_fields[fname] = {
            "value": cand.value,
            "source": cand.source,
            "bbox": cand.bbox,
            "ocr_confidences": cand.ocr_confidences,
            "ner_confidence": cand.ner_confidence,
            "corrections_applied": cand.corrections_applied,
            "flags": cand.flags,
            "page": cand.page,
            "precision": cand.precision,
        }

    ner_regex_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return EntityResolutionResult(
        document_type=doc_type,
        classification_confidence=cls_conf,
        fields=raw_fields,
        mrz_viz_mismatches=mrz_viz_mismatches,
        ambiguous_fields=ambiguous_fields,
        ner_regex_ms=ner_regex_ms,
    )
