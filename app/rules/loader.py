"""YAML rules and versioned reference data loader (DAT-05, FR-ENT-03, FR-ENT-09)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

RuleSeverity = Literal["HARD", "SOFT"]


class DocumentTypeConfig(BaseModel):
    """Configuration for a single supported identity document type."""

    display_name: str
    keywords: list[str]
    mandatory_fields: list[str]
    mandatory_back_fields: list[str] = Field(default_factory=list)
    optional_fields: list[str] = Field(default_factory=list)
    document_number_regex: str
    masked_format_regex: str | None = None
    older_formats: list[str] = Field(default_factory=list)
    checksum: str = "none"
    has_mrz: bool = False
    mrz_format: str | None = None
    min_age: int | None = None
    binarize: bool = False
    ocr_langs: list[str] = Field(default_factory=lambda: ["en"])
    anchors: dict[str, list[str]] = Field(default_factory=dict)

    _compiled_number_regex: re.Pattern[str] | None = None
    _compiled_masked_regex: re.Pattern[str] | None = None
    _compiled_older_regexes: list[re.Pattern[str]] = []

    def model_post_init(self, __context: Any) -> None:
        self._compiled_number_regex = re.compile(self.document_number_regex)
        if self.masked_format_regex:
            self._compiled_masked_regex = re.compile(self.masked_format_regex)
        self._compiled_older_regexes = [re.compile(p) for p in self.older_formats]

    @property
    def compiled_number_regex(self) -> re.Pattern[str]:
        assert self._compiled_number_regex is not None
        return self._compiled_number_regex

    @property
    def compiled_masked_regex(self) -> re.Pattern[str] | None:
        return self._compiled_masked_regex

    @property
    def compiled_older_regexes(self) -> list[re.Pattern[str]]:
        return self._compiled_older_regexes


class RulesConfig(BaseModel):
    """Complete loaded rules, thresholds, and reference lookup tables."""

    version: str
    document_types: dict[str, DocumentTypeConfig]
    quality_limits: dict[str, Any]
    quality_thresholds: dict[str, Any]
    preprocessing_defaults: dict[str, Any]
    preprocessing_per_doc: dict[str, Any]
    default_confidence_threshold: float
    field_confidence_thresholds: dict[str, float]
    rule_severities: dict[str, RuleSeverity]
    cross_field_config: dict[str, Any]
    ocr_confusions: dict[str, Any]
    pin_state_mapping: dict[str, list[str]]
    valid_states: set[str]
    state_aliases: dict[str, str]
    passport_offices: set[str]
    dl_state_codes: dict[str, str]
    reference_checksums: dict[str, str] = Field(default_factory=dict)

    def get_confidence_threshold(self, field_name: str) -> float:
        return self.field_confidence_thresholds.get(field_name, self.default_confidence_threshold)

    def get_severity(self, code: str, default: RuleSeverity = "HARD") -> RuleSeverity:
        return self.rule_severities.get(code, default)

    def get_preprocessing_config(self, doc_type: str | None = None) -> dict[str, Any]:
        merged = {k: dict(v) for k, v in self.preprocessing_defaults.items()}
        if doc_type and doc_type in self.preprocessing_per_doc:
            for step, overrides in self.preprocessing_per_doc[doc_type].items():
                if step in merged and isinstance(overrides, dict):
                    merged[step].update(overrides)
        return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _load_json_with_checksum(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), digest


def load_rules(rules_dir: str | Path = "app/rules") -> RulesConfig:
    """Load and validate all YAML rule files and JSON reference tables."""
    base = Path(rules_dir)
    doc_yaml = _load_yaml(base / "document_types.yaml")
    quality_yaml = _load_yaml(base / "quality_thresholds.yaml")
    pre_yaml = _load_yaml(base / "preprocessing.yaml")
    val_yaml = _load_yaml(base / "validation_rules.yaml")
    conf_yaml = _load_yaml(base / "ocr_confusions.yaml")

    data_dir = base / "data"
    pin_data, pin_sha = _load_json_with_checksum(data_dir / "pin_state_mapping.json")
    states_data, states_sha = _load_json_with_checksum(data_dir / "states.json")
    auth_data, auth_sha = _load_json_with_checksum(data_dir / "authorities.json")
    dl_data, dl_sha = _load_json_with_checksum(data_dir / "dl_state_codes.json")

    doc_types = {k: DocumentTypeConfig(**v) for k, v in doc_yaml.get("document_types", {}).items()}

    all_states = set(states_data.get("states", [])) | set(states_data.get("union_territories", []))

    return RulesConfig(
        version=str(doc_yaml.get("version", "2026.11")),
        document_types=doc_types,
        quality_limits=quality_yaml.get("limits", {}),
        quality_thresholds=quality_yaml.get("thresholds", {}),
        preprocessing_defaults=pre_yaml.get("defaults", {}),
        preprocessing_per_doc=pre_yaml.get("per_document_type", {}),
        default_confidence_threshold=float(val_yaml.get("default_confidence_threshold", 0.85)),
        field_confidence_thresholds=val_yaml.get("field_confidence_thresholds", {}),
        rule_severities=val_yaml.get("rule_severities", {}),
        cross_field_config=val_yaml.get("cross_field", {}),
        ocr_confusions=conf_yaml,
        pin_state_mapping=pin_data.get("prefixes", {}),
        valid_states=all_states,
        state_aliases=states_data.get("aliases", {}),
        passport_offices=set(auth_data.get("passport_offices", [])),
        dl_state_codes=dl_data.get("codes", {}),
        reference_checksums={
            "pin_state_mapping.json": pin_sha,
            "states.json": states_sha,
            "authorities.json": auth_sha,
            "dl_state_codes.json": dl_sha,
        },
    )
