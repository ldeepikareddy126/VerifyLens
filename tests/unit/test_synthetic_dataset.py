"""Reproducible, leak-free specimen dataset generation (DAT-05)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.validate.checksums import (
    is_valid_aadhaar_format,
    is_valid_pan_format,
    is_valid_passport_format,
    verhoeff_valid,
)
from training.augmentation import apply_degradation_with_metadata
from training.data_generator import generate_identity, render_synthetic_document
from training.dataset import build_dataset


def test_dat_05_splits_are_disjoint_and_manifest_hashes_match(tmp_path: Path) -> None:
    root = tmp_path / "first"
    committed_manifest = tmp_path / "committed" / "manifest.json"
    manifest = build_dataset(
        root,
        identities_per_split=1,
        seed=17,
        severities=("clean", "moderate"),
        manifest_output=committed_manifest,
    )
    split_names = ("train", "dev", "test", "adversarial")

    identities = {
        split: {sample["identity_id"] for sample in manifest["samples"] if sample["split"] == split}
        for split in split_names
    }
    templates = {
        split: {sample["template_id"] for sample in manifest["samples"] if sample["split"] == split}
        for split in split_names
    }
    for index, split in enumerate(split_names):
        for other in split_names[index + 1 :]:
            assert identities[split].isdisjoint(identities[other])
            assert templates[split].isdisjoint(templates[other])

    assert len({sample["document_type"] for sample in manifest["samples"]}) == 5
    for sample in manifest["samples"]:
        image_path = root / sample["image_path"]
        truth_path = root / sample["ground_truth_path"]
        assert hashlib.sha256(image_path.read_bytes()).hexdigest() == sample["image_sha256"]
        assert hashlib.sha256(truth_path.read_bytes()).hexdigest() == sample["ground_truth_sha256"]
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        assert truth["specimen"] is True
        assert truth["bounding_boxes"]
        assert truth["degradation"]["severity"] == sample["severity"]
        with Image.open(image_path) as rendered:
            width, height = rendered.size
        assert all(
            0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height for box in truth["bounding_boxes"].values()
        )
        if sample["split"] == "adversarial":
            assert truth["mutation"]
            assert truth["valid_expected"] is False
        else:
            assert truth["valid_expected"] is True

    manifest_path = root / "manifest.json"
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert written["dataset_sha256"] == manifest["dataset_sha256"]
    assert committed_manifest.read_bytes() == manifest_path.read_bytes()


def test_dat_05_generation_is_byte_reproducible(tmp_path: Path) -> None:
    first = build_dataset(tmp_path / "first", identities_per_split=1, seed=23, severities=("clean",))
    second = build_dataset(tmp_path / "second", identities_per_split=1, seed=23, severities=("clean",))

    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert [sample["image_sha256"] for sample in first["samples"]] == [
        sample["image_sha256"] for sample in second["samples"]
    ]


def test_dat_05_adversarial_split_contains_invalid_document_identifiers(tmp_path: Path) -> None:
    manifest = build_dataset(tmp_path / "data", identities_per_split=1, seed=29, severities=("clean",))
    adversarial = [sample for sample in manifest["samples"] if sample["split"] == "adversarial"]

    for sample in adversarial:
        truth_path = tmp_path / "data" / sample["ground_truth_path"]
        fields = json.loads(truth_path.read_text(encoding="utf-8"))
        number = fields["document_number"].replace(" ", "")
        if sample["document_type"] == "AADHAAR":
            assert is_valid_aadhaar_format(number) == (True, False)
            assert not verhoeff_valid(number)
        elif sample["document_type"] == "PAN":
            assert not is_valid_pan_format(number)
        elif sample["document_type"] == "PASSPORT":
            assert not is_valid_passport_format(number)


def test_dat_05_seeded_degradation_replays_and_records_transform_parameters() -> None:
    source = np.full((120, 200, 3), 220, dtype=np.uint8)
    first, first_metadata = apply_degradation_with_metadata(source, severity="moderate", seed=31)
    second, second_metadata = apply_degradation_with_metadata(source, severity="moderate", seed=31)

    assert np.array_equal(first, second)
    assert first_metadata == second_metadata
    assert first_metadata["rotation_degrees"] != 0
    assert first_metadata["perspective_offsets"]
    assert len(first_metadata["spatial_transform"]) == 3


def test_dat_05_generated_identifiers_have_valid_check_digits() -> None:
    identity = generate_identity(seed=41)
    assert is_valid_aadhaar_format(identity["aadhaar"]) == (True, False)
    assert verhoeff_valid(identity["aadhaar"])
    assert is_valid_pan_format(identity["pan"])
    assert is_valid_passport_format(identity["passport"])


def test_dat_05_templates_vary_wording_and_record_ocr_ground_truth() -> None:
    _, first = render_synthetic_document("AADHAAR", seed=53, template_id=0)
    _, second = render_synthetic_document("AADHAAR", seed=53, template_id=1)
    _, held_out = render_synthetic_document("AADHAAR", seed=53, template_id=4)

    assert first["field_labels"]["date_of_birth"] != second["field_labels"]["date_of_birth"]
    assert second["field_labels"]["date_of_birth"] != held_out["field_labels"]["date_of_birth"]
    assert "जन्म" in first["field_labels"]["date_of_birth"]
    assert "SPECIMEN" in first["ocr_ground_truth_text"]
    assert first["document_number"] in first["ocr_ground_truth_text"].replace(" ", "")
