"""Reproducible, leak-resistant synthetic document dataset generation (DAT-05)."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import PIL
from PIL import features

from training.augmentation import apply_degradation_with_metadata
from training.data_generator import FONT_DIR, generate_identity, render_synthetic_document

DatasetSeverity = Literal["clean", "mild", "moderate", "severe"]
DOCUMENT_TYPES = ("PAN", "AADHAAR", "PASSPORT", "DRIVING_LICENSE", "VOTER_ID")
SPLIT_TEMPLATES = {
    "train": (0, 1, 2),
    "dev": (3,),
    "test": (4,),
    "adversarial": (5,),
}
SEVERITIES: tuple[DatasetSeverity, ...] = ("clean", "mild", "moderate", "severe")
FORMAT_VERSION = 1


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _mutate_identity(identity: dict[str, Any], doc_type: str) -> tuple[dict[str, Any], str]:
    mutated = identity.copy()
    if doc_type == "AADHAAR":
        digit = str((int(mutated["aadhaar"][-1]) + 1) % 10)
        mutated["aadhaar"] = mutated["aadhaar"][:-1] + digit
        mutation = "invalid_verhoeff_check_digit"
    elif doc_type == "PAN":
        mutated["pan"] = mutated["pan"][:3] + "Z" + mutated["pan"][4:]
        mutation = "invalid_pan_holder_type"
    elif doc_type == "PASSPORT":
        mutated["passport"] = "Q" + mutated["passport"][1:]
        mutation = "invalid_passport_prefix"
    elif doc_type == "DRIVING_LICENSE":
        issue_date = date.fromisoformat(mutated["issue_date"])
        mutated["expiry_date"] = (issue_date - timedelta(days=1)).isoformat()
        mutated["expiry_dmy"] = (issue_date - timedelta(days=1)).strftime("%d/%m/%Y")
        mutation = "expiry_before_issue"
    else:
        mutated["voter_id"] = "1" + mutated["voter_id"][1:]
        mutation = "invalid_voter_id_prefix"
    return mutated, mutation


def _transform_boxes(
    boxes: dict[str, list[int]],
    matrix: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> dict[str, list[int]]:
    transform = np.asarray(matrix, dtype=np.float64)
    transformed: dict[str, list[int]] = {}
    for field, box in boxes.items():
        corners = np.asarray(
            [[box[0], box[1], 1], [box[2], box[1], 1], [box[2], box[3], 1], [box[0], box[3], 1]],
            dtype=np.float64,
        )
        points = (transform @ corners.T).T
        points = points[:, :2] / points[:, 2:3]
        transformed[field] = [
            max(0, min(width, int(np.floor(points[:, 0].min())))),
            max(0, min(height, int(np.floor(points[:, 1].min())))),
            max(0, min(width, int(np.ceil(points[:, 0].max())))),
            max(0, min(height, int(np.ceil(points[:, 1].max())))),
        ]
    return transformed


def build_dataset(
    output_dir: Path,
    identities_per_split: int = 20,
    seed: int = 42,
    severities: tuple[DatasetSeverity, ...] = SEVERITIES,
    manifest_output: Path | None = None,
) -> dict[str, Any]:
    """Write generated images, per-image labels, and a content-addressed manifest."""
    if identities_per_split < 1:
        raise ValueError("identities_per_split must be at least 1")
    if not severities or any(severity not in SEVERITIES for severity in severities):
        raise ValueError(f"severities must be a non-empty subset of {SEVERITIES}")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Dataset output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict[str, Any]] = []
    for split_index, (split, template_ids) in enumerate(SPLIT_TEMPLATES.items()):
        for identity_index in range(identities_per_split):
            identity_seed = seed + split_index * 1_000_000 + identity_index
            identity = generate_identity(identity_seed)
            identity_id = _sha256(f"{seed}:{split}:{identity_index}".encode())[:20]
            for doc_index, doc_type in enumerate(DOCUMENT_TYPES):
                template_id = template_ids[identity_index % len(template_ids)]
                sample_identity = identity
                mutation: str | None = None
                if split == "adversarial":
                    sample_identity, mutation = _mutate_identity(identity, doc_type)

                clean_image, clean_truth = render_synthetic_document(
                    doc_type,
                    identity=sample_identity,
                    seed=identity_seed + doc_index,
                    template_id=template_id,
                )
                clean_truth.update(
                    {
                        "identity_id": identity_id,
                        "split": split,
                        "seed": identity_seed + doc_index,
                        "mutation": mutation,
                        "valid_expected": split != "adversarial",
                    }
                )
                for severity_index, severity in enumerate(severities):
                    degradation: dict[str, Any]
                    if severity == "clean":
                        image = clean_image
                        truth = clean_truth.copy()
                        degradation = {
                            "severity": "clean",
                            "spatial_transform": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        }
                    else:
                        degradation_seed = identity_seed + doc_index * 10_000 + severity_index
                        image, degradation = apply_degradation_with_metadata(
                            clean_image,
                            severity=severity,
                            seed=degradation_seed,
                        )
                        truth = clean_truth.copy()
                        height, width = image.shape[:2]
                        truth["bounding_boxes"] = _transform_boxes(
                            clean_truth["bounding_boxes"],
                            degradation["spatial_transform"],
                            width,
                            height,
                        )
                    truth["degradation"] = degradation
                    sample_id = f"{identity_id}-{doc_type.lower()}-{severity}"
                    relative_image = Path(split) / doc_type.lower() / f"{sample_id}.png"
                    relative_truth = Path(split) / doc_type.lower() / f"{sample_id}.json"
                    image_path = output_dir / relative_image
                    truth_path = output_dir / relative_truth
                    image_path.parent.mkdir(parents=True, exist_ok=True)

                    from PIL import Image

                    Image.fromarray(image[:, :, ::-1]).save(image_path, format="PNG", optimize=False)
                    truth_bytes = _canonical_json(truth) + b"\n"
                    truth_path.write_bytes(truth_bytes)
                    image_bytes = image_path.read_bytes()
                    samples.append(
                        {
                            "sample_id": sample_id,
                            "identity_id": identity_id,
                            "template_id": clean_truth["template_id"],
                            "split": split,
                            "document_type": doc_type,
                            "severity": severity,
                            "capture_source": "synthetic",
                            "language": "en+hi" if doc_type in {"AADHAAR", "VOTER_ID"} else "en",
                            "mutation": mutation,
                            "image_path": relative_image.as_posix(),
                            "image_sha256": _sha256(image_bytes),
                            "ground_truth_path": relative_truth.as_posix(),
                            "ground_truth_sha256": _sha256(truth_bytes),
                        }
                    )

    payload = {
        "format_version": FORMAT_VERSION,
        "seed": seed,
        "identities_per_split": identities_per_split,
        "severities": list(severities),
        "document_types": list(DOCUMENT_TYPES),
        "templates_per_document_type": 6,
        "font_asset_sha256": {
            font_name: _sha256((FONT_DIR / font_name).read_bytes())
            for font_name in ("NotoSansDevanagari.ttf", "OCR-B.ttf")
        },
        "renderer_versions": {
            "faker": version("Faker"),
            "pillow": PIL.__version__,
            "opencv": cv2.__version__,
            "pillow_raqm": features.check_feature("raqm"),
        },
        "sample_counts_by_split": {
            split: sum(sample["split"] == split for sample in samples) for split in SPLIT_TEMPLATES
        },
        "split_templates": {
            split: [f"{doc_type}-T{template_id:02d}" for doc_type in DOCUMENT_TYPES for template_id in template_ids]
            for split, template_ids in SPLIT_TEMPLATES.items()
        },
        "samples": samples,
    }
    manifest = {**payload, "dataset_sha256": _sha256(_canonical_json(payload))}
    manifest_bytes = _canonical_json(manifest) + b"\n"
    (output_dir / "manifest.json").write_bytes(manifest_bytes)
    if manifest_output is not None:
        manifest_output = Path(manifest_output)
        manifest_output.parent.mkdir(parents=True, exist_ok=True)
        manifest_output.write_bytes(manifest_bytes)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a reproducible synthetic VerifyLens specimen dataset.")
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--identities-per-split", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--severities", nargs="+", choices=SEVERITIES, default=list(SEVERITIES))
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    manifest = build_dataset(
        args.output,
        identities_per_split=args.identities_per_split,
        seed=args.seed,
        severities=tuple(args.severities),
        manifest_output=args.manifest_output,
    )
    print(f"Generated {len(manifest['samples'])} specimens; dataset SHA-256: {manifest['dataset_sha256']}")


if __name__ == "__main__":
    main()
