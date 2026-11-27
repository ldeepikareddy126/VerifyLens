"""Run a paired OCR and field-extraction evaluation on a frozen dataset split."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.errors import NoTextDetectedError, UnsupportedDocumentError
from app.core.settings import settings
from app.entities.pipeline import run_entity_resolution
from app.ocr.easyocr_engine import EasyOcrEngine
from app.ocr.interface import OcrResult
from app.ocr.pipeline import run_ocr
from app.preprocess.pipeline import run_preprocessing
from app.rules.loader import load_rules
from app.validate.confidence import compute_field_confidence
from eval.metrics import (
    bootstrap_f1_ci,
    bootstrap_paired_difference_ci,
    compute_cer,
    compute_ece,
    compute_field_f1,
    compute_macro_field_f1,
    compute_preprocessing_benefit,
    compute_wer,
)

ROOT = Path(__file__).resolve().parents[1]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dataset_path(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    resolved_path = (resolved_root / relative_path).resolve()
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise ValueError(f"Dataset path escapes its root: {relative_path}")
    return resolved_path


def _load_verified_samples(dataset_root: Path, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = dataset_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = {key: value for key, value in manifest.items() if key != "dataset_sha256"}
    actual_dataset_hash = _sha256(_canonical_json(payload))
    if actual_dataset_hash != manifest.get("dataset_sha256"):
        raise ValueError("Dataset manifest hash does not match its contents")

    samples = [sample for sample in manifest.get("samples", []) if sample.get("split") == split]
    if not samples:
        raise ValueError(f"Dataset split {split!r} contains no samples")
    for sample in samples:
        image_path = _dataset_path(dataset_root, sample["image_path"])
        truth_path = _dataset_path(dataset_root, sample["ground_truth_path"])
        if _sha256(image_path.read_bytes()) != sample["image_sha256"]:
            raise ValueError(f"Image hash mismatch for sample {sample['sample_id']}")
        if _sha256(truth_path.read_bytes()) != sample["ground_truth_sha256"]:
            raise ValueError(f"Ground-truth hash mismatch for sample {sample['sample_id']}")
    return manifest, samples


def _recognized(engine: EasyOcrEngine, image: np.ndarray, transform: Any = None) -> OcrResult | None:
    try:
        return run_ocr(engine=engine, image=image, transform_chain=transform)
    except NoTextDetectedError:
        return None


def _metric_rows(
    samples: list[dict[str, Any]],
    predictions: list[dict[str, str | None]],
    truths: list[dict[str, str | None]],
    raw_cers: list[float],
    processed_cers: list[float],
    dimensions: tuple[str, ...],
) -> list[tuple[str, str, int, float, float, float]]:
    rows: list[tuple[str, str, int, float, float, float]] = []
    for dimension in dimensions:
        groups: dict[str, list[int]] = defaultdict(list)
        for index, sample in enumerate(samples):
            groups[str(sample[dimension])].append(index)
        for group, indexes in sorted(groups.items()):
            group_predictions = [predictions[index] for index in indexes]
            group_truths = [truths[index] for index in indexes]
            rows.append(
                (
                    dimension,
                    group,
                    len(indexes),
                    sum(raw_cers[index] for index in indexes) / len(indexes),
                    sum(processed_cers[index] for index in indexes) / len(indexes),
                    compute_field_f1(group_predictions, group_truths)["f1"],
                )
            )
    return rows


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def evaluate_dataset(
    dataset_root: Path,
    split: str,
    model_cache: Path,
    languages: list[str],
    n_bootstrap: int,
) -> tuple[str, dict[str, Any]]:
    manifest, samples = _load_verified_samples(dataset_root, split)
    if not model_cache.is_dir():
        raise FileNotFoundError(f"Offline EasyOCR model cache directory does not exist: {model_cache}")

    rules = load_rules(ROOT / "app" / "rules")
    engine = EasyOcrEngine()
    engine.load(
        langs=languages,
        use_gpu=settings.OCR_USE_GPU,
        model_storage_directory=str(model_cache.resolve()),
    )
    accelerator = platform.processor() or "CPU"
    if engine.get_profile() == "gpu":
        import torch

        accelerator = torch.cuda.get_device_name(0)

    raw_cers: list[float] = []
    processed_cers: list[float] = []
    raw_wers: list[float] = []
    processed_wers: list[float] = []
    predictions: list[dict[str, str | None]] = []
    truths: list[dict[str, str | None]] = []
    confidences: list[float] = []
    correctness: list[int] = []

    for sample in samples:
        truth_path = _dataset_path(dataset_root, sample["ground_truth_path"])
        ground_truth = json.loads(truth_path.read_text(encoding="utf-8"))
        image_bytes = _dataset_path(dataset_root, sample["image_path"]).read_bytes()
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode dataset image for sample {sample['sample_id']}")

        raw_result = _recognized(engine, image)
        preprocess_config = rules.get_preprocessing_config(ground_truth["document_type"])
        preprocess_result = run_preprocessing(image, config=preprocess_config)
        processed_result = _recognized(engine, preprocess_result.processed_image, preprocess_result.transform_chain)
        expected_ocr = " ".join(ground_truth["ocr_ground_truth_text"].upper().split())
        raw_text = " ".join((raw_result.raw_text if raw_result else "").upper().split())
        processed_text = " ".join((processed_result.raw_text if processed_result else "").upper().split())
        raw_cers.append(compute_cer(raw_text, expected_ocr))
        processed_cers.append(compute_cer(processed_text, expected_ocr))
        raw_wers.append(compute_wer(raw_text, expected_ocr))
        processed_wers.append(compute_wer(processed_text, expected_ocr))

        extracted_fields: dict[str, str | None] = {}
        if processed_result is not None:
            try:
                entity_result = run_entity_resolution([processed_result], rules=rules)
            except UnsupportedDocumentError:
                entity_result = None
            if entity_result is not None:
                extracted_fields = {
                    field_name: field_data["value"] for field_name, field_data in entity_result.fields.items()
                }
                for field_name, field_data in entity_result.fields.items():
                    score = compute_field_confidence(
                        ocr_confidences=field_data.get("ocr_confidences", []),
                        ner_confidence=field_data.get("ner_confidence"),
                        corrections_applied=field_data.get("corrections_applied", 0),
                    )
                    expected_value = ground_truth.get(field_name)
                    field_scores = compute_field_f1(
                        [{field_name: field_data["value"]}],
                        [{field_name: expected_value}],
                        field_name=field_name,
                    )
                    confidences.append(score)
                    correctness.append(int(field_scores["f1"] == 1.0))

        expected_fields = {field_name: ground_truth[field_name] for field_name in ground_truth.get("field_labels", {})}
        predictions.append(extracted_fields)
        truths.append(expected_fields)

    micro_f1 = compute_field_f1(predictions, truths)
    f1_ci = bootstrap_f1_ci(predictions, truths, n_bootstrap=n_bootstrap)
    paired_cer_ci = bootstrap_paired_difference_ci(raw_cers, processed_cers, n_bootstrap=n_bootstrap)
    paired_wer_ci = bootstrap_paired_difference_ci(raw_wers, processed_wers, n_bootstrap=n_bootstrap)
    report_data = {
        "commit": _git_commit(),
        "dataset_sha256": manifest["dataset_sha256"],
        "split": split,
        "documents": len(samples),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "accelerator": accelerator,
            "ocr_profile": engine.get_profile(),
            "languages": languages,
            "easyocr_version": version("easyocr"),
        },
        "metrics": {
            "raw_cer": round(sum(raw_cers) / len(raw_cers), 4),
            "processed_cer": round(sum(processed_cers) / len(processed_cers), 4),
            "relative_cer_reduction": compute_preprocessing_benefit(raw_cers, processed_cers),
            "paired_cer_difference_ci95": paired_cer_ci,
            "raw_wer": round(sum(raw_wers) / len(raw_wers), 4),
            "processed_wer": round(sum(processed_wers) / len(processed_wers), 4),
            "relative_wer_reduction": compute_preprocessing_benefit(raw_wers, processed_wers),
            "paired_wer_difference_ci95": paired_wer_ci,
            "field_micro": micro_f1,
            "field_macro_f1": compute_macro_field_f1(predictions, truths),
            "per_field_f1": {
                field_name: compute_field_f1(predictions, truths, field_name)["f1"]
                for field_name in sorted(
                    {field for document in predictions + truths for field in document if field != "document_type"}
                )
            },
            "field_f1_ci95": f1_ci,
            "field_confidence_ece": compute_ece(confidences, correctness),
        },
        "breakdown": _metric_rows(
            samples,
            predictions,
            truths,
            raw_cers,
            processed_cers,
            ("document_type", "severity", "capture_source", "language"),
        ),
    }
    return _render_report(report_data), report_data


def _render_report(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    ece = metrics["field_confidence_ece"]
    ece_value = f"{ece:.4f}" if ece is not None else "not available (no extracted fields)"
    lines = [
        "# Synthetic Dataset Baseline",
        "",
        "Generated by `python -m eval.evaluate_dataset`; values below are computed from this run.",
        "",
        f"- UTC timestamp: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Commit: `{report['commit']}`",
        f"- Dataset SHA-256: `{report['dataset_sha256']}`",
        f"- Split: `{report['split']}` ({report['documents']} documents; synthetic specimens only)",
        f"- Hardware: {report['hardware']['platform']}; {report['hardware']['processor']}; "
        f"accelerator `{report['hardware']['accelerator']}`; "
        f"OCR profile `{report['hardware']['ocr_profile']}`; EasyOCR `{report['hardware']['easyocr_version']}`; "
        f"languages `{','.join(report['hardware']['languages'])}`",
        "",
        "## OCR baseline",
        "",
        "| Measure | Raw OCR | Preprocessed OCR | Relative reduction | Paired raw-minus-processed 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| CER | {metrics['raw_cer']:.4f} | {metrics['processed_cer']:.4f} | "
        f"{metrics['relative_cer_reduction']:.2%} | {metrics['paired_cer_difference_ci95']} |",
        f"| WER | {metrics['raw_wer']:.4f} | {metrics['processed_wer']:.4f} | "
        f"{metrics['relative_wer_reduction']:.2%} | {metrics['paired_wer_difference_ci95']} |",
        "",
        "## Field extraction",
        "",
        f"- Micro-F1: {metrics['field_micro']['f1']:.4f} (95% document-bootstrap CI {metrics['field_f1_ci95']})",
        f"- Macro-F1: {metrics['field_macro_f1']:.4f}",
        f"- ECE over extracted fields: {ece_value}",
        "",
        "| Field | F1 |",
        "| --- | ---: |",
    ]
    for field_name, f1 in metrics["per_field_f1"].items():
        lines.append(f"| {field_name} | {f1:.4f} |")
    lines.extend(
        [
            "",
            "## Breakdown",
            "",
            "| Dimension | Group | Documents | Raw CER | Processed CER | Field micro-F1 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for dimension, group, count, raw_cer, processed_cer, f1 in report["breakdown"]:
        lines.append(f"| {dimension} | {group} | {count} | {raw_cer:.4f} | {processed_cer:.4f} | {f1:.4f} |")
    lines.extend(
        [
            "",
            "## Scope and limitations",
            "",
            "This is a synthetic-specimen evaluation, not real or consented document evidence. "
            "Raw and preprocessed OCR are paired on the same images and engine; field extraction uses the "
            "current entity-resolution pipeline. It bypasses API ingestion, the quality gate, and deterministic "
            "validation; field F1 is not end-to-end ingestion quality or AC-04 evidence. The selected split, "
            "dataset hash, commit, hardware, language configuration, and OCR profile above identify the run. "
            "Do not tune against the test split.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VerifyLens OCR and extraction on a frozen dataset split.")
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--open-test-set", action="store_true")
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=Path(settings.MODEL_CACHE_DIR) if settings.MODEL_CACHE_DIR else None,
    )
    parser.add_argument("--languages", default=settings.OCR_LANGS)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("docs/dataset-evaluation.md"))
    args = parser.parse_args()
    if args.split == "test" and not args.open_test_set:
        parser.error("Use --open-test-set only when running a formal evaluation gate on the frozen test split")
    if args.model_cache is None:
        parser.error("Set VERIFYLENS_MODEL_CACHE_DIR or provide --model-cache with preinstalled offline OCR models")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be at least one")

    report, _ = evaluate_dataset(
        dataset_root=args.dataset,
        split=args.split,
        model_cache=args.model_cache,
        languages=[language.strip() for language in args.languages.split(",") if language.strip()],
        n_bootstrap=args.bootstrap_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Evaluation report written to {args.output}")


if __name__ == "__main__":
    main()
