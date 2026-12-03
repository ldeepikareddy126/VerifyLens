"""Hash-verified exact-span NER evaluation."""

from __future__ import annotations

import json

import pytest

from eval.evaluate_ner import evaluate_ner_model
from training.ner_data_prep import NER_LABELS, build_ner_dataset


def test_ner_evaluation_reports_per_label_metrics_and_data_scope(tmp_path) -> None:
    spacy = pytest.importorskip("spacy")
    dataset_dir = tmp_path / "dataset"
    build_ner_dataset(dataset_dir, train_count=2, dev_count=1, test_count=1, seed=100)
    model_path = tmp_path / "blank-model"
    spacy.blank("en").to_disk(model_path)

    report = evaluate_ner_model(model_path, dataset_dir)

    assert report["dataset_source"] == "synthetic"
    assert report["synthetic_only"] is True
    assert report["examples"] == len(NER_LABELS)
    assert set(report["metrics"]["per_label"]) == set(NER_LABELS)
    assert all("f1" in metrics for metrics in report["metrics"]["per_label"].values())
    assert json.loads((dataset_dir / "ner-dataset-manifest.json").read_text(encoding="utf-8"))["source"] == "synthetic"


def test_ner_evaluation_rejects_modified_frozen_split(tmp_path) -> None:
    spacy = pytest.importorskip("spacy")
    dataset_dir = tmp_path / "dataset"
    manifest = build_ner_dataset(dataset_dir, train_count=1, dev_count=1, test_count=1, seed=100)
    (dataset_dir / manifest["splits"]["test"]["path"]).write_bytes(b"modified data")
    model_path = tmp_path / "blank-model"
    spacy.blank("en").to_disk(model_path)

    with pytest.raises(ValueError, match="hash does not match"):
        evaluate_ner_model(model_path, dataset_dir)
