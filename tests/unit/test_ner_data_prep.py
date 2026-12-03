"""Reproducible synthetic NER dataset preparation."""

from __future__ import annotations

import hashlib
import json

import pytest

from training.ner_data_prep import build_ner_dataset


def test_ner_dataset_splits_are_deterministic_hashed_and_identity_disjoint(tmp_path) -> None:
    pytest.importorskip("spacy")
    first = build_ner_dataset(tmp_path / "first", train_count=3, dev_count=2, test_count=1, seed=70)
    second = build_ner_dataset(tmp_path / "second", train_count=3, dev_count=2, test_count=1, seed=70)

    assert first["source"] == "synthetic"
    labels = first["labels"]
    assert isinstance(labels, list)
    assert labels == second["labels"]
    first_splits = first["splits"]
    second_splits = second["splits"]
    assert isinstance(first_splits, dict)
    assert isinstance(second_splits, dict)

    seed_ranges = []
    for split in ("train", "dev", "test"):
        first_record = first_splits[split]
        second_record = second_splits[split]
        assert first_record["sha256"] == second_record["sha256"]
        assert first_record["example_count"] == first_record["identity_count"] * len(labels)
        data_path = tmp_path / "first" / first_record["path"]
        assert hashlib.sha256(data_path.read_bytes()).hexdigest() == first_record["sha256"]
        seed_ranges.append((first_record["seed_start"], first_record["seed_end_exclusive"]))

    assert all(
        left_end <= right_start or right_end <= left_start
        for index, (left_start, left_end) in enumerate(seed_ranges)
        for right_start, right_end in seed_ranges[index + 1 :]
    )
    manifest = json.loads((tmp_path / "first" / "ner-dataset-manifest.json").read_text(encoding="utf-8"))
    assert manifest == first


def test_ner_dataset_rejects_empty_splits(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least one identity"):
        build_ner_dataset(tmp_path / "empty", train_count=0)
