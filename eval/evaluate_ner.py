"""Evaluate a spaCy NER model against a hash-verified frozen DocBin split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_dataset_path(dataset_dir: Path, relative_path: str) -> Path:
    root = dataset_dir.resolve()
    resolved = (root / relative_path).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Dataset path escapes its root: {relative_path}")
    return resolved


def evaluate_ner_model(model_path: Path, dataset_dir: Path, split: str = "test") -> dict[str, Any]:
    """Return exact-span precision, recall, and F1 for every frozen split label."""
    import spacy
    from spacy.scorer import Scorer
    from spacy.tokens import DocBin
    from spacy.training import Example

    manifest_path = dataset_dir / "ner-dataset-manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    split_data = manifest["splits"][split]
    split_path = _resolve_dataset_path(dataset_dir, split_data["path"])
    actual_split_hash = _sha256_file(split_path)
    if actual_split_hash != split_data["sha256"]:
        raise ValueError(f"NER {split} split hash does not match its manifest")

    labels = manifest["labels"]
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError("NER dataset manifest labels must be a list of strings")

    nlp = spacy.load(model_path)
    references = list(DocBin().from_disk(split_path).get_docs(nlp.vocab))
    if not references:
        raise ValueError(f"NER {split} split is empty")
    scorer = Scorer()
    scores = scorer.score([Example(nlp(reference.text), reference) for reference in references])
    per_label = scores["ents_per_type"]
    return {
        "model_name": nlp.meta.get("name", "unknown"),
        "model_version": nlp.meta.get("version", "unknown"),
        "dataset_source": manifest.get("source", "unspecified"),
        "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "split": split,
        "split_sha256": actual_split_hash,
        "examples": len(references),
        "metrics": {
            "precision": scores["ents_p"],
            "recall": scores["ents_r"],
            "f1": scores["ents_f"],
            "per_label": {
                label: {
                    "precision": per_label.get(label, {}).get("p", 0.0),
                    "recall": per_label.get(label, {}).get("r", 0.0),
                    "f1": per_label.get(label, {}).get("f", 0.0),
                }
                for label in labels
            },
        },
        "synthetic_only": manifest.get("source") == "synthetic",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exact-span NER metrics on a frozen DocBin split.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/ner"))
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate_ner_model(args.model, args.dataset, args.split)
    rendered = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
