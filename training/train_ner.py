"""Reproducible spaCy NER training script (ML-01, ML-03)."""

from __future__ import annotations

import argparse
from pathlib import Path


def train_model(
    config_path: str = "training/spacy_config.cfg",
    train_path: str = "data/train.spacy",
    dev_path: str = "data/dev.spacy",
    output_dir: str = "models/ner",
) -> None:
    """Train custom spaCy NER model from versioned config and DocBin datasets."""
    from spacy.cli.train import train

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    train(
        config_path,
        output_path=Path(output_dir),
        overrides={"paths.train": train_path, "paths.dev": dev_path},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VerifyLens custom spaCy NER model")
    parser.add_argument("--config", default="training/spacy_config.cfg")
    parser.add_argument("--train", default="data/train.spacy")
    parser.add_argument("--dev", default="data/dev.spacy")
    parser.add_argument("--output", default="models/ner")
    args = parser.parse_args()
    train_model(args.config, args.train, args.dev, args.output)
