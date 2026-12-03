"""Prepare line-structured spaCy NER training data with OCR confusion injection (ML-02)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from importlib.metadata import version
from pathlib import Path

from training.data_generator import generate_identity

_OCR_CONFUSIONS: dict[str, str] = {"O": "0", "0": "O", "I": "1", "1": "I", "S": "5", "B": "8"}
NER_LABELS = (
    "PERSON_NAME",
    "FATHER_SPOUSE_NAME",
    "ADDRESS",
    "ISSUING_AUTHORITY",
    "PLACE_OF_BIRTH",
)
NER_DATASET_FORMAT_VERSION = 1


def inject_ocr_noise(text: str, rate: float = 0.05, rng: random.Random | None = None) -> str:
    """Inject character substitutions at 3-8% per character (ML-02)."""
    r = rng or random.Random(42)
    chars = list(text)
    for idx, ch in enumerate(chars):
        if ch.upper() in _OCR_CONFUSIONS and r.random() < rate:
            chars[idx] = _OCR_CONFUSIONS[ch.upper()]
    return "".join(chars)


def build_ner_examples(count: int = 500, seed: int = 42) -> list[tuple[str, list[tuple[int, int, str]]]]:
    """Generate line-structured training examples with entity spans."""
    rng = random.Random(seed)
    examples: list[tuple[str, list[tuple[int, int, str]]]] = []

    for i in range(count):
        ident = generate_identity(seed + i)
        noise_rate = rng.uniform(0.03, 0.08)

        name = inject_ocr_noise(ident["full_name"], noise_rate, rng)
        father = inject_ocr_noise(ident["father_or_spouse_name"], noise_rate, rng)
        addr = inject_ocr_noise(ident["address_full"], noise_rate, rng)
        pob = ident["place_of_birth"]
        auth = ident["issuing_authority"]

        templates = [
            (f"Name: {name}", [(6, 6 + len(name), "PERSON_NAME")]),
            (f"Father's Name: {father}", [(15, 15 + len(father), "FATHER_SPOUSE_NAME")]),
            (f"Address: {addr}", [(9, 9 + len(addr), "ADDRESS")]),
            (f"Place of Birth: {pob}", [(16, 16 + len(pob), "PLACE_OF_BIRTH")]),
            (f"Issuing Authority: {auth}", [(19, 19 + len(auth), "ISSUING_AUTHORITY")]),
        ]
        examples.extend(templates)

    return examples


def export_spacy_docbin(output_path: str | Path, count: int = 500, seed: int = 42) -> Path:
    """Export examples into spaCy DocBin format."""
    import spacy
    from spacy.tokens import DocBin

    nlp = spacy.blank("en")
    db = DocBin()
    for text, ents in build_ner_examples(count=count, seed=seed):
        doc = nlp.make_doc(text)
        spans = []
        for start, end, label in ents:
            span = doc.char_span(start, end, label=label, alignment_mode="contract")
            if span is not None:
                spans.append(span)
        doc.ents = spans
        db.add(doc)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(out)
    return out


def build_ner_dataset(
    output_dir: str | Path,
    train_count: int = 500,
    dev_count: int = 100,
    test_count: int = 100,
    seed: int = 42,
) -> dict[str, object]:
    """Export deterministic, identity-disjoint synthetic train/dev/test DocBin splits."""
    counts = {"train": train_count, "dev": dev_count, "test": test_count}
    if any(count < 1 for count in counts.values()):
        raise ValueError("Each NER dataset split must contain at least one identity")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    identities_per_split = train_count + dev_count + test_count
    split_seeds = {
        "train": seed,
        "dev": seed + identities_per_split,
        "test": seed + 2 * identities_per_split,
    }
    splits: dict[str, dict[str, object]] = {}
    for split, count in counts.items():
        path = export_spacy_docbin(out_dir / f"{split}.spacy", count=count, seed=split_seeds[split])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        splits[split] = {
            "path": path.name,
            "sha256": digest,
            "identity_count": count,
            "example_count": count * len(NER_LABELS),
            "seed_start": split_seeds[split],
            "seed_end_exclusive": split_seeds[split] + count,
        }

    manifest: dict[str, object] = {
        "format_version": NER_DATASET_FORMAT_VERSION,
        "source": "synthetic",
        "seed": seed,
        "spacy_version": version("spacy"),
        "labels": list(NER_LABELS),
        "splits": splits,
    }
    manifest_path = out_dir / "ner-dataset-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hash-manifested synthetic NER train/dev/test DocBin splits.")
    parser.add_argument("--output", type=Path, default=Path("data/ner"))
    parser.add_argument("--train-identities", type=int, default=500)
    parser.add_argument("--dev-identities", type=int, default=100)
    parser.add_argument("--test-identities", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = build_ner_dataset(
        args.output,
        train_count=args.train_identities,
        dev_count=args.dev_identities,
        test_count=args.test_identities,
        seed=args.seed,
    )
    print(f"Generated synthetic NER splits: {args.output / 'ner-dataset-manifest.json'}")
    print(f"Format version: {manifest['format_version']}; labels: {len(NER_LABELS)}")


if __name__ == "__main__":
    main()
