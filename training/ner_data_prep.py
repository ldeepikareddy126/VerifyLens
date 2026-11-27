"""Prepare line-structured spaCy NER training data with OCR confusion injection (ML-02)."""

from __future__ import annotations

import random
from pathlib import Path

from training.data_generator import generate_identity

_OCR_CONFUSIONS: dict[str, str] = {"O": "0", "0": "O", "I": "1", "1": "I", "S": "5", "B": "8"}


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
