"""Custom spaCy NER wrapper running only tok2vec and ner on candidate lines (FR-ENT-04)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SUPPORTED_NER_LABELS: frozenset[str] = frozenset(
    {
        "PERSON_NAME",
        "FATHER_SPOUSE_NAME",
        "ADDRESS",
        "ISSUING_AUTHORITY",
        "PLACE_OF_BIRTH",
    }
)


@dataclass(frozen=True)
class NerEntity:
    """Extracted named entity from spaCy NER."""

    label: str
    text: str
    start_char: int
    end_char: int
    line_index: int


class NerWrapper:
    """Loads custom spaCy NER model with only tok2vec and ner enabled (FR-ENT-04)."""

    def __init__(self, model_path: str | None = None) -> None:
        self._nlp: Any = None
        self._loaded: bool = False
        if model_path:
            self.load(model_path)

    def load(self, model_path: str) -> None:
        import spacy

        nlp = spacy.load(model_path)
        # Keep only tok2vec and ner; disable all other components for 15ms budget
        to_disable = [name for name in nlp.pipe_names if name not in ("tok2vec", "ner")]
        if to_disable:
            nlp.disable_pipes(*to_disable)
        self._nlp = nlp
        self._loaded = True

    def is_loaded(self) -> bool:
        return self._loaded and self._nlp is not None

    def extract(self, candidate_lines: list[str]) -> list[NerEntity]:
        """Run NER only on candidate lines near anchors."""
        if not self.is_loaded() or not candidate_lines:
            return []

        entities: list[NerEntity] = []
        for line_index, doc in enumerate(self._nlp.pipe(candidate_lines, batch_size=16)):
            for ent in doc.ents:
                if ent.label_ in SUPPORTED_NER_LABELS:
                    entities.append(
                        NerEntity(
                            label=ent.label_,
                            text=ent.text.strip(),
                            start_char=ent.start_char,
                            end_char=ent.end_char,
                            line_index=line_index,
                        )
                    )
        return entities
