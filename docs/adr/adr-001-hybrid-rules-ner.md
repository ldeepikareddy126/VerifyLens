# ADR-001: Hybrid Rules and Custom spaCy NER

## Context
Indian identity documents contain both rigid structured identifiers (PAN, Aadhaar, Passport numbers, dates, PIN codes) and unstructured free text (names, father/spouse names, multi-line addresses).

## Decision
Combine deterministic spatial anchors and compiled regular expressions for identifiers and dates with a lightweight custom spaCy NER (`tok2vec` + `ner`) restricted to candidate lines near anchors.

## Consequences
- Exact deterministic validation and checksums on codes and dates.
- Sub-15ms CPU execution for Stage 4 entity resolution.
- Document templates live in versioned YAML (`app/rules/document_types.yaml`).
