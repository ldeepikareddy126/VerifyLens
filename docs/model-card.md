# VerifyLens Model Card (ML-06)

- **Model architecture**: spaCy 3.x `tok2vec` + `ner`, paired with EasyOCR 1.7.x (CRAFT + CRNN).
- **Shipped NER artifact**: None. `verifylens-ner-0.3.0` is a configured version label, not evidence that trained weights are present. The NER stage is inactive unless `SPACY_MODEL_PATH` points to a separately trained artifact.
- **Rules Version**: `2026.11`
- **Intended Use**: Structured entity extraction from Indian identity documents (PAN, Aadhaar, Passport, Driving Licence, Voter ID).
- **Entity Labels**: `PERSON_NAME`, `FATHER_SPOUSE_NAME`, `ADDRESS`, `ISSUING_AUTHORITY`, `PLACE_OF_BIRTH`.
- **Training data status**: Synthetic data-generation and augmentation tools can create identity-disjoint spaCy train/dev/test DocBin files with a SHA-256 manifest via `python -m training.ner_data_prep`; `python -m eval.evaluate_ner` verifies the frozen split hash and reports exact-span per-label metrics. No generated dataset is versioned here, and no trained production NER artifact or consented-data evaluation results are included.
- **Known Limitations**: Model accuracy and confidence calibration have not been established. Regional scripts beyond English and Hindi (Devanagari) are out of scope for v1.
