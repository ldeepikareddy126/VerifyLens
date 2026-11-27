# VerifyLens Evaluation Status

Generated: 2026-11-26 11:01 UTC

## Measured validator check

- Synthetic validator false-verification rate: 0.00% (0/1000).
- Scope: 1000 generated field records passed directly to deterministic validation; no file decoding, OCR, or quality gate was run.
- This result is not the SRS invalid-ingestion rate (AC-04), field-level F1 (AC-02), or evidence that any acceptance target is met.

## SRS acceptance evidence not yet available

- AC-01 populated field coverage across supported document images.
- AC-02 field-level F1 and confidence intervals on a held-out dataset.
- AC-03 CER/WER reduction against unprocessed OCR.
- AC-04 invalid-ingestion rate and false-rejection rate on a labelled file set.
- AC-05 end-to-end p95 at 25 RPS on the reference deployment.
- AC-06 verified-document correctness and AC-07 expected calibration error.
- AC-08 filesystem, logs, metrics, and traces privacy scan.
- AC-10 offline startup/model readiness and AC-11 10-minute memory soak.
