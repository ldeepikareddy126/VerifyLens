# VerifyLens Evaluation Status

Generated: 2026-11-27 15:15 UTC

- Commit: `2355841118142694e3e551944bb730fd95829df4`
- Synthetic validator-record SHA-256: `aea3ab8ee269985ae145ef040f6e2b539730d893059b6a2450b2768282054595`
- Hardware: Windows-11-10.0.26200-SP0 (AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD)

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
