# ADR-002: Per-Document-Type Adaptive Binarization

## Context
Applying hard Gaussian adaptive thresholding globally can degrade CRAFT text detection and CRNN recognition on clean or softly-lit scans.

## Decision
Make adaptive thresholding a per-document-type YAML configuration switch (`app/rules/preprocessing.yaml`), disabled by default unless ablation demonstrates a net CER/WER reduction.
