# VerifyLens

VerifyLens is a stateless, containerized Document AI microservice that turns noisy Indian identity-document scans into schema-validated, audit-ready JSON.

## Architecture

Five-stage pipeline with three early HTTP 422 exits:

1. **Ingestion & Quality Gate (`app/ingest/`)**: Magic-byte verification, header dimension checks, in-memory decoding (`np.frombuffer` / PyMuPDF), EXIF orientation & metadata stripping, sharpness/glare/contrast/coverage gate.
2. **OpenCV Preprocessing (`app/preprocess/`)**: Pure, deterministic chain (resize, perspective correction, CLAHE, edge-preserving denoise, deskew, optional adaptive threshold) with full inverse transform coordinate mapping.
3. **OCR (`app/ocr/`)**: EasyOCR (CRAFT + CRNN) behind an abstract `OcrEngine` interface, reading-order line reconstruction, targeted second-pass crop re-recognition, GPU half-precision with CPU fallback.
4. **Hybrid Entity Resolution (`app/entities/`)**: Fuzzy keyword document classifier, spatial anchor association, compiled regex extractors, optional custom spaCy NER (`tok2vec` + `ner`) when trained weights are configured, positional & checksum-guided OCR correction, ICAO 9303 MRZ parser.
5. **Validation & Confidence Gating (`app/validate/`)**: Pydantic v2 strict models, Verhoeff & ICAO 9303 checksums, cross-field rules (dates, age, PIN-state, MRZ-VIZ), Aadhaar masking by default.

## Supported Documents

- **PAN Card**
- **Aadhaar Card** (front, back, and masked variant)
- **Indian Passport** (visual zone + TD3 MRZ)
- **Driving Licence** (smart card & booklet)
- **Voter ID (EPIC)**

## Quick Start

```bash
docker compose up --build
```

- Service API: `http://localhost:8000`
- OpenAPI Docs (non-production): `http://localhost:8000/docs`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

The Compose profile enables Redis Streams, starts a separate batch worker, and persists the local Redis AOF in the `redis-data` volume. Production deployments must provide durable/TLS Redis and run the worker deployment; Redis persistence and the worker are not replaced by API-process background tasks.

## API Endpoints

- `POST /api/v1/extract`: Synchronous extraction for 1-2 images (front/back) or PDF
- `POST /api/v1/quality`: Quality pre-check only (no OCR)
- `POST /api/v1/extract/batch`: Asynchronous batch ingestion (up to 100 files / 200 MB)
- `GET /api/v1/extract/batch/{job_id}`: Batch job status & paged results
- `DELETE /api/v1/extract/batch/{job_id}`: Immediate erasure of batch results
- `GET /api/v1/schema/{document_type}`: Schema & field matrix generated from Pydantic models
- `GET /health/live`, `GET /health/ready`, `GET /metrics`

## Privacy & DPDP Alignment

- Zero-disk processing: no raw document bytes are written to disk.
- Allowlist-only JSON logs: field values, filenames, and OCR text are never logged.
- Aadhaar numbers are masked (`XXXX XXXX 1234`) by default unless the caller holds the `aadhaar:unmask` scope.
- VerifyLens acts as a data processor; collecting user consent is the caller's responsibility.
- Batch metadata, results, and queued upload payloads are Fernet-encrypted in Redis with the configured TTL; Redis Stream entries contain only job IDs.
- Batch status and deletion are limited to the authenticated job owner; idempotency keys are scoped to that owner.
- Production requires API/JWT credentials, a 32-character batch encryption key, a TLS-enabled Redis URL (`rediss://`), and `VERIFYLENS_BATCH_USE_REDIS_STREAMS=true`. Deploy the API and `deploy/k8s/batch-worker.yaml` with the externally provisioned `verifylens-secrets` Secret.
- Generate a production batch key with `python -c "import secrets; print(secrets.token_urlsafe(32))"` and store it in a secret manager; do not commit it.
- Rate limiting is applied per credential; `/metrics` also requires authentication when production credentials are enabled.

The local development profile uses a development-only batch encryption key when none is configured. Do not use that fallback in any shared or production environment.

## SRS verification

The codebase implements the principal extraction pipeline and API contracts, but implementation is not evidence that the SRS acceptance targets are met. See [`docs/srs-compliance.md`](docs/srs-compliance.md) for verified features, open requirements, and tests still requiring labelled data or a deployed reference environment. The benchmark report intentionally distinguishes validator-only synthetic checks from ingestion or accuracy evidence.

## Synthetic evaluation data

Install the hash-locked development environment using the workflow below, then build a reproducible specimen corpus:

```bash
python -m training.dataset --output data/synthetic --manifest-output training/dataset_manifest.json --identities-per-split 20 --seed 42
```

The generator writes clean, mild, moderate, and severe image variants with per-image field and OCR-text ground truth, template-specific label wording, and a SHA-256 manifest. Identity and template IDs are disjoint across train, dev, test, and adversarial splits; adversarial images contain intentionally invalid identifiers. Generated images and labels are ignored by Git in the root `data/` directory and must not be committed. The manifest contains hashes and split metadata, not field values. Fonts and their SIL Open Font License notices are in `training/fonts/`. This synthetic corpus is development/evaluation scaffolding, not real-document evidence and not sufficient to establish SRS accuracy targets.

For properly shaped Devanagari text, run the generator with a Pillow build that has libraqm enabled; the manifest records whether that renderer feature was available.

Generate deterministic, identity-disjoint synthetic spaCy NER splits and train a local experiment with:

```bash
python -m training.ner_data_prep --output data/ner --seed 42
python -m training.train_ner --train data/ner/train.spacy --dev data/ner/dev.spacy --output models/ner
```

`data/ner/ner-dataset-manifest.json` records split seeds, sample counts, supported labels, spaCy version, and SHA-256 digests for every DocBin. These generated examples are synthetic scaffolding only; the resulting model is not a production artifact and does not establish per-label quality or any SRS acceptance target.

Evaluate exact-span per-label metrics against the frozen test split with:

```bash
python -m eval.evaluate_ner --model models/ner/model-best --dataset data/ner --split test
```

The evaluator verifies the split hash before scoring and marks synthetic reports as synthetic-only.

Run the paired baseline only after EasyOCR model weights have been installed in a local cache; inference disables model downloads, and the repository does not bundle model weights. The default evaluates the dev split. The frozen test split requires the explicit `--open-test-set` gate:

```bash
python -m eval.evaluate_dataset --dataset data/synthetic --split dev --model-cache .models/easyocr --languages en,hi
python -m eval.evaluate_dataset --dataset data/synthetic --split test --open-test-set --model-cache .models/easyocr --languages en,hi
```

The evaluation verifies manifest and file hashes, then writes CER/WER, paired intervals, field F1, ECE, and breakdowns with commit, dataset hash, and hardware metadata to `docs/dataset-evaluation.md`. No model-backed OCR baseline is recorded because model weights are not committed to the repository.

`training/dataset_smoke_manifest.json` is a hash-only, one-identity-per-split smoke artifact (not evaluation evidence). Recreate it from a clean workspace with `python -m training.dataset --output data/synthetic-smoke-refresh --manifest-output training/dataset_smoke_manifest.json --identities-per-split 1 --seed 42`.

For reproducible installs, `uv.lock` is the resolver lock and the exported `requirements.lock` and `requirements-dev.lock` contain hashes enforced by Docker and local development. Linux CI and the CPU Docker image use platform-specific hashed locks with CPU-only PyTorch wheels to avoid bundling unused CUDA libraries; the GPU image uses `requirements.lock`. Regenerate the locks after changing dependencies with:

```bash
uv lock --python 3.11
uv export --python 3.11 --no-dev --no-emit-project --format requirements.txt --output-file requirements.lock
uv export --python 3.11 --all-extras --no-emit-project --format requirements.txt --output-file requirements-dev.lock
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes --no-header --no-emit-package verifylens --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --emit-index-url --output-file requirements-cpu-linux.lock
uv pip compile pyproject.toml --all-extras --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes --no-header --no-emit-package verifylens --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --emit-index-url --output-file requirements-dev-linux.lock
```

These commands preserve the committed platform lock versions; add `--upgrade` only when intentionally refreshing all transitive dependencies. Install development dependencies with `python -m pip install --require-hashes -r requirements-dev.lock`, then install the project with `python -m pip install --no-deps --no-build-isolation -e .`. Linux CI uses `requirements-dev-linux.lock`; install the development hooks with `pre-commit install`. CI runs those hooks, strict mypy, dependency audits, and the test suite.

## License

Apache-2.0
