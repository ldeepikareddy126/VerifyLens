"""Prometheus metrics for VerifyLens (NFR-OBS-02)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS_TOTAL = Counter(
    "verifylens_requests_total",
    "Total extraction and API requests",
    labelnames=("endpoint", "status", "error_code"),
)

STAGE_LATENCY_SECONDS = Histogram(
    "verifylens_stage_latency_seconds",
    "Pipeline stage latency in seconds",
    labelnames=("stage",),
    buckets=(0.002, 0.005, 0.01, 0.018, 0.03, 0.05, 0.085, 0.14, 0.25, 0.5, 1.0, 1.5, 3.0),
)

END_TO_END_LATENCY_SECONDS = Histogram(
    "verifylens_request_latency_seconds",
    "End-to-end request latency in seconds",
    labelnames=("endpoint", "profile"),
    buckets=(0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.20, 0.50, 1.0, 1.5, 3.0),
)

QUALITY_VERDICT_TOTAL = Counter(
    "verifylens_quality_verdict_total",
    "Count of quality gate verdicts",
    labelnames=("verdict",),
)

REVIEW_REQUIRED_TOTAL = Counter(
    "verifylens_review_required_total",
    "Count of documents routed to human review vs auto-accepted/rejected",
    labelnames=("document_type", "status"),
)

FIELD_CONFIDENCE = Histogram(
    "verifylens_field_confidence",
    "Distribution of extracted field confidence scores",
    labelnames=("field_name",),
    buckets=(0.1, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0),
)

OCR_CORRECTIONS_TOTAL = Counter(
    "verifylens_ocr_corrections_total",
    "Count of positional or checksum-guided OCR corrections applied",
    labelnames=("document_type", "field_name"),
)

IN_FLIGHT_REQUESTS = Gauge(
    "verifylens_in_flight_requests",
    "Current number of in-flight extraction requests",
)

RATE_LIMIT_429_TOTAL = Counter(
    "verifylens_rate_limit_429_total",
    "Total requests shed with HTTP 429",
    labelnames=("endpoint",),
)
