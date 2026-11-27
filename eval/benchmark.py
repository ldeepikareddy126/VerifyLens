"""Benchmark runner and report generator (Section 10.6, 12.2)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.rules.loader import load_rules
from app.validate.models import QualityInfo, TelemetryInfo
from app.validate.pipeline import run_validation
from training.adversarial_generator import generate_adversarial_records


def run_adversarial_benchmark(count: int = 1000) -> dict[str, Any]:
    """Measure synthetic validator false-verification rate, not file-ingestion quality."""
    rules = load_rules("app/rules")
    records = generate_adversarial_records(count=count)
    record_bytes = json.dumps(records, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    accepted = 0
    by_mutation: dict[str, dict[str, int]] = {}

    for idx, rec in enumerate(records):
        m_cls = rec["mutation"]
        by_mutation.setdefault(m_cls, {"total": 0, "accepted": 0})
        by_mutation[m_cls]["total"] += 1

        res = run_validation(
            request_id=f"adv_{idx}",
            doc_type=rec["document_type"],
            raw_fields=rec["fields"],
            quality_info=QualityInfo(verdict="PASS", sharpness=300.0, warnings=[]),
            rules=rules,
            scopes=frozenset(),
            telemetry=TelemetryInfo(profile="cpu"),
            model_versions={"ocr": "benchmark", "ner": "benchmark", "rules": rules.version},
        )
        if res.status == "VERIFIED":
            accepted += 1
            by_mutation[m_cls]["accepted"] += 1

    rate = accepted / float(max(1, len(records)))
    return {
        "total": len(records),
        "wrongly_verified": accepted,
        "false_verification_rate": round(rate, 4),
        "by_mutation": by_mutation,
        "dataset_sha256": hashlib.sha256(record_bytes).hexdigest(),
    }


def write_benchmark_report(output_path: str | Path = "docs/benchmark-report.md") -> Path:
    """Run validator-only synthetic checks and record their limited scope."""
    adv = run_adversarial_benchmark(count=1000)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    hardware = f"{platform.platform()} ({platform.processor() or 'unknown CPU'})"
    rate_pct = f"{adv['false_verification_rate'] * 100:.2f}% ({adv['wrongly_verified']}/{adv['total']})"
    content = (
        "# VerifyLens Evaluation Status\n\n"
        f"Generated: {now}\n\n"
        f"- Commit: `{commit}`\n"
        f"- Synthetic validator-record SHA-256: `{adv['dataset_sha256']}`\n"
        f"- Hardware: {hardware}\n\n"
        "## Measured validator check\n\n"
        f"- Synthetic validator false-verification rate: {rate_pct}.\n"
        f"- Scope: {adv['total']} generated field records passed directly to deterministic validation; "
        "no file decoding, OCR, or quality gate was run.\n"
        "- This result is not the SRS invalid-ingestion rate (AC-04), field-level F1 (AC-02), "
        "or evidence that any acceptance target is met.\n\n"
        "## SRS acceptance evidence not yet available\n\n"
        "- AC-01 populated field coverage across supported document images.\n"
        "- AC-02 field-level F1 and confidence intervals on a held-out dataset.\n"
        "- AC-03 CER/WER reduction against unprocessed OCR.\n"
        "- AC-04 invalid-ingestion rate and false-rejection rate on a labelled file set.\n"
        "- AC-05 end-to-end p95 at 25 RPS on the reference deployment.\n"
        "- AC-06 verified-document correctness and AC-07 expected calibration error.\n"
        "- AC-08 filesystem, logs, metrics, and traces privacy scan.\n"
        "- AC-10 offline startup/model readiness and AC-11 10-minute memory soak.\n"
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out


if __name__ == "__main__":
    path = write_benchmark_report()
    print(f"Benchmark report written to {path}")
