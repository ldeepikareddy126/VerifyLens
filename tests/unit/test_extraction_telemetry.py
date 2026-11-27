"""Extraction telemetry must report measured stage durations (TST-04)."""

from __future__ import annotations

import time
from types import SimpleNamespace

from app.api import router_extract
from app.ocr.interface import OcrLine, OcrResult, OcrToken


def test_tst_04_extraction_telemetry_uses_measured_pipeline_timings(monkeypatch, rules_config) -> None:
    quality = SimpleNamespace(
        verdict="PASS",
        metrics=SimpleNamespace(
            sharpness=300.0,
            glare_ratio=0.0,
            contrast_stddev=25.0,
            document_coverage=0.8,
        ),
        warnings=[],
    )
    page = SimpleNamespace(image=object(), page_index=0)

    def ingest(**_kwargs):
        time.sleep(0.01)
        return SimpleNamespace(pages=[page], overall_quality=quality)

    def preprocess(*_args, **_kwargs):
        time.sleep(0.01)
        return SimpleNamespace(processed_image=object(), transform_chain=None)

    def recognize(*_args, **_kwargs):
        time.sleep(0.01)
        token = OcrToken(
            "ABCPS1234K",
            [10, 10, 100, 30],
            [[10, 10], [100, 10], [100, 30], [10, 30]],
            0.93,
        )
        line = OcrLine("PERMANENT ACCOUNT NUMBER ABCPS1234K", [token], [10, 10, 100, 30], 0.93)
        return OcrResult(lines=[line], tokens=[token], raw_text=line.text, profile="cpu")

    monkeypatch.setattr(router_extract, "run_ingestion", ingest)
    monkeypatch.setattr(router_extract, "run_preprocessing", preprocess)
    monkeypatch.setattr(router_extract, "run_ocr", recognize)

    class FakeEngine:
        @staticmethod
        def get_profile() -> str:
            return "cpu"

    response = router_extract._execute_sync_pipeline(
        files_data=[(b"fixture", None)],
        request_id="timed-request",
        rules=rules_config,
        ocr_engine=FakeEngine(),
        ner_wrapper=None,
        scopes=frozenset(),
    )
    telemetry = response.telemetry
    assert telemetry.ingestion_ms >= 10.0
    assert telemetry.preprocessing_ms >= 10.0
    assert telemetry.ocr_ms >= 10.0
    assert telemetry.ner_regex_ms >= 0.0
    assert telemetry.validation_ms > 0.0
    stage_total = (
        telemetry.ingestion_ms
        + telemetry.preprocessing_ms
        + telemetry.ocr_ms
        + telemetry.ner_regex_ms
        + telemetry.validation_ms
    )
    assert telemetry.total_latency_ms + 0.1 >= stage_total
