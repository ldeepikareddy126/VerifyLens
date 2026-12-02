"""Application lifespan: load rules, models, bounded executor, and warm-up (FR-OCR-01, NFR-REL-04)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.logging import get_logger, log_event
from app.core.settings import settings

logger = get_logger("lifespan")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load rules, OCR engine, spaCy NER, and run warm-up inference on startup."""
    app.state.ready = False
    app.state.shutting_down = False
    app.state.active_profile = "cpu"
    app.state.executor = ThreadPoolExecutor(
        max_workers=settings.EXECUTOR_WORKERS,
        thread_name_prefix="verifylens-worker",
    )
    app.state.gpu_semaphore = asyncio.Semaphore(settings.GPU_SEMAPHORE_PERMITS)

    # Configure OpenCV & PyTorch thread counts to prevent oversubscription (NFR-PERF-08)
    try:
        import cv2

        cv2.setNumThreads(settings.OPENCV_NUM_THREADS)
    except ImportError:
        pass

    try:
        import torch

        torch.set_num_threads(settings.TORCH_NUM_THREADS)
    except ImportError:
        pass

    # Load versioned YAML rules and lookup tables
    from app.rules.loader import load_rules

    rules_config = load_rules(settings.RULES_DIR)
    app.state.rules = rules_config

    # Redis stores batch metadata and results; raw uploads remain in process memory only.
    app.state.redis = None
    app.state.batch_store = None
    try:
        from redis.asyncio import Redis

        from app.api.batch_store import RedisBatchStore

        app.state.redis = Redis.from_url(settings.REDIS_URL, decode_responses=True)
        encryption_key = settings.BATCH_ENCRYPTION_KEY or "verifylens-local-development-only"
        app.state.batch_store = RedisBatchStore(app.state.redis, encryption_key)
    except ImportError:
        log_event(
            logger,
            40,
            "batch_store_unavailable",
            error_code="REDIS_CLIENT_MISSING",
        )

    # Load OCR engine and run warm-up inference
    from app.ocr.easyocr_engine import EasyOcrEngine

    ocr_engine = EasyOcrEngine()
    try:
        ocr_engine.load(
            langs=settings.ocr_lang_list,
            use_gpu=settings.OCR_USE_GPU,
            model_storage_directory=settings.MODEL_CACHE_DIR or None,
        )
        app.state.active_profile = ocr_engine.get_profile()
    except Exception as exc:
        log_event(
            logger,
            40,
            "ocr_engine_load_warning",
            error_code="OCR_INIT_DEGRADED",
            error_type=type(exc).__name__,
        )
        # Keep engine reference; readiness reflects whether models loaded
        app.state.ocr_load_error = str(exc)

    app.state.ocr_engine = ocr_engine

    # Load spaCy NER wrapper
    from app.entities.ner_wrapper import NerWrapper

    ner = NerWrapper(model_path=settings.SPACY_MODEL_PATH or None)
    app.state.ner = ner

    # Production readiness requires both configured extraction models to be available.
    app.state.ready = ocr_engine.is_loaded() and (ner.is_loaded() or settings.ENVIRONMENT.lower() != "production")
    log_event(
        logger,
        20,
        "startup_complete",
        profile=app.state.active_profile,
        status="ready" if app.state.ready else "degraded",
    )

    try:
        yield
    finally:
        app.state.shutting_down = True
        app.state.ready = False
        log_event(logger, 20, "shutdown_initiated")
        app.state.executor.shutdown(wait=True, cancel_futures=False)
        if app.state.redis is not None:
            await app.state.redis.aclose()
        log_event(logger, 20, "shutdown_complete")
