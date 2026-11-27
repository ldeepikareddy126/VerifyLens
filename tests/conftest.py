"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import io
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.settings import settings
from app.main import create_app
from app.ocr.interface import OcrEngine, OcrToken
from app.rules.loader import RulesConfig, load_rules


class StubOcrEngine(OcrEngine):
    """Deterministic stub OCR engine for fast integration testing."""

    def __init__(self, tokens_to_return: list[OcrToken] | None = None) -> None:
        self._loaded = True
        self._tokens = tokens_to_return or []

    def load(
        self,
        langs: list[str],
        use_gpu: bool = True,
        model_storage_directory: str | None = None,
    ) -> None:
        self._loaded = True

    def read(self, image: np.ndarray) -> list[OcrToken]:
        return list(self._tokens)

    def read_region(
        self,
        image: np.ndarray,
        bbox: list[int],
        allowlist: str | None = None,
    ) -> list[OcrToken]:
        return list(self._tokens)

    def is_loaded(self) -> bool:
        return self._loaded

    def get_profile(self) -> str:
        return "cpu"


@pytest.fixture(scope="session")
def rules_config() -> RulesConfig:
    return load_rules("app/rules")


@pytest.fixture()
def sharp_png_bytes() -> bytes:
    """Create a valid 800x500 PNG image with crisp high-contrast edges for quality PASS."""
    img = Image.new("RGB", (800, 500), color=(235, 235, 235))
    arr = np.array(img)
    # Draw dark card border and text-like stripes for sharpness & document coverage
    arr[20:480, 20:780] = 240
    arr[20:30, 20:780] = 20
    arr[470:480, 20:780] = 20
    arr[20:480, 20:30] = 20
    arr[20:480, 770:780] = 20
    for y in range(80, 420, 40):
        arr[y : y + 12, 60:720:2] = 15
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def api_client() -> Iterator[TestClient]:
    """FastAPI TestClient with StubOcrEngine injected after lifespan startup."""
    settings.ENVIRONMENT = "development"
    app = create_app()
    with TestClient(app) as client:
        pan_tokens = [
            OcrToken(
                "INCOME TAX DEPARTMENT GOVT. OF INDIA",
                [40, 40, 500, 70],
                [[40, 40], [500, 40], [500, 70], [40, 70]],
                0.98,
            ),
            OcrToken(
                "Permanent Account Number: ABCPS1234K",
                [40, 100, 520, 135],
                [[40, 100], [520, 100], [520, 135], [40, 135]],
                0.97,
            ),
            OcrToken("Name: ROHAN SHARMA", [40, 160, 340, 190], [[40, 160], [340, 160], [340, 190], [40, 190]], 0.96),
            OcrToken(
                "Father's Name: VIKRAM SHARMA",
                [40, 210, 420, 240],
                [[40, 210], [420, 210], [420, 240], [40, 240]],
                0.95,
            ),
            OcrToken(
                "Date of Birth: 14/07/1998", [40, 260, 360, 290], [[40, 260], [360, 260], [360, 290], [40, 290]], 0.97
            ),
        ]
        app.state.ocr_engine = StubOcrEngine(pan_tokens)
        app.state.ready = True
        yield client
