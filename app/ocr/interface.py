"""Abstract OCR engine interface and data contracts (FR-OCR-03, FR-OCR-09)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass
class OcrToken:
    """Single detected and recognized text block."""

    text: str
    bbox: list[int]  # [x_min, y_min, x_max, y_max]
    quad: list[list[int]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float  # [0.0, 1.0]
    page: int = 0


@dataclass
class OcrLine:
    """Reconstructed reading-order line of tokens."""

    text: str
    tokens: list[OcrToken]
    bbox: list[int]  # union [x_min, y_min, x_max, y_max]
    confidence: float  # mean confidence
    page: int = 0


@dataclass
class OcrResult:
    """Structured output from Stage 3 OCR."""

    lines: list[OcrLine] = field(default_factory=list)
    tokens: list[OcrToken] = field(default_factory=list)
    raw_text: str = ""
    profile: str = "cpu"


class OcrEngine(ABC):
    """Abstract OCR engine interface allowing alternative engines to be benchmarked (FR-OCR-09)."""

    @abstractmethod
    def load(
        self,
        langs: list[str],
        use_gpu: bool = True,
        model_storage_directory: str | None = None,
    ) -> None:
        """Load detector and recognizer weights and run warm-up inference."""

    @abstractmethod
    def read(self, image: np.ndarray) -> list[OcrToken]:
        """Detect and recognize text tokens in the image."""

    @abstractmethod
    def read_region(
        self,
        image: np.ndarray,
        bbox: list[int],
        allowlist: str | None = None,
    ) -> list[OcrToken]:
        """Crop and re-recognize a specific region with optional character allowlist."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if model weights are loaded and warmed up."""

    @abstractmethod
    def get_profile(self) -> str:
        """Return active inference profile ('gpu' or 'cpu')."""
