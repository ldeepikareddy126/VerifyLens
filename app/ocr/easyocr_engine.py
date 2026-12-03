"""EasyOCR adapter with GPU half-precision and automatic CPU fallback (FR-OCR-01, FR-OCR-05, FR-OCR-07)."""

from __future__ import annotations

import hashlib
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.ocr.interface import OcrEngine, OcrToken


@dataclass
class EasyOcrTuning:
    """Benchmark-selected tuning defaults for EasyOCR (FR-OCR-05)."""

    canvas_size: int = 1280
    mag_ratio: float = 1.0
    text_threshold: float = 0.7
    link_threshold: float = 0.4
    contrast_ths: float = 0.1


class EasyOcrEngine(OcrEngine):
    """EasyOCR (CRAFT detector + CRNN recognizer) implementation."""

    def __init__(self, tuning: EasyOcrTuning | None = None) -> None:
        self._reader: Any = None
        self._profile: str = "cpu"
        self._loaded: bool = False
        self._tuning = tuning or EasyOcrTuning()
        self._langs: list[str] = []
        self._model_storage_directory: str | None = None
        self._fallback_lock = threading.Lock()

    def load(
        self,
        langs: list[str],
        use_gpu: bool = True,
        model_storage_directory: str | None = None,
    ) -> None:
        import easyocr
        import torch

        self._langs = list(langs)
        self._model_storage_directory = model_storage_directory
        gpu_available = bool(use_gpu and torch.cuda.is_available())

        if gpu_available:
            try:
                self._reader = self._build_reader(easyocr, gpu=True)
                self._profile = "gpu"
            except Exception:
                self._reader = self._build_reader(easyocr, gpu=False)
                self._profile = "cpu"
        else:
            self._reader = self._build_reader(easyocr, gpu=False)
            self._profile = "cpu"
        self._loaded = True

    def _build_reader(self, easyocr: Any, gpu: bool) -> Any:
        kwargs: dict[str, Any] = {
            "lang_list": self._langs,
            "gpu": gpu,
            "verbose": False,
        }
        if self._model_storage_directory:
            model_dir = Path(self._model_storage_directory)
            if not model_dir.is_dir():
                raise FileNotFoundError(f"Model storage directory does not exist: {model_dir}")
            self._verify_model_checksums(model_dir)
            user_net_dir = Path(tempfile.gettempdir()) / "easyocr" / "user_network"
            user_net_dir.mkdir(parents=True, exist_ok=True)
            kwargs["model_storage_directory"] = str(model_dir)
            kwargs["user_network_directory"] = str(user_net_dir)
            kwargs["download_enabled"] = False

        reader = easyocr.Reader(**kwargs)
        if gpu:
            if getattr(reader, "detector", None) is not None:
                reader.detector.half()
            if getattr(reader, "recognizer", None) is not None:
                reader.recognizer.half()

        # Warm-up inference so readiness probe only passes when warm (FR-OCR-01)
        dummy = np.full((64, 192, 3), 255, dtype=np.uint8)
        cv2.putText(dummy, "TEST 1234", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        reader.readtext(dummy, detail=1)
        return reader

    @staticmethod
    def _verify_model_checksums(model_dir: Path) -> None:
        sums_file = model_dir / "SHA256SUMS"
        if not sums_file.is_file():
            return
        for raw_line in sums_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Malformed checksum line in {sums_file}")
            expected_hash, target_name = parts[0].lower(), parts[1].lstrip("* ")
            target_path = Path(target_name)
            if not target_path.is_absolute():
                target_path = model_dir / target_path.name
            if not target_path.is_file():
                raise FileNotFoundError(f"Missing model file listed in SHA256SUMS: {target_path.name}")
            digest = hashlib.sha256()
            with target_path.open("rb") as model_file:
                for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual_hash = digest.hexdigest().lower()
            if actual_hash != expected_hash:
                raise ValueError(f"Model checksum mismatch for {target_path.name}")

    @staticmethod
    def _is_cuda_error(exc: RuntimeError) -> bool:
        return "CUDA" in str(exc).upper() or "OUT OF MEMORY" in str(exc).upper()

    def _fallback_to_cpu(self) -> None:
        import easyocr

        with self._fallback_lock:
            if self._profile == "cpu":
                return
            self._reader = self._build_reader(easyocr, gpu=False)
            self._profile = "cpu"

    def is_loaded(self) -> bool:
        return self._loaded and self._reader is not None

    def get_profile(self) -> str:
        return self._profile

    def _parse_raw_results(
        self, raw: list[Any], offset_x: int = 0, offset_y: int = 0, scale: float = 1.0
    ) -> list[OcrToken]:
        tokens: list[OcrToken] = []
        for item in raw:
            if len(item) < 3:
                continue
            quad_raw, text, conf = item[0], str(item[1]), float(item[2])
            if not text.strip():
                continue
            quad = [[int(round(pt[0] / scale + offset_x)), int(round(pt[1] / scale + offset_y))] for pt in quad_raw]
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            tokens.append(
                OcrToken(
                    text=text,
                    bbox=bbox,
                    quad=quad,
                    confidence=max(0.0, min(1.0, round(conf, 4))),
                )
            )
        return tokens

    def read(self, image: np.ndarray) -> list[OcrToken]:
        if not self.is_loaded():
            raise RuntimeError("OCR engine is not loaded")

        try:
            raw = self._reader.readtext(
                image,
                detail=1,
                canvas_size=self._tuning.canvas_size,
                mag_ratio=self._tuning.mag_ratio,
                text_threshold=self._tuning.text_threshold,
                link_threshold=self._tuning.link_threshold,
                contrast_ths=self._tuning.contrast_ths,
            )
        except RuntimeError as exc:
            # Retry once at smaller canvas size on CUDA OOM (Section 9.3)
            if not self._is_cuda_error(exc):
                raise
            try:
                raw = self._reader.readtext(
                    image,
                    detail=1,
                    canvas_size=max(640, self._tuning.canvas_size // 2),
                    mag_ratio=1.0,
                )
            except RuntimeError as retry_exc:
                if not self._is_cuda_error(retry_exc):
                    raise
                self._fallback_to_cpu()
                raw = self._reader.readtext(
                    image,
                    detail=1,
                    canvas_size=self._tuning.canvas_size,
                    mag_ratio=self._tuning.mag_ratio,
                )
        return self._parse_raw_results(raw)

    def read_region(
        self,
        image: np.ndarray,
        bbox: list[int],
        allowlist: str | None = None,
    ) -> list[OcrToken]:
        if not self.is_loaded():
            raise RuntimeError("OCR engine is not loaded")

        h, w = image.shape[:2]
        pad = 6
        x1 = max(0, bbox[0] - pad)
        y1 = max(0, bbox[1] - pad)
        x2 = min(w, bbox[2] + pad)
        y2 = min(h, bbox[3] + pad)
        if x2 <= x1 or y2 <= y1:
            return []

        crop = image[y1:y2, x1:x2]
        scale = 2.0
        upscaled = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        try:
            raw = self._reader.readtext(upscaled, detail=1, allowlist=allowlist)
        except RuntimeError as exc:
            if not self._is_cuda_error(exc):
                raise
            self._fallback_to_cpu()
            raw = self._reader.readtext(upscaled, detail=1, allowlist=allowlist)
        return self._parse_raw_results(raw, offset_x=x1, offset_y=y1, scale=scale)
