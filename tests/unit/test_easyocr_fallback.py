"""GPU initialization fallback behavior."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from app.ocr.easyocr_engine import EasyOcrEngine


def test_gpu_initialization_failure_falls_back_to_warmed_cpu_reader(monkeypatch) -> None:
    class Reader:
        def __init__(self, *, gpu: bool, **kwargs: object) -> None:
            if gpu:
                raise RuntimeError("CUDA initialization failed")
            self.detector = None
            self.recognizer = None

        def readtext(self, image: object, detail: int = 1) -> list[object]:
            return []

    fake_easyocr = SimpleNamespace(Reader=Reader)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "easyocr", fake_easyocr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    engine = EasyOcrEngine()
    engine.load(["en"], use_gpu=True)

    assert engine.is_loaded()
    assert engine.get_profile() == "cpu"
