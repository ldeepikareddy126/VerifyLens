"""GPU initialization fallback behavior."""

from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import pytest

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


def test_offline_model_storage_uses_writable_user_network_dir(monkeypatch, tmp_path) -> None:
    captured_kwargs: dict[str, object] = {}

    class Reader:
        def __init__(self, **kwargs: object) -> None:
            captured_kwargs.update(kwargs)
            self.detector = None
            self.recognizer = None

        def readtext(self, image: object, detail: int = 1) -> list[object]:
            return []

    model_dir = tmp_path / "easyocr"
    model_dir.mkdir()
    fake_easyocr = SimpleNamespace(Reader=Reader)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "easyocr", fake_easyocr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    engine = EasyOcrEngine()
    engine.load(["en"], use_gpu=False, model_storage_directory=str(model_dir))

    assert engine.is_loaded()
    assert captured_kwargs["download_enabled"] is False
    assert captured_kwargs["model_storage_directory"] == str(model_dir)
    assert captured_kwargs["user_network_directory"] != str(model_dir)


def test_model_checksum_manifest_detects_tampering(tmp_path) -> None:
    model_file = tmp_path / "craft.pth"
    model_file.write_bytes(b"model weights")
    expected_hash = hashlib.sha256(b"model weights").hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{expected_hash}  craft.pth\n", encoding="utf-8")

    EasyOcrEngine._verify_model_checksums(tmp_path)

    model_file.write_bytes(b"modified weights")
    with pytest.raises(ValueError, match="Model checksum mismatch"):
        EasyOcrEngine._verify_model_checksums(tmp_path)
