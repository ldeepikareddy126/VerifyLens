"""Locust load and soak test (TST-10): 25-50 RPS, 60% clean / 30% moderate / 10% severe."""

from __future__ import annotations

import io
import random

import cv2
from locust import HttpUser, between, task

from training.augmentation import apply_degradation
from training.data_generator import render_synthetic_document


def _build_payloads() -> list[tuple[str, bytes]]:
    payloads: list[tuple[str, bytes]] = []
    for idx, doc_type in enumerate(["PAN", "AADHAAR", "PASSPORT", "DRIVING_LICENSE", "VOTER_ID"]):
        img, _ = render_synthetic_document(doc_type, seed=100 + idx)
        for sev, weight in [("clean", 6), ("moderate", 3), ("severe", 1)]:
            variant = img if sev == "clean" else apply_degradation(img, severity=sev, seed=200 + idx)  # type: ignore[arg-type]
            ok, enc = cv2.imencode(".jpg", variant, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                for _ in range(weight):
                    payloads.append((f"{doc_type}_{sev}.jpg", enc.tobytes()))
    return payloads


_PAYLOAD_POOL = _build_payloads()


class VerifyLensUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task
    def extract_document(self) -> None:
        fname, data = random.choice(_PAYLOAD_POOL)
        self.client.post(
            "/api/v1/extract",
            files={"file": (fname, io.BytesIO(data), "image/jpeg")},
        )
