"""Coarse 90/180/270-degree orientation detection and correction (FR-ING-06)."""

from __future__ import annotations

import cv2
import numpy as np


def detect_rotation(image: np.ndarray) -> int:
    """Estimate coarse 90/180/270-degree rotation using horizontal vs vertical projection."""
    h, w = image.shape[:2]
    # Standard ID cards (PAN, Aadhaar, DL, Voter ID) are landscape; if portrait with
    # predominantly vertical text strokes, suggest 90-degree rotation.
    if h <= w * 1.15:
        return 0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (240, int(240 * h / max(w, 1))), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)

    # Horizontal text lines produce stronger vertical gradients (gy) than horizontal gradients (gx)
    mean_gx = float(np.mean(np.abs(gx)))
    mean_gy = float(np.mean(np.abs(gy)))
    if mean_gx > mean_gy * 1.35:
        return 90
    return 0


def correct_rotation(image: np.ndarray, angle: int) -> np.ndarray:
    """Rotate image by 0, 90, 180, or 270 degrees clockwise."""
    normalized = angle % 360
    if normalized == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if normalized == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if normalized == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image
