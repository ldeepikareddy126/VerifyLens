"""Seeded image degradation harness with reproducible transform metadata."""

from __future__ import annotations

import random
from typing import Any, Literal

import cv2
import numpy as np

SeverityLevel = Literal["mild", "moderate", "severe"]
_SEVERITY_SCALE = {"mild": 1.0, "moderate": 2.0, "severe": 3.0}


def apply_degradation_with_metadata(
    image: np.ndarray,
    severity: SeverityLevel = "moderate",
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply seeded geometric and capture noise while returning exact replay parameters."""
    if severity not in _SEVERITY_SCALE:
        raise ValueError(f"Unknown degradation severity: {severity}")
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out = image.copy()
    height, width = out.shape[:2]
    scale = _SEVERITY_SCALE[severity]

    angle = rng.uniform(-4.0 * scale, 4.0 * scale)
    rotation = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    rotation_3d = np.vstack((rotation, [0.0, 0.0, 1.0]))
    out = cv2.warpAffine(out, rotation, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    max_offset = int(min(width, height) * (0.008 * scale))
    offsets = [[rng.randint(-max_offset, max_offset), rng.randint(-max_offset, max_offset)] for _ in range(4)]
    source: np.ndarray = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    destination = source + np.asarray(offsets, dtype=np.float32)
    perspective = cv2.getPerspectiveTransform(source, destination)
    out = cv2.warpPerspective(out, perspective, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    spatial_transform = perspective @ rotation_3d

    gradient_drop = round(0.08 * scale, 4)
    gradient = np.linspace(1.0 - gradient_drop, 1.0, width, dtype=np.float32)[None, :, None]
    out = np.clip(out.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    shadow_vertices = [
        [0, 0],
        [width, 0],
        [width, rng.randint(height // 3, 2 * height // 3)],
        [rng.randint(0, width // 2), height],
        [0, height],
    ]
    shadow_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(shadow_mask, [np.asarray(shadow_vertices, dtype=np.int32)], 255)
    shadow_opacity = min(0.22 * scale, 0.62)
    shadow = np.zeros_like(out)
    shadow[:] = (18, 22, 30)
    alpha = (shadow_mask.astype(np.float32) / 255.0 * shadow_opacity)[:, :, None]
    out = np.clip(out.astype(np.float32) * (1.0 - alpha) + shadow.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    glare_count = 0 if severity == "mild" else (1 if severity == "moderate" else rng.randint(1, 3))
    glare_blobs: list[dict[str, int]] = []
    for _ in range(glare_count):
        blob = {
            "x": rng.randint(width // 6, 5 * width // 6),
            "y": rng.randint(height // 6, 5 * height // 6),
            "radius": rng.randint(18, 34) * int(scale),
        }
        glare_blobs.append(blob)
        overlay = out.copy()
        cv2.circle(overlay, (blob["x"], blob["y"]), blob["radius"], (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.28, out, 0.72, 0, out)

    blur_sigma = round(0.45 * scale, 3)
    blur_kernel = 3 if severity == "mild" else 5
    out = cv2.GaussianBlur(out, (blur_kernel, blur_kernel), sigmaX=blur_sigma)
    noise_std = round(3.0 * scale, 2)
    noise = np_rng.normal(0.0, noise_std, out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    jpeg_quality = {"mild": 78, "moderate": 52, "severe": 30}[severity]
    ok, encoded = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Could not encode degraded image for JPEG artifacts")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("Could not decode degraded image after JPEG compression")

    metadata: dict[str, Any] = {
        "severity": severity,
        "seed": seed,
        "rotation_degrees": round(angle, 6),
        "perspective_offsets": offsets,
        "spatial_transform": np.round(spatial_transform, 10).tolist(),
        "gradient_drop": gradient_drop,
        "shadow_vertices": shadow_vertices,
        "shadow_opacity": shadow_opacity,
        "glare_blobs": glare_blobs,
        "blur_sigma": blur_sigma,
        "blur_kernel": blur_kernel,
        "noise_std": noise_std,
        "jpeg_quality": jpeg_quality,
    }
    return decoded, metadata


def apply_degradation(
    image: np.ndarray,
    severity: SeverityLevel = "moderate",
    seed: int = 42,
) -> np.ndarray:
    """Apply seeded camera and scan degradation; callers needing replay metadata use the paired helper."""
    degraded, _ = apply_degradation_with_metadata(image, severity=severity, seed=seed)
    return degraded
