"""Stage 2 OpenCV preprocessing pipeline orchestrator (FR-PRE-01 to FR-PRE-10)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.preprocess.coordinate_map import TransformChain
from app.preprocess.transforms import (
    adaptive_threshold,
    apply_clahe,
    denoise,
    deskew,
    perspective_correct,
    resize_image,
)


@dataclass(frozen=True)
class PreprocessDiagnostics:
    """Diagnostics returned by the preprocessing stage (FR-PRE-10)."""

    applied_steps: list[str] = field(default_factory=list)
    skew_angle: float = 0.0
    noise_estimate: float = 0.0
    time_per_step_ms: dict[str, float] = field(default_factory=dict)
    total_ms: float = 0.0


@dataclass
class PreprocessResult:
    """Output of Stage 2 preprocessing."""

    processed_image: np.ndarray
    transform_chain: TransformChain
    diagnostics: PreprocessDiagnostics


def run_preprocessing(
    image: np.ndarray,
    config: dict[str, Any] | None = None,
) -> PreprocessResult:
    """Execute ordered, configurable preprocessing chain with coordinate tracking."""
    cfg = config or {}
    h, w = image.shape[:2]
    chain = TransformChain(orig_width=w, orig_height=h)
    applied_steps: list[str] = []
    time_per_step: dict[str, float] = {}
    skew_angle = 0.0
    noise_est = 0.0
    t_start = time.perf_counter()

    current = image

    # 1. Resize
    resize_cfg = cfg.get("resize", {})
    if resize_cfg.get("enabled", True):
        t0 = time.perf_counter()
        current, scale = resize_image(
            current,
            max_side=int(resize_cfg.get("max_side", 2000)),
            min_text_height=int(resize_cfg.get("min_text_height", 20)),
            upscale_factor=float(resize_cfg.get("upscale_factor", 2.0)),
        )
        if abs(scale - 1.0) > 1e-4:
            chain.add_scale(scale, scale)
            applied_steps.append("resize")
        time_per_step["resize"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Perspective correction
    persp_cfg = cfg.get("perspective", {})
    if persp_cfg.get("enabled", True):
        t0 = time.perf_counter()
        current, homography = perspective_correct(
            current,
            min_area_ratio=float(persp_cfg.get("min_area_ratio", 0.25)),
            approx_epsilon=float(persp_cfg.get("approx_epsilon", 0.02)),
        )
        if homography is not None:
            chain.add_homography_3x3(homography)
            applied_steps.append("perspective")
        time_per_step["perspective"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 3. CLAHE
    clahe_cfg = cfg.get("clahe", {})
    if clahe_cfg.get("enabled", True):
        t0 = time.perf_counter()
        tile = tuple(clahe_cfg.get("tile_size", [8, 8]))
        current = apply_clahe(
            current,
            clip_limit=float(clahe_cfg.get("clip_limit", 2.0)),
            tile_size=(int(tile[0]), int(tile[1])),
        )
        applied_steps.append("clahe")
        time_per_step["clahe"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 4. Denoise
    denoise_cfg = cfg.get("denoise", {})
    if denoise_cfg.get("enabled", True):
        t0 = time.perf_counter()
        current, noise_est = denoise(
            current,
            noise_threshold=float(denoise_cfg.get("noise_threshold", 18.0)),
            bilateral_d=int(denoise_cfg.get("bilateral_d", 5)),
            bilateral_sigma_color=float(denoise_cfg.get("bilateral_sigma_color", 50.0)),
            bilateral_sigma_space=float(denoise_cfg.get("bilateral_sigma_space", 50.0)),
            median_ksize=int(denoise_cfg.get("median_ksize", 3)),
        )
        applied_steps.append("denoise")
        time_per_step["denoise"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 5. Deskew
    deskew_cfg = cfg.get("deskew", {})
    if deskew_cfg.get("enabled", True):
        t0 = time.perf_counter()
        current, skew_angle, rot_mat = deskew(
            current,
            min_angle=float(deskew_cfg.get("min_angle", 0.5)),
            max_angle=float(deskew_cfg.get("max_angle", 25.0)),
        )
        if rot_mat is not None:
            chain.add_affine_2x3(rot_mat)
            applied_steps.append("deskew")
        time_per_step["deskew"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 6. Adaptive thresholding (disabled by default unless enabled per document type)
    thresh_cfg = cfg.get("adaptive_threshold", {})
    if thresh_cfg.get("enabled", False):
        t0 = time.perf_counter()
        current = adaptive_threshold(
            current,
            block_size=int(thresh_cfg.get("block_size", 15)),
            constant=int(thresh_cfg.get("constant", 5)),
        )
        applied_steps.append("adaptive_threshold")
        time_per_step["adaptive_threshold"] = round((time.perf_counter() - t0) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    diagnostics = PreprocessDiagnostics(
        applied_steps=applied_steps,
        skew_angle=skew_angle,
        noise_estimate=round(noise_est, 2),
        time_per_step_ms=time_per_step,
        total_ms=total_ms,
    )
    return PreprocessResult(
        processed_image=current,
        transform_chain=chain,
        diagnostics=diagnostics,
    )
