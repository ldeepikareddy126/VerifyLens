"""Pure, deterministic OpenCV preprocessing primitives (FR-PRE-01 to FR-PRE-09)."""

from __future__ import annotations

import cv2
import numpy as np


def resize_image(
    image: np.ndarray,
    max_side: int = 2000,
    min_text_height: int = 20,
    upscale_factor: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Downscale with INTER_AREA if > max_side, or upscale with INTER_CUBIC if too small."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA), scale

    # Heuristic for very small images where text height is likely under min_text_height
    if longest < min_text_height * 25 and upscale_factor > 1.0:
        scale = min(upscale_factor, max_side / float(max(longest, 1)))
        if scale > 1.05:
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC), scale

    return image, 1.0


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def perspective_correct(
    image: np.ndarray,
    min_area_ratio: float = 0.25,
    approx_epsilon: float = 0.02,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Find document quadrilateral and warp to fronto-parallel view if confident (FR-PRE-03)."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    img_area = float(h * w)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < img_area * min_area_ratio:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, approx_epsilon * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            width_a = float(np.linalg.norm(pts[2] - pts[3]))
            width_b = float(np.linalg.norm(pts[1] - pts[0]))
            max_w = max(int(width_a), int(width_b))
            height_a = float(np.linalg.norm(pts[1] - pts[2]))
            height_b = float(np.linalg.norm(pts[0] - pts[3]))
            max_h = max(int(height_a), int(height_b))

            if max_w < 100 or max_h < 100:
                continue

            dst = np.array(
                [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
                dtype=np.float32,
            )
            homography = cv2.getPerspectiveTransform(pts, dst)
            warped = cv2.warpPerspective(
                image,
                homography,
                (max_w, max_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return warped, homography

    return image, None


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE on luminance channel (LAB) or grayscale image (FR-PRE-04)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def estimate_noise(image: np.ndarray) -> float:
    """Fast noise estimate using high-pass Laplacian standard deviation."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.std())


def denoise(
    image: np.ndarray,
    noise_threshold: float = 18.0,
    bilateral_d: int = 5,
    bilateral_sigma_color: float = 50.0,
    bilateral_sigma_space: float = 50.0,
    median_ksize: int = 3,
) -> tuple[np.ndarray, float]:
    """Apply edge-preserving bilateral or 3x3 median filter based on noise estimate (FR-PRE-05)."""
    noise_est = estimate_noise(image)
    if noise_est >= noise_threshold:
        filtered = cv2.bilateralFilter(
            image,
            d=bilateral_d,
            sigmaColor=bilateral_sigma_color,
            sigmaSpace=bilateral_sigma_space,
        )
        return filtered, noise_est
    if noise_est >= noise_threshold * 0.5:
        filtered = cv2.medianBlur(image, median_ksize)
        return filtered, noise_est
    return image, noise_est


def deskew(
    image: np.ndarray,
    min_angle: float = 0.5,
    max_angle: float = 25.0,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Estimate dominant text angle with minAreaRect and correct if in [min_angle, max_angle] (FR-PRE-06)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return image, 0.0, None

    # Swap (row, col) -> (x, y) for minAreaRect
    pts = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = float(rect[-1])
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    if abs(angle) < min_angle or abs(angle) > max_angle:
        return image, round(angle, 3), None

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, round(angle, 3), rot_mat


def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 15,
    constant: int = 5,
) -> np.ndarray:
    """Apply Gaussian adaptive thresholding (FR-PRE-07)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    bsize = block_size if block_size % 2 == 1 else block_size + 1
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        bsize,
        constant,
    )
