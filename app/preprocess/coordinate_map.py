"""Coordinate mapping from processed image back to original-image coordinates (FR-PRE-08, DAT-06)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TransformChain:
    """Maintains inverse 3x3 homography/affine matrices to map coordinates back to original."""

    inverse_matrices: list[np.ndarray] = field(default_factory=list)
    orig_width: int = 0
    orig_height: int = 0

    def add_scale(self, scale_x: float, scale_y: float) -> None:
        """Record a resize step (processed = scale * original)."""
        if scale_x <= 0 or scale_y <= 0:
            return
        inv = np.array(
            [[1.0 / scale_x, 0.0, 0.0], [0.0, 1.0 / scale_y, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.inverse_matrices.append(inv)

    def add_affine_2x3(self, forward_2x3: np.ndarray) -> None:
        """Record a 2x3 affine warp (e.g., deskew rotation)."""
        mat_3x3 = np.vstack([forward_2x3.astype(np.float64), [0.0, 0.0, 1.0]])
        inv = np.linalg.inv(mat_3x3)
        self.inverse_matrices.append(inv)

    def add_homography_3x3(self, forward_3x3: np.ndarray) -> None:
        """Record a 3x3 perspective homography warp."""
        inv = np.linalg.inv(forward_3x3.astype(np.float64))
        self.inverse_matrices.append(inv)

    def map_point_to_original(self, x: float, y: float) -> tuple[int, int]:
        """Map a single (x, y) point from processed coordinates back to original image pixels."""
        pt = np.array([x, y, 1.0], dtype=np.float64)
        for inv in reversed(self.inverse_matrices):
            pt = inv @ pt
            if abs(pt[2]) > 1e-9:
                pt /= pt[2]
        ox = int(round(pt[0]))
        oy = int(round(pt[1]))
        if self.orig_width > 0:
            ox = max(0, min(self.orig_width - 1, ox))
        if self.orig_height > 0:
            oy = max(0, min(self.orig_height - 1, oy))
        return ox, oy

    def map_bbox_to_original(self, bbox: list[int]) -> list[int]:
        """Map [x_min, y_min, x_max, y_max] back to original-image integer pixels."""
        x1, y1, x2, y2 = bbox
        corners = [
            self.map_point_to_original(x1, y1),
            self.map_point_to_original(x2, y1),
            self.map_point_to_original(x2, y2),
            self.map_point_to_original(x1, y2),
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return [min(xs), min(ys), max(xs), max(ys)]
