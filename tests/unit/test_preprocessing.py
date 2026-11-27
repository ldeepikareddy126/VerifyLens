"""Unit tests for Stage 2 OpenCV preprocessing & coordinate mapping (TST-01)."""

from __future__ import annotations

import numpy as np

from app.preprocess.coordinate_map import TransformChain
from app.preprocess.pipeline import run_preprocessing


def test_transform_chain_scale_and_bbox() -> None:
    chain = TransformChain(orig_width=4000, orig_height=3000)
    chain.add_scale(0.5, 0.5)
    mapped = chain.map_bbox_to_original([50, 100, 150, 200])
    assert mapped == [100, 200, 300, 400]


def test_preprocessing_deterministic_and_pure(rules_config) -> None:
    img = np.full((400, 600, 3), 220, dtype=np.uint8)
    img[50:350, 50:550] = 240
    img[100:120, 100:400] = 20

    cfg = rules_config.get_preprocessing_config("PAN")
    res1 = run_preprocessing(img, config=cfg)
    res2 = run_preprocessing(img, config=cfg)

    assert np.array_equal(res1.processed_image, res2.processed_image)
    assert res1.diagnostics.applied_steps == res2.diagnostics.applied_steps
