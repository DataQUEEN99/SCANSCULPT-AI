"""Tests for artificial MRI damage masking engine and ground-truth isolation."""

from __future__ import annotations

import numpy as np
import pytest

from src.masking import (
    SUPPORTED_MASK_TYPES,
    apply_mask,
    create_mask_overlay,
    generate_mask,
    summarize_mask,
)


@pytest.mark.parametrize("mask_type", SUPPORTED_MASK_TYPES)
def test_mask_generation_types_and_binary_values(mask_type: str) -> None:
    mask = generate_mask(
        shape=(256, 256),
        mask_type=mask_type,
        size_frac=0.22,
        center_x=0.5,
        center_y=0.5,
        num_regions=2 if mask_type == "multi_region" else 1,
        seed=42,
    )
    assert mask.shape == (256, 256)
    assert mask.dtype == np.float32
    unique_vals = set(np.unique(mask).tolist())
    assert unique_vals.issubset({0.0, 1.0})
    assert float(mask.sum()) > 0.0


def test_mask_reproducibility_and_position_control() -> None:
    m1 = generate_mask(shape=(256, 256), mask_type="irregular", size_frac=0.25, seed=123)
    m2 = generate_mask(shape=(256, 256), mask_type="irregular", size_frac=0.25, seed=123)
    assert np.array_equal(m1, m2)

    top_left = generate_mask(
        shape=(256, 256),
        mask_type="circular",
        size_frac=0.20,
        center_x=0.2,
        center_y=0.2,
        seed=1,
    )
    assert top_left[51, 51] == 1.0
    assert top_left[220, 220] == 0.0


def test_apply_mask_preserves_ground_truth_separately() -> None:
    gt = np.random.default_rng(5).uniform(0.1, 0.9, size=(256, 256)).astype(np.float32)
    gt_snapshot = gt.copy()
    mask = generate_mask(shape=(256, 256), mask_type="rectangular", size_frac=0.25, center_x=0.5, center_y=0.5)

    masked_img, gt_copy = apply_mask(gt, mask, fill_value=0.0)
    # Mutate masked_img to verify no aliasing with gt_copy or original gt
    masked_img[0, 0] = 0.999

    assert np.array_equal(gt, gt_snapshot)
    assert np.array_equal(gt_copy, gt_snapshot)
    assert np.all(masked_img[mask > 0.5] == 0.0)

    overlay = create_mask_overlay(gt, mask)
    assert overlay.shape == (256, 256, 3)
    assert overlay.dtype == np.uint8

    stats = summarize_mask(mask)
    assert stats["masked_pixels"] + stats["unmasked_pixels"] == 256 * 256
    assert 0.0 < stats["coverage_percent"] < 100.0
