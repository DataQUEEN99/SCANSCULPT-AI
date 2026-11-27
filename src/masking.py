"""Artificial MRI damage masking engine.

Mask Convention (used consistently across the entire platform):
    mask == 1.0  ->  missing / damaged pixel (to be reconstructed)
    mask == 0.0  ->  known / intact pixel
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


SUPPORTED_MASK_TYPES = ("rectangular", "circular", "irregular", "multi_region")


def _validate_shape(shape: Tuple[int, int]) -> Tuple[int, int]:
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"Expected valid 2D image shape (H, W), got {shape}.")
    return int(shape[0]), int(shape[1])


def generate_rectangular_mask(
    shape: Tuple[int, int] = (256, 256),
    width_frac: float = 0.25,
    height_frac: float = 0.25,
    center_x: Optional[float] = None,
    center_y: Optional[float] = None,
    num_regions: int = 1,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a binary mask with one or more rectangular missing regions."""
    h, w = _validate_shape(shape)
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.float32)

    rect_w = max(4, int(round(np.clip(width_frac, 0.02, 0.9) * w)))
    rect_h = max(4, int(round(np.clip(height_frac, 0.02, 0.9) * h)))

    for idx in range(max(1, int(num_regions))):
        if idx == 0 and center_x is not None and center_y is not None:
            cx = int(round(np.clip(center_x, 0.0, 1.0) * w))
            cy = int(round(np.clip(center_y, 0.0, 1.0) * h))
        else:
            margin_x = max(1, rect_w // 2)
            margin_y = max(1, rect_h // 2)
            cx = int(rng.integers(margin_x, max(margin_x + 1, w - margin_x)))
            cy = int(rng.integers(margin_y, max(margin_y + 1, h - margin_y)))

        x0 = max(0, cx - rect_w // 2)
        x1 = min(w, x0 + rect_w)
        y0 = max(0, cy - rect_h // 2)
        y1 = min(h, y0 + rect_h)
        mask[y0:y1, x0:x1] = 1.0

    return mask


def generate_circular_mask(
    shape: Tuple[int, int] = (256, 256),
    radius_frac: float = 0.14,
    center_x: Optional[float] = None,
    center_y: Optional[float] = None,
    num_regions: int = 1,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a binary mask with one or more circular missing regions."""
    h, w = _validate_shape(shape)
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]

    radius = max(3.0, float(np.clip(radius_frac, 0.02, 0.45)) * min(h, w))

    for idx in range(max(1, int(num_regions))):
        if idx == 0 and center_x is not None and center_y is not None:
            cx = float(np.clip(center_x, 0.0, 1.0) * w)
            cy = float(np.clip(center_y, 0.0, 1.0) * h)
        else:
            pad = int(max(4, min(radius, min(h, w) // 3)))
            cx = float(rng.integers(pad, max(pad + 1, w - pad)))
            cy = float(rng.integers(pad, max(pad + 1, h - pad)))

        circle = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius ** 2)
        mask[circle] = 1.0

    return mask


def generate_irregular_mask(
    shape: Tuple[int, int] = (256, 256),
    target_coverage: float = 0.15,
    num_strokes: int = 5,
    brush_width_frac: float = 0.06,
    center_x: Optional[float] = None,
    center_y: Optional[float] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a free-form irregular binary mask simulating organic MRI damage/dropouts."""
    h, w = _validate_shape(shape)
    rng = np.random.default_rng(seed)
    canvas = np.zeros((h, w), dtype=np.uint8)

    min_dim = min(h, w)
    thickness = max(4, int(round(np.clip(brush_width_frac, 0.01, 0.25) * min_dim)))
    target_cov = float(np.clip(target_coverage, 0.02, 0.65))

    max_attempts = max(6, int(num_strokes) * 3)
    for attempt in range(max_attempts):
        if float(canvas.mean()) >= target_cov and attempt >= num_strokes:
            break

        if attempt == 0 and center_x is not None and center_y is not None:
            start_x = int(round(np.clip(center_x, 0.05, 0.95) * w))
            start_y = int(round(np.clip(center_y, 0.05, 0.95) * h))
        else:
            start_x = int(rng.integers(int(0.12 * w), max(int(0.12 * w) + 1, int(0.88 * w))))
            start_y = int(rng.integers(int(0.12 * h), max(int(0.12 * h) + 1, int(0.88 * h))))

        num_vertices = int(rng.integers(4, 10))
        pts = [(start_x, start_y)]
        cur_x, cur_y = start_x, start_y
        step_scale = min_dim * 0.14
        for _ in range(num_vertices):
            angle = float(rng.uniform(0, 2.0 * np.pi))
            step = float(rng.uniform(0.3, 1.0) * step_scale)
            cur_x = int(np.clip(cur_x + step * np.cos(angle), 0, w - 1))
            cur_y = int(np.clip(cur_y + step * np.sin(angle), 0, h - 1))
            pts.append((cur_x, cur_y))

        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(canvas, p1, p2, color=1, thickness=thickness)
            cv2.circle(canvas, p2, radius=max(2, thickness // 2), color=1, thickness=-1)

    return canvas.astype(np.float32)


def generate_multi_region_mask(
    shape: Tuple[int, int] = (256, 256),
    num_regions: int = 3,
    region_size_frac: float = 0.14,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a composite mask with multiple disjoint/varied missing regions."""
    h, w = _validate_shape(shape)
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.float32)

    n_reg = max(2, int(num_regions))
    for i in range(n_reg):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        mode = i % 3
        if mode == 0:
            sub = generate_rectangular_mask(
                shape=shape,
                width_frac=region_size_frac * float(rng.uniform(0.75, 1.25)),
                height_frac=region_size_frac * float(rng.uniform(0.75, 1.25)),
                num_regions=1,
                seed=sub_seed,
            )
        elif mode == 1:
            sub = generate_circular_mask(
                shape=shape,
                radius_frac=region_size_frac * 0.65 * float(rng.uniform(0.75, 1.25)),
                num_regions=1,
                seed=sub_seed,
            )
        else:
            sub = generate_irregular_mask(
                shape=shape,
                target_coverage=max(0.03, (region_size_frac ** 2) * 1.4),
                num_strokes=2,
                brush_width_frac=max(0.03, region_size_frac * 0.35),
                seed=sub_seed,
            )
        mask = np.maximum(mask, sub)

    return (mask > 0.5).astype(np.float32)


def generate_mask(
    shape: Tuple[int, int] = (256, 256),
    mask_type: str = "rectangular",
    size_frac: float = 0.25,
    width_frac: Optional[float] = None,
    height_frac: Optional[float] = None,
    center_x: Optional[float] = None,
    center_y: Optional[float] = None,
    num_regions: int = 1,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Unified factory for generating artificial MRI damage masks."""
    mtype = (mask_type or "rectangular").strip().lower()
    if mtype not in SUPPORTED_MASK_TYPES:
        raise ValueError(f"Unsupported mask_type '{mask_type}'. Choose from {SUPPORTED_MASK_TYPES}.")

    if mtype == "rectangular":
        return generate_rectangular_mask(
            shape=shape,
            width_frac=width_frac if width_frac is not None else size_frac,
            height_frac=height_frac if height_frac is not None else size_frac,
            center_x=center_x,
            center_y=center_y,
            num_regions=num_regions,
            seed=seed,
        )
    if mtype == "circular":
        return generate_circular_mask(
            shape=shape,
            radius_frac=size_frac * 0.55,
            center_x=center_x,
            center_y=center_y,
            num_regions=num_regions,
            seed=seed,
        )
    if mtype == "irregular":
        return generate_irregular_mask(
            shape=shape,
            target_coverage=np.clip(size_frac * 0.75, 0.04, 0.55),
            num_strokes=max(3, num_regions * 3),
            brush_width_frac=np.clip(size_frac * 0.22, 0.02, 0.15),
            center_x=center_x,
            center_y=center_y,
            seed=seed,
        )
    return generate_multi_region_mask(
        shape=shape,
        num_regions=max(2, num_regions),
        region_size_frac=np.clip(size_frac * 0.65, 0.06, 0.30),
        seed=seed,
    )


def apply_mask(
    ground_truth_image: np.ndarray,
    mask: np.ndarray,
    fill_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply binary damage mask while preserving a separate copy of the original ground truth.

    Returns:
        (masked_image, ground_truth_copy)
    """
    gt_copy = np.asarray(ground_truth_image, dtype=np.float32).copy()
    bin_mask = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
    if gt_copy.shape != bin_mask.shape:
        raise ValueError(f"Image shape {gt_copy.shape} does not match mask shape {bin_mask.shape}.")

    masked = np.where(bin_mask > 0.5, float(fill_value), gt_copy).astype(np.float32)
    return masked, gt_copy


def create_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    overlay_color: Tuple[int, int, int] = (239, 68, 68),
    alpha: float = 0.45,
) -> np.ndarray:
    """Create an RGB uint8 visualization highlighting the artificially masked region."""
    img = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    bin_mask = np.asarray(mask, dtype=np.float32) > 0.5
    if img.shape != bin_mask.shape:
        raise ValueError(f"Image shape {img.shape} does not match mask shape {bin_mask.shape}.")

    base_uint8 = (img * 255.0).astype(np.uint8)
    rgb = np.stack([base_uint8, base_uint8, base_uint8], axis=-1).astype(np.float32)

    color_arr = np.array(overlay_color, dtype=np.float32).reshape(1, 1, 3)
    blend = (1.0 - alpha) * rgb + alpha * color_arr
    overlay = np.where(bin_mask[:, :, None], blend, rgb)

    # Draw subtle crisp contour around damaged region for visual clarity
    contours, _ = cv2.findContours(bin_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_uint8 = np.clip(overlay, 0, 255).astype(np.uint8)
    cv2.drawContours(out_uint8, contours, -1, overlay_color, thickness=1)
    return out_uint8


def summarize_mask(mask: np.ndarray) -> Dict[str, float]:
    """Return quantitative statistics for a binary mask."""
    bin_mask = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
    total_pixels = int(bin_mask.size)
    masked_pixels = int(np.sum(bin_mask))
    coverage = float(masked_pixels / max(1, total_pixels))
    return {
        "total_pixels": float(total_pixels),
        "masked_pixels": float(masked_pixels),
        "unmasked_pixels": float(total_pixels - masked_pixels),
        "coverage_fraction": coverage,
        "coverage_percent": round(coverage * 100.0, 2),
    }
