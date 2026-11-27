"""Deterministic preprocessing pipeline for MRI slices (training and inference)."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch


DEFAULT_IMAGE_SIZE = 256


def ensure_2d_grayscale(image: np.ndarray) -> np.ndarray:
    """Validate or convert an input array to a 2D float32 grayscale array."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        if arr.shape[2] in (3, 4):
            rgb = arr[:, :, :3]
            # Standard ITU-R BT.601 luminance weights
            return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        if arr.shape[0] == 1:
            return arr[0]
    raise ValueError(f"Expected a 2D grayscale image (or 3D HxWxC), got shape {arr.shape}.")


def normalize_intensity(
    image: np.ndarray,
    target_range: Tuple[float, float] = (0.0, 1.0),
    clip_percentiles: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Normalize image intensities reproducibly to target_range (default [0, 1]).

    Handles constant images without division by zero and sanitizes NaN/Inf.
    """
    arr = np.nan_to_num(np.asarray(image, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if clip_percentiles is not None:
        low_p, high_p = clip_percentiles
        if not (0.0 <= low_p < high_p <= 100.0):
            raise ValueError(f"Invalid clip_percentiles: {clip_percentiles}")
        lo_val, hi_val = np.percentile(arr, [low_p, high_p])
        arr = np.clip(arr, lo_val, hi_val)

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    low_target, high_target = float(target_range[0]), float(target_range[1])

    span = max_val - min_val
    if span <= 1e-8:
        return np.full(arr.shape, low_target, dtype=np.float32)

    norm = (arr - min_val) / span
    scaled = norm * (high_target - low_target) + low_target
    return np.clip(scaled, low_target, high_target).astype(np.float32)


def resize_mri_slice(
    image: np.ndarray,
    target_size: int = DEFAULT_IMAGE_SIZE,
    interpolation: str = "bilinear",
) -> np.ndarray:
    """Resize a 2D grayscale MRI slice deterministically to (target_size, target_size)."""
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}.")
    arr = ensure_2d_grayscale(image)
    if arr.shape == (target_size, target_size):
        return arr.astype(np.float32, copy=True)

    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
    }
    if interpolation not in interp_map:
        raise ValueError(f"Unsupported interpolation '{interpolation}'. Choose from {list(interp_map)}.")

    interp_flag = interp_map[interpolation]
    if interpolation == "bilinear" and (arr.shape[0] > target_size or arr.shape[1] > target_size):
        interp_flag = cv2.INTER_AREA

    resized = cv2.resize(arr, (target_size, target_size), interpolation=interp_flag)
    return resized.astype(np.float32)


def preprocess_mri_slice(
    image: np.ndarray,
    target_size: int = DEFAULT_IMAGE_SIZE,
    target_range: Tuple[float, float] = (0.0, 1.0),
    clip_percentiles: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Run full reproducible 2D MRI preprocessing: grayscale -> resize -> normalize to [0, 1]."""
    gray = ensure_2d_grayscale(image)
    resized = resize_mri_slice(gray, target_size=target_size, interpolation="bilinear")
    normalized = normalize_intensity(
        resized,
        target_range=target_range,
        clip_percentiles=clip_percentiles,
    )
    return normalized


def preprocess_for_training(
    image: np.ndarray,
    target_size: int = DEFAULT_IMAGE_SIZE,
    clip_percentiles: Optional[Tuple[float, float]] = (0.5, 99.5),
) -> np.ndarray:
    """Preprocess an MRI slice for training (with optional robust percentile clipping)."""
    return preprocess_mri_slice(
        image,
        target_size=target_size,
        target_range=(0.0, 1.0),
        clip_percentiles=clip_percentiles,
    )


def preprocess_for_inference(
    image: np.ndarray,
    target_size: int = DEFAULT_IMAGE_SIZE,
    clip_percentiles: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Preprocess an MRI slice for inference deterministically to [0, 1] at 256x256."""
    return preprocess_mri_slice(
        image,
        target_size=target_size,
        target_range=(0.0, 1.0),
        clip_percentiles=clip_percentiles,
    )


def prepare_model_inputs(
    normalized_image: np.ndarray,
    mask: np.ndarray,
    add_batch_dim: bool = True,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Build masked image and 2-channel model input tensor [masked_image, binary_mask].

    Mask convention:
        1.0 = missing / damaged region to reconstruct
        0.0 = known / intact region
    """
    img = ensure_2d_grayscale(normalized_image).astype(np.float32)
    msk = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
    if img.shape != msk.shape:
        raise ValueError(f"Image shape {img.shape} and mask shape {msk.shape} must match.")

    masked_img = (img * (1.0 - msk)).astype(np.float32)
    stacked = np.stack([masked_img, msk], axis=0)  # (2, H, W)
    tensor = torch.from_numpy(stacked)
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)  # (1, 2, H, W)
    return masked_img, tensor
