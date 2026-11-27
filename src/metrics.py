"""Quantitative evaluation metrics for MRI reconstruction against ground truth."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


METRIC_EXPLANATIONS: Dict[str, str] = {
    "psnr": (
        "Peak Signal-to-Noise Ratio (dB): Logarithmic ratio of maximum signal power to "
        "mean squared error across the entire slice. Higher is better."
    ),
    "ssim": (
        "Structural Similarity Index (0 to 1): Measures luminance, contrast, and local "
        "structural correlation against the ground truth. Higher is better."
    ),
    "mae": (
        "Mean Absolute Error ([0, 1] scale): Average absolute pixel-wise intensity "
        "difference across the full image. Lower is better."
    ),
    "mse": (
        "Mean Squared Error ([0, 1] scale): Average squared pixel-wise intensity "
        "difference, penalizing large localized errors. Lower is better."
    ),
    "masked_mae": (
        "Masked-Region MAE: Mean absolute reconstruction error evaluated strictly "
        "inside the artificially damaged/missing region (mask == 1). Lower is better."
    ),
    "masked_mse": (
        "Masked-Region MSE: Mean squared reconstruction error evaluated strictly "
        "inside the artificially damaged/missing region (mask == 1). Lower is better."
    ),
    "masked_psnr": (
        "Masked-Region PSNR (dB): Peak signal-to-noise ratio computed exclusively "
        "over the missing/reconstructed pixels. Higher is better."
    ),
    "unmasked_mae": (
        "Unmasked-Region MAE: Absolute error on known/intact pixels (mask == 0). "
        "Should be ~0 for composite reconstructions that preserve known pixels."
    ),
}


def _resolve_ssim_window(shape: tuple[int, int], requested: int = 7) -> int:
    min_dim = min(shape)
    win = min(int(requested), min_dim)
    if win % 2 == 0:
        win = max(3, win - 1)
    return max(3, win)


def evaluate_reconstruction(
    ground_truth: Optional[np.ndarray],
    reconstructed: np.ndarray,
    mask: Optional[np.ndarray] = None,
    data_range: float = 1.0,
    ssim_win_size: int = 7,
) -> Dict[str, Any]:
    """Compute PSNR, SSIM, MAE, MSE, and masked-region reconstruction errors.

    Raises ValueError if ground_truth is None so unpaired inputs are never evaluated
    as though true anatomy were known.
    """
    if ground_truth is None:
        raise ValueError(
            "Ground-truth reference image is required to compute reconstruction metrics. "
            "Do not evaluate unpaired uploads without a known ground truth."
        )

    gt = np.clip(np.asarray(ground_truth, dtype=np.float32), 0.0, float(data_range))
    rec = np.clip(np.asarray(reconstructed, dtype=np.float32), 0.0, float(data_range))
    if gt.shape != rec.shape:
        raise ValueError(f"Ground truth shape {gt.shape} does not match reconstructed shape {rec.shape}.")
    if gt.ndim != 2:
        raise ValueError(f"Expected 2D images for metric evaluation, got shape {gt.shape}.")

    diff = rec - gt
    abs_diff = np.abs(diff)
    sq_diff = diff ** 2

    mae = float(np.mean(abs_diff))
    mse = float(np.mean(sq_diff))
    rmse = float(np.sqrt(mse))

    if mse <= 1e-12:
        psnr = float("inf")
    else:
        psnr = float(peak_signal_noise_ratio(gt, rec, data_range=float(data_range)))

    win_size = _resolve_ssim_window(gt.shape, requested=ssim_win_size)
    ssim = float(
        structural_similarity(
            gt,
            rec,
            data_range=float(data_range),
            win_size=win_size,
        )
    )

    metrics: Dict[str, Any] = {
        "psnr": psnr,
        "ssim": ssim,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
    }

    if mask is not None:
        bin_mask = np.asarray(mask, dtype=np.float32) > 0.5
        if bin_mask.shape != gt.shape:
            raise ValueError(f"Mask shape {bin_mask.shape} does not match image shape {gt.shape}.")

        masked_count = int(np.sum(bin_mask))
        unmasked_count = int(bin_mask.size - masked_count)

        if masked_count > 0:
            masked_abs = abs_diff[bin_mask]
            masked_sq = sq_diff[bin_mask]
            masked_mae = float(np.mean(masked_abs))
            masked_mse = float(np.mean(masked_sq))
            masked_rmse = float(np.sqrt(masked_mse))
            masked_psnr = (
                float("inf")
                if masked_mse <= 1e-12
                else float(10.0 * np.log10((float(data_range) ** 2) / masked_mse))
            )
        else:
            masked_mae = 0.0
            masked_mse = 0.0
            masked_rmse = 0.0
            masked_psnr = float("inf")

        if unmasked_count > 0:
            unmasked_mae = float(np.mean(abs_diff[~bin_mask]))
            unmasked_mse = float(np.mean(sq_diff[~bin_mask]))
        else:
            unmasked_mae = 0.0
            unmasked_mse = 0.0

        metrics.update(
            {
                "masked_mae": masked_mae,
                "masked_mse": masked_mse,
                "masked_rmse": masked_rmse,
                "masked_psnr": masked_psnr,
                "unmasked_mae": unmasked_mae,
                "unmasked_mse": unmasked_mse,
                "masked_pixels": masked_count,
                "unmasked_pixels": unmasked_count,
                "mask_coverage_percent": float(100.0 * masked_count / max(1, bin_mask.size)),
            }
        )

    return metrics


def metrics_to_dataframe(
    records: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
) -> pd.DataFrame:
    """Convert a single metrics dict or a list of evaluation records into a tidy DataFrame."""
    if isinstance(records, dict):
        rows: List[Dict[str, Any]] = [records]
    else:
        rows = list(records)
    return pd.DataFrame(rows)
