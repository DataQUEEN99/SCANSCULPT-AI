"""Tests for evaluation metrics, masked-region errors, losses, and GT guard."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.losses import CombinedReconstructionLoss
from src.metrics import evaluate_reconstruction, metrics_to_dataframe


def test_metrics_identical_images() -> None:
    gt = np.random.default_rng(1).uniform(0.0, 1.0, size=(128, 128)).astype(np.float32)
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[32:64, 32:64] = 1.0

    m = evaluate_reconstruction(gt, gt.copy(), mask=mask)
    assert m["mae"] == pytest.approx(0.0, abs=1e-7)
    assert m["mse"] == pytest.approx(0.0, abs=1e-7)
    assert m["ssim"] == pytest.approx(1.0, abs=1e-5)
    assert np.isinf(m["psnr"])
    assert m["masked_mae"] == pytest.approx(0.0, abs=1e-7)
    assert m["unmasked_mae"] == pytest.approx(0.0, abs=1e-7)


def test_metrics_masked_vs_unmasked_separation() -> None:
    gt = np.full((128, 128), 0.5, dtype=np.float32)
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[:64, :64] = 1.0  # exactly 25% of pixels

    composite = gt.copy()
    composite[mask > 0.5] = 0.7  # error = +0.2 strictly inside mask

    m = evaluate_reconstruction(gt, composite, mask=mask)
    assert m["unmasked_mae"] == pytest.approx(0.0, abs=1e-7)
    assert m["unmasked_mse"] == pytest.approx(0.0, abs=1e-7)
    assert m["masked_mae"] == pytest.approx(0.2, abs=1e-5)
    assert m["masked_mse"] == pytest.approx(0.04, abs=1e-5)
    assert m["mae"] == pytest.approx(0.05, abs=1e-5)
    assert m["mse"] == pytest.approx(0.01, abs=1e-5)
    assert m["psnr"] == pytest.approx(20.0, abs=1e-2)
    assert 0.0 < m["ssim"] < 1.0

    df = metrics_to_dataframe(m)
    assert len(df) == 1
    assert "masked_mae" in df.columns


def test_unpaired_missing_ground_truth_rejected() -> None:
    rec = np.zeros((64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="Ground-truth reference image is required"):
        evaluate_reconstruction(None, rec)


def test_combined_reconstruction_loss() -> None:
    loss_fn = CombinedReconstructionLoss(l1_weight=1.0, masked_l1_weight=5.0)
    pred = torch.full((2, 1, 32, 32), 0.6, requires_grad=True)
    target = torch.full((2, 1, 32, 32), 0.4)
    mask = torch.zeros((2, 1, 32, 32))
    mask[:, :, :16, :16] = 1.0

    total, comps = loss_fn.compute_components(pred, target, mask)
    assert comps["global_l1"] == pytest.approx(0.2, abs=1e-5)
    assert comps["masked_l1"] == pytest.approx(0.2, abs=1e-5)
    assert comps["total_loss"] == pytest.approx(1.2, abs=1e-5)

    total.backward()
    assert pred.grad is not None
