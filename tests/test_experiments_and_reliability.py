"""Tests for experiment management, model reliability checks, uncertainty proxy, and report export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.experiments import (
    create_experiment_record,
    experiments_to_dataframe,
    export_experiment_summary_markdown,
    load_experiments,
    save_experiment,
)
from src.model import UNet2D
from src.reconstruction import (
    CheckpointCompatibilityError,
    compute_boundary_uncertainty_proxy,
    load_model_from_checkpoint,
    reconstruct_slice,
    verify_checkpoint_compatibility,
)


def test_unet_tensor_validation_errors() -> None:
    model = UNet2D(in_channels=2, out_channels=1, base_filters=8, depth=3)

    # Wrong rank
    with pytest.raises(ValueError, match="4D input tensor"):
        model(torch.zeros((2, 64, 64)))

    # Wrong channel count
    with pytest.raises(ValueError, match="expects 2 input channel"):
        model(torch.zeros((1, 1, 64, 64)))

    # Too small spatially for depth=3 (min 8x8)
    with pytest.raises(ValueError, match="spatial dimensions"):
        model(torch.zeros((1, 2, 4, 4)))

    # Non-finite input
    bad = torch.zeros((1, 2, 32, 32))
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        model(bad)


def test_checkpoint_compatibility_and_reproducible_inference(tmp_path: Path) -> None:
    model = UNet2D(in_channels=2, out_channels=1, base_filters=8, depth=3)
    ckpt_path = tmp_path / "valid_ckpt.pt"
    torch.save(
        {
            "epoch": 3,
            "val_loss": 0.123,
            "model_state_dict": model.state_dict(),
            "model_config": model.get_model_config(),
            "is_synthetic_smoke": True,
        },
        ckpt_path,
    )

    ok, msg, meta = verify_checkpoint_compatibility(ckpt_path, expected_in_channels=2)
    assert ok is True
    assert "compatible" in msg.lower()
    assert meta["is_synthetic_smoke"] is True

    # Incompatible channel check
    ok_bad_ch, _, _ = verify_checkpoint_compatibility(ckpt_path, expected_in_channels=1)
    assert ok_bad_ch is False

    # Malformed checkpoint file
    bad_ckpt = tmp_path / "bad_ckpt.pt"
    torch.save({"not_weights": 1}, bad_ckpt)
    with pytest.raises(CheckpointCompatibilityError):
        load_model_from_checkpoint(bad_ckpt)

    # Deterministic reproducible reconstruction
    img = np.random.default_rng(10).uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[20:40, 20:40] = 1.0

    r1 = reconstruct_slice(img, mask, checkpoint_path=ckpt_path, seed=99)
    r2 = reconstruct_slice(img, mask, checkpoint_path=ckpt_path, seed=99)
    assert np.array_equal(r1.composite_reconstructed, r2.composite_reconstructed)
    assert np.array_equal(r1.context_distance_uncertainty, r2.context_distance_uncertainty)
    assert r1.context_distance_uncertainty.min() == 0.0
    assert r1.context_distance_uncertainty.max() == pytest.approx(1.0, abs=1e-5)


def test_boundary_uncertainty_proxy_behavior() -> None:
    mask = np.zeros((64, 64), dtype=np.float32)
    assert np.all(compute_boundary_uncertainty_proxy(mask) == 0.0)

    mask[16:48, 16:48] = 1.0
    unc = compute_boundary_uncertainty_proxy(mask)
    # Center of square mask should have higher distance uncertainty than edge of mask
    assert unc[32, 32] > unc[16, 16]
    assert unc[0, 0] == 0.0


def test_experiment_management_and_report_export(tmp_path: Path) -> None:
    record = create_experiment_record(
        experiment_name="brats_rect_test",
        image_metadata={
            "filename": "/secret/path/patient_anon_001.nii.gz",
            "file_format": "NIfTI (.nii.gz)",
            "original_shape": (240, 240, 155),
            "preprocessed_shape": (256, 256),
            "slice_index": 77,
            "num_slices": 155,
            "has_ground_truth": True,
            "is_synthetic": False,
        },
        mask_settings={
            "mask_type": "rectangular",
            "mask_size": 0.25,
            "center_x": 0.5,
            "center_y": 0.5,
            "num_regions": 1,
            "coverage_percent": 6.25,
            "masked_pixels": 4096,
            "seed": 42,
        },
        checkpoint_metadata={
            "checkpoint_name": "best_model.pt",
            "epoch": 20,
            "val_loss": 0.045,
            "is_synthetic_smoke": False,
            "device": "cpu",
            "model_config": {
                "architecture": "UNet2D",
                "depth": 4,
                "base_filters": 32,
                "in_channels": 2,
                "out_channels": 1,
            },
        },
        eval_metrics={
            "psnr": 28.5,
            "ssim": 0.912,
            "mae": 0.015,
            "mse": 0.0014,
            "masked_mae": 0.085,
            "masked_mse": 0.014,
            "masked_psnr": 18.5,
            "unmasked_mae": 0.0,
        },
        seed=42,
        notes="Anonymized verification test",
    )

    assert record.experiment_id.startswith("EXP-")
    # Directory paths stripped to filename only
    assert record.input_summary["anonymized_source"] == "patient_anon_001.nii.gz"

    json_path, csv_path = save_experiment(record, tmp_path)
    assert json_path.exists()
    assert csv_path.exists()

    loaded = load_experiments(tmp_path)
    assert len(loaded) == 1
    df = experiments_to_dataframe(loaded)
    assert len(df) == 1
    assert df.iloc[0]["experiment_name"] == "brats_rect_test"

    md = export_experiment_summary_markdown(record)
    assert "## 1. Research Objective" in md
    assert "## 8. Limitations & Ethical Considerations" in md
    assert "## 9. Reproducibility Information" in md
    assert "28.500 dB" in md
