"""End-to-end tests for NIfTI dataset collection, visualizations, pipeline runs, and Streamlit UI."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from streamlit.testing.v1 import AppTest

from evaluate import run_evaluation
from src.dataset import MRIDamageDataset, collect_slice_references
from src.metrics import evaluate_reconstruction
from src.utils import generate_synthetic_phantom_slice
from src.visualization import (
    plot_comparison_panel,
    plot_difference_heatmap,
    plot_error_histogram,
    plot_evaluation_bars,
    plot_ground_truth_vs_prediction,
    plot_training_curves,
    plotly_context_uncertainty,
    plotly_difference_heatmap,
    plotly_error_comparison,
    plotly_error_histogram,
    plotly_training_curves,
)
from train import run_training


def test_nifti_slice_collection_and_dataset_getitem(tmp_path: Path) -> None:
    vol = np.zeros((64, 64, 6), dtype=np.float32)
    # Slices 2 and 3 have foreground content; slices 0, 1, 4, 5 are blank
    phantom = generate_synthetic_phantom_slice(size=64, seed=11)
    vol[:, :, 2] = phantom
    vol[:, :, 3] = phantom
    nii_path = tmp_path / "synthetic_vol.nii.gz"
    nib.save(nib.Nifti1Image(vol, affine=np.eye(4)), str(nii_path))

    refs = collect_slice_references([nii_path], axis=2, min_foreground_ratio=0.05)
    assert len(refs) == 2

    ds = MRIDamageDataset(refs, image_size=256, training=False, seed=42)
    assert len(ds) == 2
    sample = ds[0]
    assert tuple(sample["input"].shape) == (2, 256, 256)
    assert tuple(sample["target"].shape) == (1, 256, 256)
    assert tuple(sample["mask"].shape) == (1, 256, 256)


def test_all_visualizations_render_and_save(tmp_path: Path) -> None:
    gt = generate_synthetic_phantom_slice(size=128, seed=1)
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[40:72, 40:72] = 1.0
    masked = gt * (1.0 - mask)
    pred = np.clip(gt + 0.03, 0.0, 1.0).astype(np.float32)
    comp = np.where(mask > 0.5, pred, masked)
    metrics = evaluate_reconstruction(gt, comp, mask=mask)

    p1 = tmp_path / "panel.png"
    p2 = tmp_path / "gt_vs_pred.png"
    p3 = tmp_path / "heatmap.png"
    p4 = tmp_path / "bars.png"
    p5 = tmp_path / "hist.png"
    p6 = tmp_path / "curves.png"

    hist_df = pd.DataFrame(
        [
            {"epoch": 1, "train_loss": 1.2, "val_loss": 1.1, "train_masked_l1": 0.2, "val_masked_l1": 0.19},
            {"epoch": 2, "train_loss": 0.9, "val_loss": 0.95, "train_masked_l1": 0.15, "val_masked_l1": 0.16},
        ]
    )

    figs = [
        plot_comparison_panel(gt, masked, pred, comp, mask, save_path=p1),
        plot_ground_truth_vs_prediction(gt, pred, comp, metrics=metrics, save_path=p2),
        plot_difference_heatmap(gt, comp, mask=mask, save_path=p3),
        plot_evaluation_bars(metrics, save_path=p4),
        plot_error_histogram(gt, comp, mask=mask, save_path=p5),
        plot_training_curves(hist_df, save_path=p6),
    ]
    for f in figs:
        plt.close(f)

    for path in (p1, p2, p3, p4, p5, p6):
        assert path.exists() and path.stat().st_size > 0

    assert plotly_difference_heatmap(gt, comp) is not None
    assert plotly_error_comparison(metrics) is not None
    assert plotly_error_histogram(gt, comp, mask) is not None
    assert plotly_training_curves(hist_df) is not None
    assert plotly_context_uncertainty(mask * 0.5) is not None


def test_isolated_smoke_training_and_evaluation(tmp_path: Path) -> None:
    cfg = {
        "project": {"name": "SCANSCULPT AI", "seed": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "sample_dir": str(tmp_path / "sample"),
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "reconstructions_dir": str(tmp_path / "reconstructions"),
            "reports_dir": str(tmp_path / "reports"),
        },
        "data": {"image_size": 64, "val_split": 0.25, "num_workers": 0, "nifti_default_axis": 2, "min_foreground_ratio": 0.05},
        "masking": {"mask_ratio_range": [0.15, 0.25]},
        "model": {"in_channels": 2, "out_channels": 1, "base_filters": 8, "depth": 3, "bilinear": True, "use_batchnorm": True},
        "training": {"batch_size": 2, "epochs": 1, "learning_rate": 0.001, "weight_decay": 1e-5, "l1_weight": 1.0, "masked_l1_weight": 5.0, "device": "cpu"},
        "evaluation": {"data_range": 1.0, "ssim_win_size": 7},
    }
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    summary = run_training(
        config_path=str(cfg_path),
        epochs=1,
        batch_size=2,
        device_pref="cpu",
        smoke_test=True,
        smoke_samples=4,
    )
    best_ckpt = Path(summary["best_checkpoint"])
    assert best_ckpt.exists()
    assert summary["is_synthetic_smoke"] is True

    df = run_evaluation(
        checkpoint_path=best_ckpt,
        config_path=str(cfg_path),
        mask_type="circular",
        mask_size=0.2,
        device_pref="cpu",
        smoke_test=True,
        smoke_samples=2,
        save_figures=True,
    )
    assert len(df) == 2
    assert "masked_mae" in df.columns
    assert (tmp_path / "reports" / "smoke_evaluation_results.csv").exists()


def test_streamlit_navigation_smoke() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    for page_name in ["MRI Upload", "Damage Simulation", "AI Reconstruction", "Evaluation", "Experiments", "Research Report", "Overview"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
