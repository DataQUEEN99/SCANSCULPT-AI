"""Batch evaluation script for SCANSCULPT AI reconstruction checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data_loader import load_mri_file
from src.dataset import SliceReference, collect_slice_references
from src.masking import apply_mask, generate_mask
from src.metrics import evaluate_reconstruction
from src.preprocessing import preprocess_for_inference
from src.reconstruction import load_model_from_checkpoint, reconstruct_slice
from src.utils import (
    discover_image_files,
    ensure_directories,
    generate_synthetic_phantom_slice,
    get_device,
    load_config,
    resolve_path,
    set_seed,
    setup_logging,
)
from src.visualization import (
    plot_comparison_panel,
    plot_difference_heatmap,
    plot_error_histogram,
    plot_evaluation_bars,
)


def run_evaluation(
    checkpoint_path: str | Path,
    config_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    mask_type: str = "rectangular",
    mask_size: float = 0.25,
    num_regions: int = 1,
    seed: Optional[int] = None,
    device_pref: Optional[str] = None,
    smoke_test: bool = False,
    smoke_samples: int = 4,
    save_figures: bool = True,
) -> pd.DataFrame:
    """Evaluate a trained checkpoint against ground-truth MRI slices and export CSV/plots."""
    config = load_config(config_path)
    dirs = ensure_directories(config)
    logger = setup_logging("scansculpt.evaluate")

    eff_seed = int(seed if seed is not None else config.get("project", {}).get("seed", 42))
    set_seed(eff_seed)
    device = get_device(device_pref or config.get("training", {}).get("device", "auto"))
    image_size = int(config.get("data", {}).get("image_size", 256))

    model, ckpt_meta, device = load_model_from_checkpoint(resolve_path(checkpoint_path), device=device)
    logger.info("Loaded checkpoint: %s (synthetic_smoke=%s)", ckpt_meta["checkpoint_name"], ckpt_meta["is_synthetic_smoke"])

    refs: List[SliceReference] = []
    if smoke_test:
        logger.warning(
            "EVALUATING ON SYNTHETIC SMOKE PHANTOMS: Metrics verify software functionality ONLY, not clinical or real-MRI performance."
        )
        for i in range(max(1, smoke_samples)):
            arr = generate_synthetic_phantom_slice(size=image_size, seed=eff_seed + 5000 + i)
            refs.append(SliceReference(source_id=f"SYNTHETIC_EVAL_{i:03d}", in_memory_slice=arr, is_synthetic=True))
    else:
        search_dirs = (
            [resolve_path(data_dir)]
            if data_dir is not None
            else [dirs["processed_dir"], dirs["raw_dir"]]
        )
        image_paths: List[Path] = []
        for sdir in search_dirs:
            image_paths.extend(discover_image_files(sdir))

        if not image_paths:
            raise FileNotFoundError(
                "No ground-truth MRI images found in data/processed/ or data/raw/ (or --data-dir). "
                "Provide real MRI data or use --smoke-test for software pipeline verification."
            )
        refs = collect_slice_references(
            image_paths,
            axis=int(config.get("data", {}).get("nifti_default_axis", 2)),
            min_foreground_ratio=float(config.get("data", {}).get("min_foreground_ratio", 0.05)),
        )

    rows: List[Dict[str, Any]] = []
    for idx, ref in enumerate(refs):
        raw_slice = (
            ref.in_memory_slice
            if ref.in_memory_slice is not None
            else load_mri_file(ref.file_path, slice_index=ref.slice_index, axis=ref.axis).image
        )
        gt = preprocess_for_inference(raw_slice, target_size=image_size)
        mask = generate_mask(
            shape=(image_size, image_size),
            mask_type=mask_type,
            size_frac=mask_size,
            num_regions=num_regions,
            seed=eff_seed + idx,
        )
        masked_img, gt_copy = apply_mask(gt, mask, fill_value=0.0)

        rec_out_path = dirs["reconstructions_dir"] / f"eval_{idx:03d}_{ref.source_id.replace('#', '_')}.png"
        rec_result = reconstruct_slice(
            masked_image=masked_img,
            mask=mask,
            model=model,
            device=device,
            save_path=rec_out_path,
            checkpoint_metadata=ckpt_meta,
        )
        metrics = evaluate_reconstruction(
            ground_truth=gt_copy,
            reconstructed=rec_result.composite_reconstructed,
            mask=mask,
            data_range=float(config.get("evaluation", {}).get("data_range", 1.0)),
            ssim_win_size=int(config.get("evaluation", {}).get("ssim_win_size", 7)),
        )

        row = {
            "source_id": ref.source_id,
            "is_synthetic": ref.is_synthetic,
            "checkpoint": ckpt_meta["checkpoint_name"],
            "mask_type": mask_type,
            "mask_size": mask_size,
            **metrics,
        }
        rows.append(row)

        if save_figures and idx == 0:
            plot_comparison_panel(
                gt_copy,
                rec_result.masked_input,
                rec_result.predicted_raw,
                rec_result.composite_reconstructed,
                mask,
                save_path=dirs["reports_dir"] / "eval_sample_comparison.png",
            )
            plot_difference_heatmap(
                gt_copy,
                rec_result.composite_reconstructed,
                mask=mask,
                save_path=dirs["reports_dir"] / "eval_sample_error_heatmap.png",
            )
            plot_evaluation_bars(
                metrics,
                save_path=dirs["reports_dir"] / "eval_sample_metrics.png",
            )
            plot_error_histogram(
                gt_copy,
                rec_result.composite_reconstructed,
                mask=mask,
                save_path=dirs["reports_dir"] / "eval_sample_error_histogram.png",
            )

    df = pd.DataFrame(rows)
    csv_name = "smoke_evaluation_results.csv" if smoke_test else "evaluation_results.csv"
    csv_path = dirs["reports_dir"] / csv_name
    df.to_csv(csv_path, index=False)

    logger.info(
        "Evaluated %d slice(s) | Mean PSNR: %.2f dB | Mean SSIM: %.4f | Mean Masked MAE: %.4f | CSV: %s",
        len(df),
        df["psnr"].replace([np.inf, -np.inf], np.nan).mean(),
        df["ssim"].mean(),
        df["masked_mae"].mean(),
        csv_path,
    )
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SCANSCULPT AI Reconstruction Model")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints/best_model.pt", help="Model checkpoint path")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with ground-truth MRI slices/volumes")
    parser.add_argument("--mask-type", type=str, default="rectangular", choices=["rectangular", "circular", "irregular", "multi_region"])
    parser.add_argument("--mask-size", type=float, default=0.25, help="Normalized mask size fraction")
    parser.add_argument("--num-regions", type=int, default=1, help="Number of missing regions")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Device: auto, cpu, or cuda")
    parser.add_argument("--smoke-test", action="store_true", help="Evaluate on synthetic smoke phantoms")
    parser.add_argument("--smoke-samples", type=int, default=4, help="Synthetic evaluation slice count")
    parser.add_argument("--no-figures", action="store_true", help="Skip saving evaluation figures")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        data_dir=args.data_dir,
        mask_type=args.mask_type,
        mask_size=args.mask_size,
        num_regions=args.num_regions,
        seed=args.seed,
        device_pref=args.device,
        smoke_test=args.smoke_test,
        smoke_samples=args.smoke_samples,
        save_figures=not args.no_figures,
    )
