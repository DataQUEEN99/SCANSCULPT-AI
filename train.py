"""Training pipeline for SCANSCULPT AI 2D U-Net MRI reconstruction model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.dataset import MRIDamageDataset, SliceReference, collect_slice_references
from src.losses import CombinedReconstructionLoss
from src.metrics import evaluate_reconstruction
from src.model import build_model_from_config, count_parameters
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
from src.visualization import plot_training_curves


def _build_synthetic_smoke_references(
    num_slices: int = 12,
    image_size: int = 256,
    seed: int = 42,
) -> List[SliceReference]:
    """Generate clearly labeled synthetic phantom slices strictly for software smoke testing."""
    refs: List[SliceReference] = []
    for i in range(num_slices):
        arr = generate_synthetic_phantom_slice(size=image_size, seed=seed + i)
        refs.append(
            SliceReference(
                source_id=f"SYNTHETIC_SMOKE_PHANTOM_{i:03d}",
                in_memory_slice=arr,
                is_synthetic=True,
            )
        )
    return refs


def run_training(
    config_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    val_split: Optional[float] = None,
    seed: Optional[int] = None,
    device_pref: Optional[str] = None,
    smoke_test: bool = False,
    smoke_samples: int = 12,
    base_filters: Optional[int] = None,
    depth: Optional[int] = None,
) -> Dict[str, Any]:
    """Train the 2D U-Net reconstruction model and save checkpoints + training logs."""
    config = load_config(config_path)
    dirs = ensure_directories(config)
    logger = setup_logging("scansculpt.train")

    eff_seed = int(seed if seed is not None else config.get("project", {}).get("seed", 42))
    set_seed(eff_seed)

    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    mask_cfg = config.get("masking", {})

    if base_filters is not None:
        config.setdefault("model", {})["base_filters"] = int(base_filters)
    if depth is not None:
        config.setdefault("model", {})["depth"] = int(depth)

    eff_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 20))
    eff_batch_size = int(batch_size if batch_size is not None else train_cfg.get("batch_size", 8))
    eff_lr = float(learning_rate if learning_rate is not None else train_cfg.get("learning_rate", 1e-3))
    eff_val_split = float(val_split if val_split is not None else data_cfg.get("val_split", 0.2))
    eff_device = get_device(device_pref or train_cfg.get("device", "auto"))
    image_size = int(data_cfg.get("image_size", 256))
    num_workers = int(data_cfg.get("num_workers", 0))

    logger.info("Using device: %s | Seed: %d", eff_device, eff_seed)

    if smoke_test:
        logger.warning(
            "RUNNING SYNTHETIC SMOKE-TEST MODE: Generating %d synthetic phantom slices. "
            "Results verify software execution ONLY and are NOT valid for scientific conclusions.",
            smoke_samples,
        )
        references = _build_synthetic_smoke_references(
            num_slices=max(4, smoke_samples),
            image_size=image_size,
            seed=eff_seed,
        )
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
                "No training MRI files found in data/processed/ or data/raw/ (or --data-dir).\n"
                "SCANSCULPT AI refuses to fabricate training data silently.\n"
                "Options:\n"
                "  1. Place MRI PNG/JPG/NIfTI files in data/raw/ or data/processed/ and re-run.\n"
                "  2. Run `python train.py --smoke-test --epochs 2` to verify the pipeline on "
                "clearly labeled synthetic phantom images."
            )

        references = collect_slice_references(
            image_paths,
            axis=int(data_cfg.get("nifti_default_axis", 2)),
            min_foreground_ratio=float(data_cfg.get("min_foreground_ratio", 0.05)),
        )
        if len(references) < 2:
            raise ValueError(
                f"Found only {len(references)} usable slice(s); at least 2 slices are required for train/val split."
            )

    # Deterministic train / validation split
    rng = np.random.default_rng(eff_seed)
    indices = np.arange(len(references))
    rng.shuffle(indices)

    val_count = max(1, int(round(len(references) * eff_val_split)))
    if len(references) - val_count < 1:
        val_count = 1
    val_idx = set(indices[:val_count].tolist())
    train_refs = [references[i] for i in range(len(references)) if i not in val_idx]
    val_refs = [references[i] for i in range(len(references)) if i in val_idx]

    ratio_range = tuple(mask_cfg.get("mask_ratio_range", [0.10, 0.30]))
    train_ds = MRIDamageDataset(
        train_refs,
        image_size=image_size,
        mask_ratio_range=(float(ratio_range[0]), float(ratio_range[1])),
        training=True,
        seed=eff_seed,
    )
    val_ds = MRIDamageDataset(
        val_refs,
        image_size=image_size,
        mask_ratio_range=(float(ratio_range[0]), float(ratio_range[1])),
        training=False,
        seed=eff_seed + 1000,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(eff_batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(eff_batch_size, len(val_ds)),
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_model_from_config(config).to(eff_device)
    param_stats = count_parameters(model)
    logger.info(
        "Model UNet2D initialized | Train slices: %d | Val slices: %d | Params: %s",
        len(train_ds),
        len(val_ds),
        f"{param_stats['total_parameters']:,}",
    )

    criterion = CombinedReconstructionLoss(
        l1_weight=float(train_cfg.get("l1_weight", 1.0)),
        masked_l1_weight=float(train_cfg.get("masked_l1_weight", 5.0)),
    )
    optimizer = Adam(
        model.parameters(),
        lr=eff_lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )

    best_val_loss = float("inf")
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    ckpt_prefix = "smoke_test_" if smoke_test else ""
    best_ckpt_path = dirs["checkpoint_dir"] / f"{ckpt_prefix}best_model.pt"
    last_ckpt_path = dirs["checkpoint_dir"] / f"{ckpt_prefix}last_model.pt"

    for epoch in range(1, eff_epochs + 1):
        # ---- Train Epoch ----
        model.train()
        train_totals: List[float] = []
        train_g_l1: List[float] = []
        train_m_l1: List[float] = []

        for batch in train_loader:
            inputs = batch["input"].to(eff_device)
            targets = batch["target"].to(eff_device)
            masks = batch["mask"].to(eff_device)

            optimizer.zero_grad()
            preds = model(inputs)
            loss, comps = criterion.compute_components(preds, targets, masks)
            loss.backward()
            optimizer.step()

            train_totals.append(comps["total_loss"])
            train_g_l1.append(comps["global_l1"])
            train_m_l1.append(comps["masked_l1"])

        # ---- Validation Epoch ----
        model.eval()
        val_totals: List[float] = []
        val_g_l1: List[float] = []
        val_m_l1: List[float] = []
        val_psnr: List[float] = []
        val_ssim: List[float] = []

        with torch.no_grad():
            for batch in val_loader:
                inputs = batch["input"].to(eff_device)
                targets = batch["target"].to(eff_device)
                masks = batch["mask"].to(eff_device)

                preds = model(inputs)
                _, comps = criterion.compute_components(preds, targets, masks)
                val_totals.append(comps["total_loss"])
                val_g_l1.append(comps["global_l1"])
                val_m_l1.append(comps["masked_l1"])

                pred_np = preds.cpu().numpy()
                tgt_np = targets.cpu().numpy()
                msk_np = masks.cpu().numpy()
                inp_np = inputs.cpu().numpy()
                for b_idx in range(pred_np.shape[0]):
                    composite = np.where(msk_np[b_idx, 0] > 0.5, pred_np[b_idx, 0], inp_np[b_idx, 0])
                    m = evaluate_reconstruction(tgt_np[b_idx, 0], composite, mask=msk_np[b_idx, 0])
                    if np.isfinite(m["psnr"]):
                        val_psnr.append(m["psnr"])
                    val_ssim.append(m["ssim"])

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_totals)),
            "train_global_l1": float(np.mean(train_g_l1)),
            "train_masked_l1": float(np.mean(train_m_l1)),
            "val_loss": float(np.mean(val_totals)),
            "val_global_l1": float(np.mean(val_g_l1)),
            "val_masked_l1": float(np.mean(val_m_l1)),
            "val_psnr": float(np.mean(val_psnr)) if val_psnr else float("nan"),
            "val_ssim": float(np.mean(val_ssim)) if val_ssim else float("nan"),
        }
        history.append(row)

        logger.info(
            "Epoch %03d/%03d | train_loss=%.4f (masked_l1=%.4f) | val_loss=%.4f (masked_l1=%.4f, PSNR=%.2f dB, SSIM=%.4f)",
            epoch,
            eff_epochs,
            row["train_loss"],
            row["train_masked_l1"],
            row["val_loss"],
            row["val_masked_l1"],
            row["val_psnr"] if np.isfinite(row["val_psnr"]) else 0.0,
            row["val_ssim"],
        )

        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": row["train_loss"],
            "val_loss": row["val_loss"],
            "model_config": model.get_model_config(),
            "is_synthetic_smoke": bool(smoke_test),
            "seed": eff_seed,
            "train_slices": len(train_ds),
            "val_slices": len(val_ds),
        }
        torch.save(checkpoint_payload, last_ckpt_path)

        if row["val_loss"] < best_val_loss:
            best_val_loss = row["val_loss"]
            best_epoch = epoch
            torch.save(checkpoint_payload, best_ckpt_path)

    history_df = pd.DataFrame(history)
    history_csv = dirs["reports_dir"] / f"{ckpt_prefix}training_history.csv"
    history_fig = dirs["reports_dir"] / f"{ckpt_prefix}training_curves.png"
    summary_json = dirs["reports_dir"] / f"{ckpt_prefix}training_summary.json"

    history_df.to_csv(history_csv, index=False)
    plot_training_curves(history_df, save_path=history_fig)

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_completed": eff_epochs,
        "device": str(eff_device),
        "train_slices": len(train_ds),
        "val_slices": len(val_ds),
        "is_synthetic_smoke": bool(smoke_test),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history_csv": str(history_csv),
        "history_figure": str(history_fig),
        "model_config": model.get_model_config(),
        "total_parameters": param_stats["total_parameters"],
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Training complete. Best checkpoint (epoch %d): %s", best_epoch, best_ckpt_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SCANSCULPT AI 2D U-Net MRI Reconstruction Model")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Override directory containing MRI slices/volumes")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate for Adam optimizer")
    parser.add_argument("--val-split", type=float, default=None, help="Validation split fraction")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Device preference: auto, cpu, or cuda")
    parser.add_argument("--base-filters", type=int, default=None, help="Base filters in U-Net")
    parser.add_argument("--depth", type=int, default=None, help="U-Net encoder/decoder depth")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run pipeline verification using clearly labeled synthetic phantom slices (NOT real MRI data).",
    )
    parser.add_argument("--smoke-samples", type=int, default=12, help="Number of synthetic phantom slices for smoke test")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        config_path=args.config,
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        val_split=args.val_split,
        seed=args.seed,
        device_pref=args.device,
        smoke_test=args.smoke_test,
        smoke_samples=args.smoke_samples,
        base_filters=args.base_filters,
        depth=args.depth,
    )
