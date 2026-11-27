"""Anonymized experiment tracking, persistence, comparison, and research report generation."""

from __future__ import annotations

import json
import platform
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.utils import RESEARCH_DISCLAIMER


REGISTRY_JSON_NAME = "experiments_registry.json"
REGISTRY_CSV_NAME = "experiments_registry.csv"


@dataclass
class ExperimentRecord:
    """Anonymized, reproducible record of a SCANSCULPT AI reconstruction experiment.

    Never stores patient names, dates of birth, MRNs, or sensitive clinical PHI.
    """

    experiment_id: str
    experiment_name: str
    created_at_utc: str
    input_summary: Dict[str, Any] = field(default_factory=dict)
    preprocessing_summary: Dict[str, Any] = field(default_factory=dict)
    mask_summary: Dict[str, Any] = field(default_factory=dict)
    model_summary: Dict[str, Any] = field(default_factory=dict)
    metrics_summary: Optional[Dict[str, Any]] = None
    reproducibility: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def generate_anonymized_experiment_id() -> str:
    """Generate a non-identifying anonymized experiment identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"EXP-{stamp}-{suffix}"


def _sanitize_filename(value: Optional[str]) -> str:
    if not value:
        return "anonymous_slice"
    return Path(str(value)).name


def create_experiment_record(
    experiment_name: str,
    image_metadata: Dict[str, Any],
    mask_settings: Dict[str, Any],
    checkpoint_metadata: Dict[str, Any],
    eval_metrics: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    notes: str = "",
) -> ExperimentRecord:
    """Construct a structured, anonymized ExperimentRecord from session artifacts."""
    clean_name = (experiment_name or "").strip() or "Untitled Reconstruction Experiment"
    exp_id = generate_anonymized_experiment_id()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    has_gt = bool(image_metadata.get("has_ground_truth", False))
    sanitized_metrics: Optional[Dict[str, Any]] = None
    if has_gt and eval_metrics is not None:
        sanitized_metrics = {
            k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
            for k, v in eval_metrics.items()
        }

    return ExperimentRecord(
        experiment_id=exp_id,
        experiment_name=clean_name,
        created_at_utc=now_utc,
        input_summary={
            "anonymized_source": _sanitize_filename(image_metadata.get("filename")),
            "file_format": image_metadata.get("file_format", "Unknown"),
            "original_shape": list(image_metadata.get("original_shape", [])),
            "slice_index": image_metadata.get("slice_index"),
            "num_slices": image_metadata.get("num_slices", 1),
            "is_synthetic": bool(image_metadata.get("is_synthetic", False)),
            "has_ground_truth": has_gt,
        },
        preprocessing_summary={
            "target_shape": list(image_metadata.get("preprocessed_shape", [256, 256])),
            "intensity_range": image_metadata.get("preprocessed_range", "[0.0, 1.0]"),
            "grayscale_mode": "1-channel float32",
            "interpolation": "bilinear / area downsampling",
        },
        mask_summary={
            "mask_type": mask_settings.get("mask_type", "unknown"),
            "mask_size": mask_settings.get("mask_size"),
            "center_x": mask_settings.get("center_x"),
            "center_y": mask_settings.get("center_y"),
            "num_regions": mask_settings.get("num_regions"),
            "seed": mask_settings.get("seed"),
            "coverage_percent": mask_settings.get("coverage_percent"),
            "masked_pixels": mask_settings.get("masked_pixels"),
        },
        model_summary={
            "checkpoint_name": checkpoint_metadata.get("checkpoint_name", "None"),
            "architecture": checkpoint_metadata.get("model_config", {}).get("architecture", "UNet2D"),
            "depth": checkpoint_metadata.get("model_config", {}).get("depth"),
            "base_filters": checkpoint_metadata.get("model_config", {}).get("base_filters"),
            "in_channels": checkpoint_metadata.get("model_config", {}).get("in_channels"),
            "out_channels": checkpoint_metadata.get("model_config", {}).get("out_channels"),
            "epoch": checkpoint_metadata.get("epoch"),
            "val_loss": checkpoint_metadata.get("val_loss"),
            "is_synthetic_smoke": bool(checkpoint_metadata.get("is_synthetic_smoke", False)),
            "device": checkpoint_metadata.get("device", "cpu"),
        },
        metrics_summary=sanitized_metrics,
        reproducibility={
            "seed": int(seed),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "platform": platform.system(),
        },
        notes=notes.strip(),
    )


def _record_to_flat_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    inp = rec.get("input_summary", {})
    msk = rec.get("mask_summary", {})
    mdl = rec.get("model_summary", {})
    met = rec.get("metrics_summary") or {}
    rep = rec.get("reproducibility", {})
    return {
        "experiment_id": rec.get("experiment_id"),
        "experiment_name": rec.get("experiment_name"),
        "created_at_utc": rec.get("created_at_utc"),
        "source": inp.get("anonymized_source"),
        "format": inp.get("file_format"),
        "is_synthetic_input": inp.get("is_synthetic"),
        "has_ground_truth": inp.get("has_ground_truth"),
        "mask_type": msk.get("mask_type"),
        "mask_coverage_pct": msk.get("coverage_percent"),
        "checkpoint": mdl.get("checkpoint_name"),
        "is_synthetic_model": mdl.get("is_synthetic_smoke"),
        "psnr_db": met.get("psnr"),
        "ssim": met.get("ssim"),
        "mae": met.get("mae"),
        "mse": met.get("mse"),
        "masked_mae": met.get("masked_mae"),
        "masked_mse": met.get("masked_mse"),
        "unmasked_mae": met.get("unmasked_mae"),
        "seed": rep.get("seed"),
    }


def load_experiments(registry_dir: Path) -> List[Dict[str, Any]]:
    """Load saved experiment records from the JSON registry."""
    json_path = Path(registry_dir) / REGISTRY_JSON_NAME
    if not json_path.exists():
        return []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_experiment(record: ExperimentRecord, registry_dir: Path) -> tuple[Path, Path]:
    """Append an ExperimentRecord to the JSON and CSV registries."""
    reg_dir = Path(registry_dir)
    reg_dir.mkdir(parents=True, exist_ok=True)
    json_path = reg_dir / REGISTRY_JSON_NAME
    csv_path = reg_dir / REGISTRY_CSV_NAME

    existing = load_experiments(reg_dir)
    rec_dict = asdict(record)
    # Replace if same experiment_id already exists, otherwise append
    updated = [r for r in existing if r.get("experiment_id") != record.experiment_id]
    updated.append(rec_dict)

    json_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    df = experiments_to_dataframe(updated)
    df.to_csv(csv_path, index=False)
    return json_path, csv_path


def experiments_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert saved experiment records into a clean comparison DataFrame."""
    if not records:
        return pd.DataFrame()
    rows = [_record_to_flat_row(r) for r in records]
    return pd.DataFrame(rows)


def export_experiment_summary_markdown(
    record: ExperimentRecord | Dict[str, Any],
) -> str:
    """Generate a complete, publication-structured Markdown research report."""
    rec = asdict(record) if isinstance(record, ExperimentRecord) else dict(record)
    inp = rec.get("input_summary", {})
    prep = rec.get("preprocessing_summary", {})
    msk = rec.get("mask_summary", {})
    mdl = rec.get("model_summary", {})
    met = rec.get("metrics_summary")
    rep = rec.get("reproducibility", {})

    is_synth = bool(inp.get("is_synthetic") or mdl.get("is_synthetic_smoke"))
    synth_banner = (
        "> **SYNTHETIC VERIFICATION NOTICE:** This experiment used synthetic phantom data and/or a "
        "synthetic smoke-test checkpoint. Results demonstrate software functionality ONLY and must "
        "not be interpreted as real MRI research findings.\n"
        if is_synth
        else ""
    )

    if met is not None and inp.get("has_ground_truth"):
        psnr_val = met.get("psnr")
        psnr_str = f"{psnr_val:.3f} dB" if isinstance(psnr_val, (int, float)) and np.isfinite(psnr_val) else "Inf dB"
        m_psnr_val = met.get("masked_psnr")
        m_psnr_str = f"{m_psnr_val:.3f} dB" if isinstance(m_psnr_val, (int, float)) and np.isfinite(m_psnr_val) else "Inf dB"
        results_block = f"""| Scope | Metric | Value |
| :--- | :--- | :--- |
| Global Slice | PSNR | {psnr_str} |
| Global Slice | SSIM | {met.get('ssim', 0.0):.5f} |
| Global Slice | MAE | {met.get('mae', 0.0):.5f} |
| Global Slice | MSE | {met.get('mse', 0.0):.6f} |
| Masked Region (`mask == 1`) | Masked MAE | {met.get('masked_mae', 0.0):.5f} |
| Masked Region (`mask == 1`) | Masked MSE | {met.get('masked_mse', 0.0):.6f} |
| Masked Region (`mask == 1`) | Masked PSNR | {m_psnr_str} |
| Unmasked Context (`mask == 0`) | Unmasked MAE | {met.get('unmasked_mae', 0.0):.5f} |"""
    else:
        results_block = (
            "_Reference-based metrics (PSNR, SSIM, MAE, MSE) are **Not Applicable (`N/A`)** because "
            "no ground-truth reference image was available for this unpaired input._"
        )

    return f"""# SCANSCULPT AI — Research Experiment Report

**Project Title:** SCANSCULPT AI — Deep Learning-Based Medical Image Reconstruction and Synthetic MRI Damage Analysis Platform  
**Experiment ID:** `{rec.get('experiment_id')}`  
**Experiment Name:** {rec.get('experiment_name')}  
**Generated (UTC):** {rec.get('created_at_utc')}  

> **Scientific & Ethical Boundary:** {RESEARCH_DISCLAIMER}

{synth_banner}
## 1. Research Objective
Evaluate 2D encoder-decoder U-Net image reconstruction on artificially masked brain MRI slices, isolating error inside synthetic missing regions relative to preserved ground-truth anatomy (when available).

## 2. Input Image Information (Anonymized)
- **Source Identifier:** `{inp.get('anonymized_source', 'N/A')}`
- **File Format:** {inp.get('file_format', 'N/A')}
- **Original Dimensions:** {inp.get('original_shape', 'N/A')}
- **Slice Index / Total Slices:** {inp.get('slice_index')} / {inp.get('num_slices', 1)}
- **Synthetic Input:** {inp.get('is_synthetic', False)}
- **Ground Truth Reference Available:** {inp.get('has_ground_truth', False)}

## 3. Preprocessing Method
- **Target Spatial Resolution:** {prep.get('target_shape', [256, 256])}
- **Intensity Normalization:** {prep.get('intensity_range', '[0.0, 1.0]')}
- **Channel Representation:** {prep.get('grayscale_mode', '1-channel float32')}
- **Resampling:** {prep.get('interpolation', 'bilinear / area downsampling')}

## 4. Artificial Damage Masking Method
- **Mask Pattern:** `{msk.get('mask_type', 'N/A')}`
- **Mask Size Fraction:** {msk.get('mask_size', 'N/A')}
- **Center Coordinates (Normalized X, Y):** ({msk.get('center_x', 'N/A')}, {msk.get('center_y', 'N/A')})
- **Number of Missing Regions:** {msk.get('num_regions', 'N/A')}
- **Mask Coverage:** {msk.get('coverage_percent', 0.0)}% ({msk.get('masked_pixels', 0)} pixels)
- **Mask Seed:** {msk.get('seed', 'N/A')}

## 5. Model Architecture & Checkpoint
- **Architecture:** `{mdl.get('architecture', 'UNet2D')}`
- **Checkpoint Identifier:** `{mdl.get('checkpoint_name', 'N/A')}`
- **Configuration:** `in_channels={mdl.get('in_channels')}`, `out_channels={mdl.get('out_channels')}`, `depth={mdl.get('depth')}`, `base_filters={mdl.get('base_filters')}`
- **Training Epoch / Validation Loss:** {mdl.get('epoch')} / {mdl.get('val_loss')}
- **Synthetic Smoke-Test Checkpoint:** {mdl.get('is_synthetic_smoke', False)}
- **Inference Device:** `{mdl.get('device', 'cpu')}`

## 6. Evaluation Methodology
- **Composite Blending:** Known unmasked pixels (`mask == 0`) are preserved from the input; missing pixels (`mask == 1`) are populated by the U-Net Sigmoid prediction.
- **Error Separation:** Metrics are computed globally across the slice and separately inside the masked region (`mask == 1`) and unmasked context (`mask == 0`).
- **Ground-Truth Guard:** Quantitative metrics are computed strictly when a verified ground-truth reference image is present.

## 7. Results & Quantitative Summary
{results_block}

## 8. Limitations & Ethical Considerations
- **Not a Clinical Diagnostic Tool:** Predicted pixels are statistical approximations conditioned on unmasked context and do not recover true unseen anatomy or pathology.
- **2D Slice Independence:** Adjacent 3D volumetric slices are not modeled jointly.
- **Spatial Context Ambiguity:** Reconstruction uncertainty increases with Euclidean distance from known unmasked boundaries.
- **Synthetic Damage Simplification:** Geometric/irregular masks approximate signal dropout rather than full k-space physics or clinical artifacts.

## 9. Reproducibility Information
- **Random Seed:** {rep.get('seed', 42)}
- **Python Version:** {rep.get('python_version', 'N/A')}
- **PyTorch Version:** {rep.get('torch_version', 'N/A')}
- **Operating System:** {rep.get('platform', 'N/A')}
- **Experiment Notes:** {rec.get('notes') or 'None'}
"""
