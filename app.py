"""SCANSCULPT AI — Medical Image Reconstruction & Synthetic MRI Damage Analysis Platform."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.data_loader import (
    DataLoadingError,
    MRILoadResult,
    inspect_nifti_volume,
    load_mri_file,
)
from src.experiments import (
    create_experiment_record,
    experiments_to_dataframe,
    export_experiment_summary_markdown,
    load_experiments,
    save_experiment,
)
from src.masking import (
    SUPPORTED_MASK_TYPES,
    apply_mask,
    create_mask_overlay,
    generate_mask,
    summarize_mask,
)
from src.metrics import METRIC_EXPLANATIONS, evaluate_reconstruction, metrics_to_dataframe
from src.model import build_model_from_config, count_parameters
from src.preprocessing import preprocess_for_inference
from src.reconstruction import (
    CheckpointCompatibilityError,
    CheckpointNotFoundError,
    build_missing_checkpoint_message,
    load_model_from_checkpoint,
    reconstruct_slice,
    verify_checkpoint_compatibility,
)
from src.utils import (
    RESEARCH_DISCLAIMER,
    discover_image_files,
    ensure_directories,
    generate_synthetic_phantom_slice,
    get_dataset_status,
    get_device,
    inspect_checkpoints,
    load_config,
)
from src.visualization import (
    plot_comparison_panel,
    plot_difference_heatmap,
    plotly_context_uncertainty,
    plotly_difference_heatmap,
    plotly_error_comparison,
    plotly_error_histogram,
    plotly_training_curves,
)


st.set_page_config(
    page_title="SCANSCULPT AI | Medical Image Reconstruction Research Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    code, pre, .mono {
        font-family: 'JetBrains Mono', Consolas, monospace !important;
    }
    .stApp {
        background: radial-gradient(circle at top right, #0D1D36 0%, #060D1A 55%, #040914 100%);
        color: #E2E8F0;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(6, 13, 26, 0.85);
        border-bottom: 1px solid #162844;
    }
    section[data-testid="stSidebar"] {
        background-color: #081224;
        border-right: 1px solid #162844;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #E2E8F0 !important;
    }
    code {
        background-color: #132542 !important;
        color: #5EEAD4 !important;
        border: 1px solid #1E3A5F;
        border-radius: 4px;
        padding: 0.1rem 0.32rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0A162B 0%, #0E223D 55%, #0D3B4C 100%);
        border: 1px solid #1E3A5F;
        border-left: 4px solid #14B8A6;
        border-radius: 12px;
        padding: 1.35rem 1.7rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(2, 8, 23, 0.45);
    }
    .hero-kicker {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #22D3EE;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: #94A3B8;
        margin-top: 0.3rem;
        margin-bottom: 0;
    }
    .disclaimer-box {
        background-color: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 0.72rem 1rem;
        color: #FDE68A;
        font-size: 0.85rem;
        margin-bottom: 1.15rem;
    }
    .metric-card {
        background: linear-gradient(180deg, #0D192E 0%, #0A1426 100%);
        border: 1px solid #1B3150;
        border-top: 2px solid #14B8A6;
        border-radius: 10px;
        padding: 0.95rem 1.05rem;
        text-align: left;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #22D3EE;
        margin: 0;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .pill-ready {
        background-color: rgba(20, 184, 166, 0.15);
        color: #5EEAD4;
        border: 1px solid rgba(20, 184, 166, 0.4);
    }
    .pill-warn {
        background-color: rgba(245, 158, 11, 0.15);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .pill-missing {
        background-color: rgba(239, 68, 68, 0.15);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .sidebar-card {
        background-color: #0D192E;
        border: 1px solid #1B3150;
        border-radius: 8px;
        padding: 0.75rem 0.85rem;
        font-size: 0.82rem;
        margin-top: 0.5rem;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0D9488 0%, #0891B2 100%);
        border: none;
        color: #FFFFFF;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #14B8A6 0%, #06B6D4 100%);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults = {
        "raw_image": None,
        "preprocessed_input": None,
        "ground_truth": None,
        "has_ground_truth": True,
        "is_synthetic_input": False,
        "image_metadata": {},
        "image_warnings": [],
        "mask": None,
        "masked_input": None,
        "mask_settings": {},
        "reconstruction": None,
        "eval_metrics": None,
        "latest_experiment": None,
        "inference_seed": 42,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _metric_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _to_display_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)


def _image_to_png_bytes(img: np.ndarray, is_rgb: bool = False) -> bytes:
    buf = io.BytesIO()
    if is_rgb:
        Image.fromarray(img, mode="RGB").save(buf, format="PNG")
    else:
        Image.fromarray(_to_display_uint8(img), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _render_header() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-kicker">Medical Imaging Reconstruction Research Workbench</div>
            <p class="hero-title">SCANSCULPT AI</p>
            <p class="hero-subtitle">
                Deep Learning-Based Medical Image Reconstruction and Synthetic MRI Damage Analysis Platform
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="disclaimer-box"><strong>Research Boundary Notice:</strong> {RESEARCH_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def _render_overview_page(config: Dict[str, Any], dirs: Dict[str, Path]) -> None:
    st.header("Platform Overview")

    ds_status = get_dataset_status(config)
    checkpoints = inspect_checkpoints(dirs["checkpoint_dir"])
    sample_model = build_model_from_config(config)
    param_info = count_parameters(sample_model)
    m_cfg = config.get("model", {})
    compute_dev = get_device(config.get("training", {}).get("device", "auto"))

    real_ckpts = [c for c in checkpoints if not c.get("is_synthetic_smoke")]
    smoke_ckpts = [c for c in checkpoints if c.get("is_synthetic_smoke")]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card(
            "Model Backbone",
            f"UNet2D (d={m_cfg.get('depth', 4)})",
            f"{m_cfg.get('in_channels', 2)}ch input -> {m_cfg.get('out_channels', 1)}ch Sigmoid",
        )
    with c2:
        _metric_card(
            "Parameters",
            f"{param_info['total_parameters']:,}",
            f"Base filters: {m_cfg.get('base_filters', 32)} | Device: {compute_dev}",
        )
    with c3:
        total_real = ds_status["raw_count"] + ds_status["processed_count"]
        _metric_card(
            "MRI Dataset Files",
            str(total_real),
            f"Raw: {ds_status['raw_count']} | Processed: {ds_status['processed_count']} | Sample: {ds_status['sample_count']}",
        )
    with c4:
        _metric_card(
            "Checkpoints",
            f"{len(real_ckpts)} Real / {len(smoke_ckpts)} Smoke",
            "models/checkpoints/",
        )

    st.markdown("---")
    left, right = st.columns([1.1, 1.0])

    with left:
        st.subheader("End-to-End Reconstruction Architecture")
        st.markdown(
            """
            1. **MRI Ingestion (`src/data_loader.py`)**: Reads PNG, JPG/JPEG, and NIfTI (`.nii`, `.nii.gz`) scans with interactive plane/slice extraction and non-medical RGB warnings.
            2. **Deterministic Preprocessing (`src/preprocessing.py`)**: Resizes slices to `256x256` grayscale and normalizes intensities reproducibly to `[0, 1]`.
            3. **Synthetic Damage Engine (`src/masking.py`)**: Applies rectangular, circular, irregular, or multi-region binary masks (`1 = missing, 0 = known`) while isolating the original ground truth.
            4. **2D U-Net Inference (`src/model.py`, `src/reconstruction.py`)**: Validates 4D tensor dimensions and checkpoint compatibility, predicts missing pixels, and composites known context with generated regions.
            5. **Reference-Guarded Evaluation & Experiments (`src/metrics.py`, `src/experiments.py`)**: Computes PSNR, SSIM, MAE, MSE, and masked-region error strictly when ground truth exists, with anonymized experiment logging.
            """
        )

    with right:
        st.subheader("Model & Dataset Readiness")
        if ds_status["has_real_data"]:
            st.success(f"Detected {total_real} MRI file(s) in `data/raw/` and `data/processed/`.")
        else:
            st.warning(
                "No real MRI dataset files found in `data/raw/` or `data/processed/`. "
                "Place BraTS or local MRI files there to train on real scans, or run "
                "`python train.py --smoke-test --epochs 2` for software pipeline verification."
            )

        if real_ckpts:
            st.markdown('<span class="status-pill pill-ready">Trained Checkpoint Available</span>', unsafe_allow_html=True)
        elif smoke_ckpts:
            st.markdown('<span class="status-pill pill-warn">Synthetic Smoke-Test Checkpoint Only</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-pill pill-missing">Untrained — No Checkpoint Found</span>', unsafe_allow_html=True)

        if checkpoints:
            ckpt_df = pd.DataFrame(
                [
                    {
                        "Checkpoint": c["name"],
                        "Epoch": c.get("epoch"),
                        "Val Loss": round(c["val_loss"], 5) if isinstance(c.get("val_loss"), float) else None,
                        "Size (MB)": c["size_mb"],
                        "Provenance": "Synthetic Smoke-Test" if c.get("is_synthetic_smoke") else "Real-Data Checkpoint",
                    }
                    for c in checkpoints
                ]
            )
            st.dataframe(ckpt_df, width="stretch", hide_index=True)
        else:
            st.info(
                "No checkpoints found in `models/checkpoints/`. SCANSCULPT AI will never substitute "
                "untrained random weights for missing checkpoints."
            )

    st.subheader("Training & Validation Loss Curves")
    real_hist = dirs["reports_dir"] / "training_history.csv"
    smoke_hist = dirs["reports_dir"] / "smoke_test_training_history.csv"
    if real_hist.exists():
        hist_df = pd.read_csv(real_hist)
        st.plotly_chart(plotly_training_curves(hist_df), width="stretch")
    elif smoke_hist.exists():
        st.warning(
            "Displaying **Synthetic Smoke-Test** training history (`smoke_test_training_history.csv`). "
            "This verifies optimizer and validation logging only—not real MRI convergence."
        )
        hist_df = pd.read_csv(smoke_hist)
        st.plotly_chart(plotly_training_curves(hist_df), width="stretch")
    else:
        st.info("No training logs recorded yet. Run `python train.py` to generate training curves.")


def _render_upload_page(config: Dict[str, Any], dirs: Dict[str, Path]) -> None:
    st.header("MRI Upload & Preprocessing")
    image_size = int(config.get("data", {}).get("image_size", 256))

    col_src, col_ref = st.columns([1.25, 1.0])
    with col_src:
        source_mode = st.radio(
            "Input Data Source",
            [
                "Upload MRI File",
                "Select Local Workspace File",
                "Synthetic Illustrative Phantom (Software Test Only)",
            ],
            horizontal=True,
            help="Upload PNG, JPG/JPEG, or NIfTI (.nii, .nii.gz), select a local file, or generate an explicitly labeled synthetic phantom.",
        )
    with col_ref:
        gt_mode = st.radio(
            "Ground-Truth Availability",
            [
                "Intact Reference Slice (Preserve Ground Truth)",
                "Unpaired / Already-Damaged Scan (No Ground Truth)",
            ],
            help="Reference metrics (PSNR, SSIM, MAE, MSE) are computed strictly when an intact ground-truth slice is preserved.",
        )
        has_gt = gt_mode.startswith("Intact")

    loaded_result: Optional[MRILoadResult] = None
    is_synthetic = False

    if source_mode == "Upload MRI File":
        uploaded = st.file_uploader(
            "Upload Brain MRI (PNG, JPG, JPEG, NIfTI .nii / .nii.gz)",
            type=["png", "jpg", "jpeg", "nii", "gz"],
            help="Do not upload files containing personally identifiable patient headers or unanonymized clinical metadata.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            fname = uploaded.name
            lower = fname.lower()
            slice_idx = None
            axis = int(config.get("data", {}).get("nifti_default_axis", 2))

            if lower.endswith(".nii") or lower.endswith(".nii.gz"):
                try:
                    axis_label = st.selectbox(
                        "NIfTI Slice Orientation",
                        ["Axial (axis=2)", "Coronal (axis=1)", "Sagittal (axis=0)"],
                        help="Select anatomical plane for 2D slice extraction.",
                    )
                    axis = {"Axial (axis=2)": 2, "Coronal (axis=1)": 1, "Sagittal (axis=0)": 0}[axis_label]
                    with st.spinner("Inspecting NIfTI volume dimensions..."):
                        vol_info = inspect_nifti_volume(raw_bytes, filename=fname, axis=axis)
                    slice_idx = st.slider(
                        "Interactive Slice Selection",
                        min_value=0,
                        max_value=max(0, vol_info["num_slices"] - 1),
                        value=vol_info["default_slice"],
                        help="Scrub along the selected volume axis.",
                    )
                except DataLoadingError as exc:
                    st.error(f"NIfTI inspection failed: {exc}")
                    return

            try:
                with st.spinner("Loading and validating MRI slice..."):
                    loaded_result = load_mri_file(raw_bytes, filename=fname, slice_index=slice_idx, axis=axis)
            except DataLoadingError as exc:
                st.error(f"Failed to load uploaded file: {exc}")
                return

    elif source_mode == "Select Local Workspace File":
        local_files = (
            discover_image_files(dirs["sample_dir"])
            + discover_image_files(dirs["processed_dir"])
            + discover_image_files(dirs["raw_dir"])
        )
        if not local_files:
            st.info("No local MRI files detected in `data/sample/`, `data/processed/`, or `data/raw/`.")
        else:
            selected_str = st.selectbox("Local MRI File", [str(p) for p in local_files])
            selected_path = Path(selected_str)
            slice_idx = None
            axis = 2
            if selected_path.name.lower().endswith((".nii", ".nii.gz")):
                axis_label = st.selectbox(
                    "NIfTI Slice Orientation",
                    ["Axial (axis=2)", "Coronal (axis=1)", "Sagittal (axis=0)"],
                )
                axis = {"Axial (axis=2)": 2, "Coronal (axis=1)": 1, "Sagittal (axis=0)": 0}[axis_label]
                vol_info = inspect_nifti_volume(selected_path, axis=axis)
                slice_idx = st.slider(
                    "Interactive Slice Selection",
                    min_value=0,
                    max_value=max(0, vol_info["num_slices"] - 1),
                    value=vol_info["default_slice"],
                )
            try:
                with st.spinner("Loading local MRI file..."):
                    loaded_result = load_mri_file(selected_path, slice_index=slice_idx, axis=axis)
            except DataLoadingError as exc:
                st.error(f"Failed to load local file: {exc}")
                return
    else:
        st.warning(
            "Synthetic Illustrative Mode: Generates a procedural ellipsoid brain-like phantom solely for "
            "UI and software verification. Do NOT interpret synthetic phantoms as clinical or biological MRI."
        )
        phantom_seed = st.number_input(
            "Synthetic Phantom Seed",
            min_value=0,
            max_value=99999,
            value=42,
            step=1,
            help="Controls procedural phantom geometry for repeatable smoke testing.",
        )
        if st.button("Generate Synthetic Phantom Slice", type="primary") or st.session_state.get("is_synthetic_input"):
            arr = generate_synthetic_phantom_slice(size=image_size, seed=int(phantom_seed))
            loaded_result = MRILoadResult(
                image=arr,
                metadata={
                    "filename": f"SYNTHETIC_PHANTOM_seed{int(phantom_seed)}.png",
                    "file_format": "SYNTHETIC PHANTOM (NON-CLINICAL)",
                    "original_shape": arr.shape,
                    "slice_shape": arr.shape,
                    "slice_index": None,
                    "num_slices": 1,
                    "voxel_spacing": None,
                    "dtype": "float32",
                    "intensity_min": float(arr.min()),
                    "intensity_max": float(arr.max()),
                    "intensity_mean": float(arr.mean()),
                    "intensity_std": float(arr.std()),
                },
                warnings=["Synthetic phantom slice generated for software verification only."],
            )
            is_synthetic = True

    if loaded_result is not None:
        preprocessed = preprocess_for_inference(loaded_result.image, target_size=image_size)
        st.session_state["raw_image"] = loaded_result.image
        st.session_state["preprocessed_input"] = preprocessed
        st.session_state["ground_truth"] = preprocessed.copy() if has_gt else None
        st.session_state["has_ground_truth"] = has_gt
        st.session_state["is_synthetic_input"] = is_synthetic
        st.session_state["image_metadata"] = {
            **loaded_result.metadata,
            "preprocessed_shape": tuple(preprocessed.shape),
            "preprocessed_range": "[0.0, 1.0]",
            "has_ground_truth": has_gt,
            "is_synthetic": is_synthetic,
        }
        st.session_state["image_warnings"] = loaded_result.warnings
        st.session_state["reconstruction"] = None
        st.session_state["eval_metrics"] = None

    if st.session_state.get("preprocessed_input") is not None:
        img_disp = st.session_state["preprocessed_input"]
        meta = st.session_state["image_metadata"]
        for w in st.session_state.get("image_warnings", []):
            st.warning(w)

        col_img, col_meta = st.columns([1.0, 1.15])
        with col_img:
            caption = (
                f"Preprocessed Slice {meta.get('preprocessed_shape')} | Normalized [0, 1]"
                + (" | Ground Truth Preserved" if meta.get("has_ground_truth") else " | Unpaired (No GT)")
            )
            st.image(_to_display_uint8(img_disp), caption=caption, width="stretch", clamp=True)
        with col_meta:
            st.subheader("Anonymized Input Metadata")
            meta_rows = [
                ("Source Filename", str(meta.get("filename"))),
                ("File Format", str(meta.get("file_format"))),
                ("Original Shape", str(meta.get("original_shape"))),
                ("Preprocessed Shape", str(meta.get("preprocessed_shape"))),
                ("Slice Position", f"{meta.get('slice_index')} / {meta.get('num_slices')}" if meta.get("slice_index") is not None else "Single 2D Slice"),
                ("Voxel Spacing (mm)", str(meta.get("voxel_spacing")) if meta.get("voxel_spacing") else "N/A"),
                ("Raw Intensity Range", f"[{meta.get('intensity_min', 0.0):.4f}, {meta.get('intensity_max', 0.0):.4f}]"),
                ("Raw Mean +/- Std", f"{meta.get('intensity_mean', 0.0):.4f} +/- {meta.get('intensity_std', 0.0):.4f}"),
                ("Ground Truth Mode", "Preserved Reference" if meta.get("has_ground_truth") else "Unavailable (Unpaired)"),
            ]
            st.table(pd.DataFrame(meta_rows, columns=["Property", "Value"]))
    else:
        st.info("Select or upload an MRI slice above to proceed to Damage Simulation.")


def _render_damage_page(config: Dict[str, Any]) -> None:
    st.header("Synthetic MRI Damage Simulation")
    base_img = st.session_state.get("preprocessed_input")
    if base_img is None:
        st.warning("Load an MRI slice in the **MRI Upload** page first.")
        return

    has_gt = bool(st.session_state.get("has_ground_truth", True))
    if not has_gt:
        st.info(
            "Unpaired Input Mode active: the mask below defines the region targeted for reconstruction, "
            "while ground-truth anatomy remains unknown."
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        mask_type = st.selectbox(
            "Masking Strategy",
            list(SUPPORTED_MASK_TYPES),
            index=0,
            help="Choose geometric (rectangular, circular), free-form irregular strokes, or multi-region composite masks.",
        )
        mask_size = st.slider(
            "Mask Size / Coverage Factor",
            min_value=0.05,
            max_value=0.55,
            value=0.25,
            step=0.01,
            help="Controls spatial extent of the simulated missing region.",
        )
    with c2:
        center_x = st.slider(
            "Horizontal Center (X)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.02,
            help="Normalized horizontal center coordinate [0.10 - 0.90].",
        )
        center_y = st.slider(
            "Vertical Center (Y)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.02,
            help="Normalized vertical center coordinate [0.10 - 0.90].",
        )
    with c3:
        num_regions = st.slider(
            "Missing Region Count",
            min_value=1,
            max_value=5,
            value=2 if mask_type == "multi_region" else 1,
            help="Number of distinct missing regions to synthesize.",
        )
        seed = st.number_input(
            "Mask RNG Seed",
            min_value=0,
            max_value=99999,
            value=42,
            step=1,
            help="Fixes stochastic mask generation for reproducible experiments.",
        )

    mask = generate_mask(
        shape=base_img.shape,
        mask_type=mask_type,
        size_frac=float(mask_size),
        center_x=float(center_x),
        center_y=float(center_y),
        num_regions=int(num_regions),
        seed=int(seed),
    )
    masked_img, gt_copy = apply_mask(base_img, mask, fill_value=0.0)
    overlay_rgb = create_mask_overlay(base_img, mask)
    mask_stats = summarize_mask(mask)

    st.session_state["mask"] = mask
    st.session_state["masked_input"] = masked_img
    if has_gt:
        st.session_state["ground_truth"] = gt_copy
    st.session_state["mask_settings"] = {
        "mask_type": mask_type,
        "mask_size": float(mask_size),
        "center_x": float(center_x),
        "center_y": float(center_y),
        "num_regions": int(num_regions),
        "seed": int(seed),
        **mask_stats,
    }
    st.session_state["reconstruction"] = None
    st.session_state["eval_metrics"] = None

    m1, m2, m3 = st.columns(3)
    with m1:
        _metric_card("Mask Pattern", mask_type.replace("_", " ").title(), f"{num_regions} region(s)")
    with m2:
        _metric_card("Masked Fraction", f"{mask_stats['coverage_percent']:.2f}%", f"{int(mask_stats['masked_pixels']):,} missing px")
    with m3:
        _metric_card("Known Context", f"{100.0 - mask_stats['coverage_percent']:.2f}%", f"{int(mask_stats['unmasked_pixels']):,} intact px")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(
            _to_display_uint8(base_img),
            caption="Ground Truth Reference (Preserved Separately)" if has_gt else "Loaded Input Slice",
            width="stretch",
            clamp=True,
        )
    with col2:
        st.image(
            overlay_rgb,
            caption=f"Simulated Damage Overlay ({mask_stats['coverage_percent']:.1f}% masked)",
            width="stretch",
        )
    with col3:
        st.image(
            _to_display_uint8(masked_img),
            caption="Masked Model Input (Zero-Filled Region)",
            width="stretch",
            clamp=True,
        )


def _render_reconstruction_page(config: Dict[str, Any], dirs: Dict[str, Path]) -> None:
    st.header("AI Reconstruction (2D U-Net Inference)")

    masked_img = st.session_state.get("masked_input")
    mask = st.session_state.get("mask")
    if masked_img is None or mask is None:
        st.warning("Configure an artificial damage mask in **Damage Simulation** first.")
        return

    checkpoints = inspect_checkpoints(dirs["checkpoint_dir"])
    if not checkpoints:
        st.markdown('<span class="status-pill pill-missing">Untrained Model State — No Checkpoint Available</span>', unsafe_allow_html=True)
        st.error(build_missing_checkpoint_message(dirs["checkpoint_dir"] / "best_model.pt"))
        return

    ctrl_l, ctrl_r = st.columns([1.4, 0.8])
    with ctrl_l:
        ckpt_names = [c["name"] for c in checkpoints]
        selected_name = st.selectbox(
            "Model Checkpoint",
            ckpt_names,
            help="Select a verified PyTorch UNet2D checkpoint. Real checkpoints and synthetic smoke-test checkpoints are explicitly labeled.",
        )
    with ctrl_r:
        inf_seed = st.number_input(
            "Inference Reproducibility Seed",
            min_value=0,
            max_value=99999,
            value=int(st.session_state.get("inference_seed", 42)),
            step=1,
            help="Fixes PyTorch/NumPy deterministic inference seed.",
        )
        st.session_state["inference_seed"] = int(inf_seed)

    selected_info = next(c for c in checkpoints if c["name"] == selected_name)
    is_compat, compat_msg, compat_meta = verify_checkpoint_compatibility(selected_info["path"])

    if not is_compat:
        st.error(f"Checkpoint compatibility check failed: {compat_msg}")
        return

    if selected_info.get("is_synthetic_smoke"):
        st.markdown('<span class="status-pill pill-warn">Synthetic Smoke-Test Checkpoint</span>', unsafe_allow_html=True)
        st.warning(
            f"`{selected_name}` was trained ONLY on synthetic phantom images to verify code execution. "
            "It is NOT a real MRI model and must not be cited as trained medical reconstruction performance."
        )
    else:
        st.markdown('<span class="status-pill pill-ready">Trained Checkpoint Verified</span>', unsafe_allow_html=True)

    m_cfg = compat_meta.get("model_config", {})
    st.caption(
        f"Compatibility: {compat_msg} | Architecture: {m_cfg.get('architecture')} | "
        f"Depth: {m_cfg.get('depth')} | Base Filters: {m_cfg.get('base_filters')} | "
        f"Input Channels: {m_cfg.get('in_channels')} | Epoch: {compat_meta.get('epoch')}"
    )

    if st.button("Run Reproducible U-Net Reconstruction", type="primary"):
        try:
            with st.spinner("Loading checkpoint, validating tensor dimensions, and running U-Net inference..."):
                model, ckpt_meta, device = load_model_from_checkpoint(selected_info["path"])
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                save_path = dirs["reconstructions_dir"] / f"reconstruction_{timestamp}.png"
                result = reconstruct_slice(
                    masked_image=masked_img,
                    mask=mask,
                    model=model,
                    device=device,
                    save_path=save_path,
                    checkpoint_metadata=ckpt_meta,
                    seed=int(inf_seed),
                )
            st.session_state["reconstruction"] = result
            st.session_state["eval_metrics"] = None
            st.success(
                f"Inference completed on `{device}` | Input tensor `{result.reproducibility_info.get('input_tensor_shape')}` | "
                f"Saved to `{save_path.name}`."
            )
        except (CheckpointNotFoundError, CheckpointCompatibilityError, Exception) as exc:
            st.error(f"Reconstruction failed: {exc}")
            return

    rec = st.session_state.get("reconstruction")
    if rec is None:
        st.info("Click **Run Reproducible U-Net Reconstruction** to execute inference.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(_to_display_uint8(rec.masked_input), caption="Masked Model Input", width="stretch", clamp=True)
    with c2:
        st.image(_to_display_uint8(rec.predicted_raw), caption="Raw U-Net Prediction (Full Slice)", width="stretch", clamp=True)
    with c3:
        st.image(_to_display_uint8(rec.composite_reconstructed), caption="Final Composite (Known + Predicted)", width="stretch", clamp=True)

    # Downloadable output images
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download Masked Input (PNG)",
            data=_image_to_png_bytes(rec.masked_input),
            file_name="scansculpt_masked_input.png",
            mime="image/png",
        )
    with dl2:
        st.download_button(
            "Download Raw Prediction (PNG)",
            data=_image_to_png_bytes(rec.predicted_raw),
            file_name="scansculpt_raw_prediction.png",
            mime="image/png",
        )
    with dl3:
        st.download_button(
            "Download Final Composite (PNG)",
            data=_image_to_png_bytes(rec.composite_reconstructed),
            file_name="scansculpt_composite_reconstructed.png",
            mime="image/png",
        )

    st.markdown("---")
    tab_err, tab_unc = st.tabs(["Difference Heatmap", "Context-Distance Uncertainty & Limitations"])

    gt = st.session_state.get("ground_truth")
    has_gt = bool(st.session_state.get("has_ground_truth")) and gt is not None

    with tab_err:
        if has_gt:
            st.plotly_chart(plotly_difference_heatmap(gt, rec.composite_reconstructed), width="stretch")
        else:
            st.warning(
                "Ground truth is unavailable (Unpaired Upload Mode). Absolute anatomical error cannot be computed; "
                "displaying unmasked context consistency residual only."
            )
            known_residual = np.abs(rec.predicted_raw - rec.masked_input) * (1.0 - rec.binary_mask)
            st.image(
                _to_display_uint8(np.clip(known_residual * 5.0, 0.0, 1.0)),
                caption="Unmasked Context Consistency Residual (5x amplified; masked region excluded)",
                width=360,
                clamp=True,
            )

    with tab_unc:
        st.plotly_chart(plotly_context_uncertainty(rec.context_distance_uncertainty), width="stretch")
        st.info(
            "**Reconstruction Limitations & Ambiguity Interpretation:** Interior pixels farther from known unmasked "
            "boundaries (`Rel. Ambiguity -> 1.0`) depend most heavily on learned global priors rather than local tissue "
            "continuity. Generated pixels are statistical estimates and never confirm missing clinical pathology."
        )


def _render_evaluation_page(config: Dict[str, Any], dirs: Dict[str, Path]) -> None:
    st.header("Quantitative Evaluation & Region Comparison")

    rec = st.session_state.get("reconstruction")
    gt = st.session_state.get("ground_truth")
    has_gt = bool(st.session_state.get("has_ground_truth")) and gt is not None

    if rec is None:
        st.warning("Run reconstruction in **AI Reconstruction** first.")
        return

    if not has_gt:
        st.error(
            "Reference-Based Evaluation Disabled: Ground truth is not available for this unpaired input. "
            "SCANSCULPT AI refuses to report PSNR, SSIM, MAE, or MSE without a verified ground-truth image."
        )
        return

    metrics = evaluate_reconstruction(
        ground_truth=gt,
        reconstructed=rec.composite_reconstructed,
        mask=rec.binary_mask,
        data_range=float(config.get("evaluation", {}).get("data_range", 1.0)),
        ssim_win_size=int(config.get("evaluation", {}).get("ssim_win_size", 7)),
    )
    st.session_state["eval_metrics"] = metrics

    psnr_str = f"{metrics['psnr']:.2f} dB" if np.isfinite(metrics["psnr"]) else "Inf dB"
    m_psnr_str = f"{metrics['masked_psnr']:.2f} dB" if np.isfinite(metrics["masked_psnr"]) else "Inf dB"

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _metric_card("Global PSNR", psnr_str, "Higher is better")
    with c2:
        _metric_card("Global SSIM", f"{metrics['ssim']:.4f}", "Structural similarity [0, 1]")
    with c3:
        _metric_card("Global MAE", f"{metrics['mae']:.4f}", f"Global MSE: {metrics['mse']:.5f}")
    with c4:
        _metric_card("Masked MAE", f"{metrics['masked_mae']:.4f}", f"Masked PSNR: {m_psnr_str}")
    with c5:
        _metric_card("Masked MSE", f"{metrics['masked_mse']:.5f}", f"Unmasked MAE: {metrics['unmasked_mae']:.5f}")

    st.subheader("Region-Wise Comparison Table (Global vs. Masked vs. Unmasked)")
    comp_table = pd.DataFrame(
        [
            {
                "Evaluation Region": "Global Slice (All Pixels)",
                "Pixel Count": int(rec.binary_mask.size),
                "MAE ([0,1])": round(metrics["mae"], 6),
                "MSE ([0,1])": round(metrics["mse"], 6),
                "RMSE ([0,1])": round(metrics["rmse"], 6),
                "PSNR (dB)": psnr_str,
                "SSIM": f"{metrics['ssim']:.5f}",
            },
            {
                "Evaluation Region": "Masked Region (mask == 1, Generated)",
                "Pixel Count": int(metrics["masked_pixels"]),
                "MAE ([0,1])": round(metrics["masked_mae"], 6),
                "MSE ([0,1])": round(metrics["masked_mse"], 6),
                "RMSE ([0,1])": round(metrics["masked_rmse"], 6),
                "PSNR (dB)": m_psnr_str,
                "SSIM": "N/A (non-rectangular ROI)",
            },
            {
                "Evaluation Region": "Unmasked Context (mask == 0, Preserved)",
                "Pixel Count": int(metrics["unmasked_pixels"]),
                "MAE ([0,1])": round(metrics["unmasked_mae"], 6),
                "MSE ([0,1])": round(metrics["unmasked_mse"], 6),
                "RMSE ([0,1])": round(float(np.sqrt(metrics["unmasked_mse"])), 6),
                "PSNR (dB)": "Inf dB (copied context)",
                "SSIM": "N/A (ROI excluded)",
            },
        ]
    )
    st.dataframe(comp_table, width="stretch", hide_index=True)

    chart_l, chart_r = st.columns(2)
    with chart_l:
        st.plotly_chart(plotly_error_comparison(metrics), width="stretch")
    with chart_r:
        st.plotly_chart(plotly_error_histogram(gt, rec.composite_reconstructed, rec.binary_mask), width="stretch")

    with st.expander("Metric Definitions & Mathematical Notes", expanded=False):
        exp_rows = [
            {
                "Metric": k.upper(),
                "Value": f"{metrics[k]:.6f}" if isinstance(metrics.get(k), float) else str(metrics.get(k)),
                "Definition": v,
            }
            for k, v in METRIC_EXPLANATIONS.items()
            if k in metrics
        ]
        st.dataframe(pd.DataFrame(exp_rows), width="stretch", hide_index=True)

    meta = st.session_state.get("image_metadata", {})
    mask_cfg = st.session_state.get("mask_settings", {})
    export_row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": meta.get("filename"),
        "is_synthetic_input": meta.get("is_synthetic", False),
        "checkpoint": rec.checkpoint_metadata.get("checkpoint_name"),
        "is_synthetic_smoke_model": rec.checkpoint_metadata.get("is_synthetic_smoke", False),
        "mask_type": mask_cfg.get("mask_type"),
        "mask_coverage_percent": metrics.get("mask_coverage_percent"),
        **metrics,
    }
    export_df = metrics_to_dataframe(export_row)
    st.download_button(
        label="Download Evaluation Metrics (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="scansculpt_evaluation_metrics.csv",
        mime="text/csv",
    )


def _render_experiments_page(config: Dict[str, Any], dirs: Dict[str, Path]) -> None:
    st.header("Experiment Management (Anonymized Registry)")
    st.caption(
        "Record and compare anonymized reconstruction experiments. Never enter patient names, "
        "medical record numbers, or personally identifiable health information."
    )

    rec = st.session_state.get("reconstruction")
    meta = st.session_state.get("image_metadata", {})
    mask_cfg = st.session_state.get("mask_settings", {})
    gt = st.session_state.get("ground_truth")
    has_gt = bool(st.session_state.get("has_ground_truth")) and gt is not None

    with st.form("experiment_log_form"):
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            exp_name = st.text_input(
                "Experiment Name",
                value=f"{mask_cfg.get('mask_type', 'mask')}_recon_run" if rec is not None else "baseline_experiment",
                help="Descriptive anonymized run title (e.g., brats_t1_rect_25pct).",
            )
        with c2:
            notes = st.text_input(
                "Research Notes (Optional, Non-PHI)",
                placeholder="e.g., Testing central rectangular mask generalization",
            )
        submitted = st.form_submit_button("Save Current Experiment to Registry", type="primary")

        if submitted:
            if rec is None:
                st.error("Complete a reconstruction run before saving an experiment.")
            else:
                metrics = st.session_state.get("eval_metrics")
                if has_gt and metrics is None:
                    metrics = evaluate_reconstruction(gt, rec.composite_reconstructed, mask=rec.binary_mask)
                    st.session_state["eval_metrics"] = metrics

                record = create_experiment_record(
                    experiment_name=exp_name,
                    image_metadata=meta,
                    mask_settings=mask_cfg,
                    checkpoint_metadata=rec.checkpoint_metadata,
                    eval_metrics=metrics if has_gt else None,
                    seed=int(st.session_state.get("inference_seed", 42)),
                    notes=notes,
                )
                json_path, csv_path = save_experiment(record, dirs["reports_dir"])
                st.session_state["latest_experiment"] = record
                st.success(
                    f"Experiment `{record.experiment_id}` recorded in `{json_path.name}` and `{csv_path.name}`."
                )

    st.subheader("Saved Experiment Registry")
    saved_records = load_experiments(dirs["reports_dir"])
    if not saved_records:
        st.info("No experiments recorded yet. Run a reconstruction and save it above to compare runs.")
        return

    df_exp = experiments_to_dataframe(saved_records)
    st.dataframe(df_exp, width="stretch", hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Export Experiment Registry (CSV)",
            data=df_exp.to_csv(index=False).encode("utf-8"),
            file_name="scansculpt_experiments_registry.csv",
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "Export Experiment Registry (JSON)",
            data=json.dumps(saved_records, indent=2).encode("utf-8"),
            file_name="scansculpt_experiments_registry.json",
            mime="application/json",
        )


def _render_report_page(config: Dict[str, Any], dirs: Dict[str, Path]) -> None:
    st.header("Research Report & Publication Export")

    meta = st.session_state.get("image_metadata", {})
    mask_cfg = st.session_state.get("mask_settings", {})
    rec = st.session_state.get("reconstruction")
    gt = st.session_state.get("ground_truth")
    has_gt = bool(st.session_state.get("has_ground_truth")) and gt is not None

    if rec is None:
        st.info("Complete **MRI Upload**, **Damage Simulation**, and **AI Reconstruction** to generate a research report.")
        return

    metrics: Optional[Dict[str, Any]] = st.session_state.get("eval_metrics")
    if has_gt and metrics is None:
        metrics = evaluate_reconstruction(gt, rec.composite_reconstructed, mask=rec.binary_mask)
        st.session_state["eval_metrics"] = metrics

    active_record = st.session_state.get("latest_experiment")
    if active_record is None:
        active_record = create_experiment_record(
            experiment_name=f"Report_{mask_cfg.get('mask_type', 'mask')}",
            image_metadata=meta,
            mask_settings=mask_cfg,
            checkpoint_metadata=rec.checkpoint_metadata,
            eval_metrics=metrics if has_gt else None,
            seed=int(st.session_state.get("inference_seed", 42)),
        )

    report_md = export_experiment_summary_markdown(active_record)
    st.markdown(report_md)

    comp_png_bytes: Optional[bytes] = None
    diff_png_bytes: Optional[bytes] = None

    if has_gt:
        st.subheader("Publication-Quality Figures")
        fig = plot_comparison_panel(
            gt,
            rec.masked_input,
            rec.predicted_raw,
            rec.composite_reconstructed,
            rec.binary_mask,
            title=f"SCANSCULPT AI Comparison — {meta.get('filename', '')}",
        )
        st.pyplot(fig, width="stretch")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        comp_png_bytes = buf.getvalue()
        plt.close(fig)

        diff_fig = plot_difference_heatmap(gt, rec.composite_reconstructed, mask=rec.binary_mask)
        st.pyplot(diff_fig, width="content")
        diff_buf = io.BytesIO()
        diff_fig.savefig(diff_buf, format="png", dpi=200, bbox_inches="tight", facecolor=diff_fig.get_facecolor())
        diff_png_bytes = diff_buf.getvalue()
        plt.close(diff_fig)

    dl1, dl2, dl3, dl4 = st.columns(4)
    with dl1:
        st.download_button(
            "Download Report (Markdown)",
            data=report_md.encode("utf-8"),
            file_name="scansculpt_research_report.md",
            mime="text/markdown",
        )
    with dl2:
        if has_gt and metrics is not None:
            csv_df = metrics_to_dataframe({"experiment_id": active_record.experiment_id, "source": meta.get("filename"), **mask_cfg, **metrics})
            st.download_button(
                "Download Metrics (CSV)",
                data=csv_df.to_csv(index=False).encode("utf-8"),
                file_name="scansculpt_report_metrics.csv",
                mime="text/csv",
            )
    with dl3:
        if comp_png_bytes is not None:
            st.download_button(
                "Download Comparison Figure",
                data=comp_png_bytes,
                file_name="scansculpt_comparison_panel.png",
                mime="image/png",
            )
    with dl4:
        if diff_png_bytes is not None:
            st.download_button(
                "Download Error Heatmap",
                data=diff_png_bytes,
                file_name="scansculpt_error_heatmap.png",
                mime="image/png",
            )


def main() -> None:
    _init_session_state()
    config = load_config()
    dirs = ensure_directories(config)

    with st.sidebar:
        st.markdown("### SCANSCULPT AI")
        st.caption("Medical Image Reconstruction & Synthetic MRI Damage Analysis")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "MRI Upload",
                "Damage Simulation",
                "AI Reconstruction",
                "Evaluation",
                "Experiments",
                "Research Report",
            ],
        )

        mri_loaded = st.session_state.get("preprocessed_input") is not None
        mask_ready = st.session_state.get("mask") is not None
        rec_ready = st.session_state.get("reconstruction") is not None
        gt_label = "Preserved Reference" if st.session_state.get("has_ground_truth") else "Unpaired (No GT)"

        st.markdown(
            f"""
            <div class="sidebar-card">
                <strong>Workflow State</strong><br/>
                1. MRI Slice: <code>{'READY' if mri_loaded else 'PENDING'}</code><br/>
                2. Damage Mask: <code>{'READY' if mask_ready else 'PENDING'}</code><br/>
                3. Reconstruction: <code>{'DONE' if rec_ready else 'PENDING'}</code><br/>
                Reference Mode: <code>{gt_label}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.caption("Research Prototype Only. Not for clinical diagnostic use.")

    _render_header()

    if page == "Overview":
        _render_overview_page(config, dirs)
    elif page == "MRI Upload":
        _render_upload_page(config, dirs)
    elif page == "Damage Simulation":
        _render_damage_page(config)
    elif page == "AI Reconstruction":
        _render_reconstruction_page(config, dirs)
    elif page == "Evaluation":
        _render_evaluation_page(config, dirs)
    elif page == "Experiments":
        _render_experiments_page(config, dirs)
    elif page == "Research Report":
        _render_report_page(config, dirs)


if __name__ == "__main__":
    main()
