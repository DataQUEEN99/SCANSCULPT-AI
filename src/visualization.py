"""Publication-quality Matplotlib figures and interactive Plotly charts for SCANSCULPT AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.masking import create_mask_overlay


def _save_fig_if_requested(fig: plt.Figure, save_path: Optional[Union[str, Path]]) -> Optional[Path]:
    if save_path is None:
        return None
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    return out


def plot_comparison_panel(
    ground_truth: np.ndarray,
    masked_input: np.ndarray,
    predicted_raw: np.ndarray,
    composite_reconstructed: np.ndarray,
    mask: np.ndarray,
    title: str = "MRI Damage Simulation & U-Net Reconstruction Comparison",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Create a 5-panel publication-quality figure comparing Ground Truth, Mask Overlay,
    Masked Input, Raw Prediction, and Final Composite Reconstruction."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.4), facecolor="#0E1117")
    overlay = create_mask_overlay(ground_truth, mask)
    cov_pct = float(100.0 * np.mean(mask > 0.5))

    panels = [
        ("1. Ground Truth MRI\n(Original Reference)", ground_truth, "gray"),
        (f"2. Simulated Damage Overlay\n(Mask Coverage: {cov_pct:.1f}%)", overlay, None),
        ("3. Masked Model Input\n(Zero-Filled Region)", masked_input, "gray"),
        ("4. Raw U-Net Prediction\n(Normalized [0, 1])", predicted_raw, "gray"),
        ("5. Final Composite\n(Known + Predicted)", composite_reconstructed, "gray"),
    ]

    for ax, (panel_title, img_data, cmap) in zip(axes, panels):
        ax.set_facecolor("#0E1117")
        if cmap is None:
            ax.imshow(img_data)
        else:
            ax.imshow(np.clip(img_data, 0.0, 1.0), cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(panel_title, color="#F8FAFC", fontsize=10, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")

    fig.suptitle(title, color="#38BDF8", fontsize=13, fontweight="bold", y=1.02)
    fig.text(
        0.5,
        -0.03,
        "Research Prototype Notice: Generated pixels inside the masked region are statistical model estimates and do not recover real missing anatomy.",
        ha="center",
        color="#94A3B8",
        fontsize=8.5,
        style="italic",
    )
    plt.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_ground_truth_vs_prediction(
    ground_truth: np.ndarray,
    predicted_raw: np.ndarray,
    composite_reconstructed: np.ndarray,
    metrics: Optional[Dict[str, Any]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Create a focused comparison of Ground Truth, Raw Prediction, and Composite."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor="#0E1117")
    items = [
        ("Ground Truth Reference\n(Normalized [0, 1])", ground_truth),
        ("Raw Model Output\n(Full-Slice Prediction)", predicted_raw),
        ("Final Composite Output\n(Preserved Context + Infill)", composite_reconstructed),
    ]
    for ax, (t, arr) in zip(axes, items):
        ax.imshow(np.clip(arr, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(t, color="#F8FAFC", fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    subtitle = "Ground Truth vs. U-Net Reconstruction"
    if metrics:
        psnr_str = f"{metrics['psnr']:.2f} dB" if np.isfinite(metrics.get("psnr", np.nan)) else "Inf dB"
        subtitle += (
            f"  |  PSNR: {psnr_str}  •  SSIM: {metrics.get('ssim', 0.0):.4f}"
            f"  •  Masked MAE: {metrics.get('masked_mae', metrics.get('mae', 0.0)):.4f}"
        )
    fig.suptitle(subtitle, color="#38BDF8", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_difference_heatmap(
    ground_truth: np.ndarray,
    reconstructed: np.ndarray,
    mask: Optional[np.ndarray] = None,
    title: str = "Absolute Reconstruction Error Heatmap |Reconstructed - Ground Truth|",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Render an absolute intensity error heatmap with colorbar and optional mask outline."""
    abs_err = np.abs(np.asarray(reconstructed, dtype=np.float32) - np.asarray(ground_truth, dtype=np.float32))
    fig, ax = plt.subplots(figsize=(6.2, 5.4), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")

    vmax = max(0.05, float(np.percentile(abs_err, 99.5)))
    im = ax.imshow(abs_err, cmap="inferno", vmin=0.0, vmax=vmax)

    if mask is not None:
        ax.contour(
            (mask > 0.5).astype(np.float32),
            levels=[0.5],
            colors=["#38BDF8"],
            linewidths=1.2,
            linestyles="--",
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Absolute Error (Normalized Intensity [0, 1])", color="#E2E8F0", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E2E8F0")

    ax.set_title(title, color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xlabel("X Pixel Coordinate (px)", color="#CBD5E1", fontsize=9)
    ax.set_ylabel("Y Pixel Coordinate (px)", color="#CBD5E1", fontsize=9)
    ax.tick_params(colors="#94A3B8")
    plt.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_training_curves(
    history: Union[pd.DataFrame, Sequence[Dict[str, Any]]],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot Training and Validation loss curves across epochs."""
    df = history if isinstance(history, pd.DataFrame) else pd.DataFrame(list(history))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor="#0E1117")

    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")
        ax.tick_params(colors="#CBD5E1")
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")

    if not df.empty and "epoch" in df.columns:
        axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train Combined Loss", color="#38BDF8", linewidth=2)
        axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val Combined Loss", color="#F472B6", linewidth=2)
        axes[0].set_title("Combined Reconstruction Loss", color="#F8FAFC", fontweight="bold")
        axes[0].set_xlabel("Epoch", color="#CBD5E1")
        axes[0].set_ylabel("Loss (Weighted L1)", color="#CBD5E1")
        axes[0].legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC")

        if "train_masked_l1" in df.columns and "val_masked_l1" in df.columns:
            axes[1].plot(df["epoch"], df["train_masked_l1"], marker="o", label="Train Masked L1", color="#34D399", linewidth=2)
            axes[1].plot(df["epoch"], df["val_masked_l1"], marker="s", label="Val Masked L1", color="#FBBF24", linewidth=2)
            axes[1].set_title("Masked-Region L1 Error", color="#F8FAFC", fontweight="bold")
            axes[1].set_xlabel("Epoch", color="#CBD5E1")
            axes[1].set_ylabel("MAE Inside Mask ([0, 1])", color="#CBD5E1")
            axes[1].legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC")

    fig.suptitle("SCANSCULPT AI — Training & Validation Optimization Curves", color="#38BDF8", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_evaluation_bars(
    metrics: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Create PSNR/SSIM and Masked vs Unmasked Error comparison bar charts."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="#0E1117")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="#64748B")
        ax.tick_params(colors="#CBD5E1")

    psnr_val = float(metrics.get("psnr", 0.0))
    psnr_plot = min(psnr_val, 60.0) if np.isfinite(psnr_val) else 60.0
    ssim_pct = float(metrics.get("ssim", 0.0)) * 100.0

    bars1 = axes[0].bar(
        ["PSNR (dB)", "SSIM (%)"],
        [psnr_plot, ssim_pct],
        color=["#38BDF8", "#34D399"],
        width=0.5,
    )
    axes[0].set_title("Perceptual & Structural Fidelity", color="#F8FAFC", fontweight="bold")
    axes[0].set_ylabel("Score (dB / %)", color="#CBD5E1")
    for bar, lbl in zip(bars1, [f"{psnr_val:.2f} dB" if np.isfinite(psnr_val) else "Inf", f"{ssim_pct:.2f}%"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, lbl, ha="center", color="#F8FAFC", fontsize=9)

    err_labels = ["Global MAE", "Masked MAE", "Unmasked MAE", "Masked MSE"]
    err_vals = [
        float(metrics.get("mae", 0.0)),
        float(metrics.get("masked_mae", metrics.get("mae", 0.0))),
        float(metrics.get("unmasked_mae", 0.0)),
        float(metrics.get("masked_mse", metrics.get("mse", 0.0))),
    ]
    bars2 = axes[1].bar(err_labels, err_vals, color=["#818CF8", "#F472B6", "#64748B", "#FB923C"], width=0.55)
    axes[1].set_title("Region-Wise Reconstruction Error", color="#F8FAFC", fontweight="bold")
    axes[1].set_ylabel("Error ([0, 1] Intensity Scale)", color="#CBD5E1")
    for bar, val in zip(bars2, err_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001, f"{val:.4f}", ha="center", color="#F8FAFC", fontsize=8.5)

    plt.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def _safe_hist(ax: plt.Axes, values: np.ndarray, label: str, color: str, alpha: float) -> None:
    if values.size == 0:
        return
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmax - vmin <= 1e-6:
        ax.hist(values, bins=10, range=(max(0.0, vmin - 0.01), vmin + 0.01), alpha=alpha, label=label, color=color, density=True)
    else:
        ax.hist(values, bins=min(40, max(5, values.size // 20)), alpha=alpha, label=label, color=color, density=True)


def plot_error_histogram(
    ground_truth: np.ndarray,
    reconstructed: np.ndarray,
    mask: Optional[np.ndarray] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot pixel-wise absolute error distribution inside masked vs unmasked regions."""
    abs_err = np.abs(np.asarray(reconstructed, dtype=np.float32) - np.asarray(ground_truth, dtype=np.float32))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="#0E1117")
    ax.set_facecolor("#111827")
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")

    if mask is not None:
        bin_mask = mask > 0.5
        _safe_hist(ax, abs_err[~bin_mask], "Unmasked Region (Known Pixels)", "#38BDF8", 0.65)
        _safe_hist(ax, abs_err[bin_mask], "Masked Region (Predicted Pixels)", "#F472B6", 0.75)
    else:
        _safe_hist(ax, abs_err.ravel(), "All Pixels", "#38BDF8", 0.75)

    ax.set_title("Pixel-Wise Absolute Error Distribution", color="#F8FAFC", fontweight="bold")
    ax.set_xlabel("Absolute Error |Reconstructed - Ground Truth| ([0, 1])", color="#CBD5E1")
    ax.set_ylabel("Probability Density", color="#CBD5E1")
    ax.tick_params(colors="#CBD5E1")
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC")
    plt.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


# ---------- Interactive Plotly Charts for Streamlit ----------

def plotly_difference_heatmap(
    ground_truth: np.ndarray,
    reconstructed: np.ndarray,
) -> go.Figure:
    """Interactive Plotly heatmap of |Reconstructed - Ground Truth|."""
    abs_err = np.abs(np.asarray(reconstructed, dtype=np.float32) - np.asarray(ground_truth, dtype=np.float32))
    fig = go.Figure(
        data=go.Heatmap(
            z=np.flipud(abs_err),
            colorscale="Inferno",
            colorbar=dict(title="Abs Error"),
            hovertemplate="x=%{x}, y=%{y}<br>|Error|=%{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Interactive Reconstruction Error Heatmap |Predicted - Ground Truth|",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.8)",
        height=440,
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title="X (px)",
        yaxis_title="Y (px)",
    )
    return fig


def plotly_error_comparison(metrics: Dict[str, Any]) -> go.Figure:
    """Interactive bar chart comparing Global, Masked, and Unmasked errors."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Global Quality (PSNR & SSIM)", "Region Error Breakdown (MAE & MSE)"),
    )
    psnr_val = float(metrics.get("psnr", 0.0))
    psnr_disp = min(psnr_val, 60.0) if np.isfinite(psnr_val) else 60.0
    ssim_pct = float(metrics.get("ssim", 0.0)) * 100.0

    fig.add_trace(
        go.Bar(
            x=["PSNR (dB)", "SSIM (x100 %)"],
            y=[psnr_disp, ssim_pct],
            text=[f"{psnr_val:.2f} dB" if np.isfinite(psnr_val) else "Inf", f"{ssim_pct:.2f}%"],
            textposition="auto",
            marker_color=["#38BDF8", "#34D399"],
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    labels = ["Global MAE", "Masked MAE", "Unmasked MAE", "Global MSE", "Masked MSE"]
    vals = [
        float(metrics.get("mae", 0.0)),
        float(metrics.get("masked_mae", metrics.get("mae", 0.0))),
        float(metrics.get("unmasked_mae", 0.0)),
        float(metrics.get("mse", 0.0)),
        float(metrics.get("masked_mse", metrics.get("mse", 0.0))),
    ]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=vals,
            text=[f"{v:.4f}" for v in vals],
            textposition="auto",
            marker_color=["#818CF8", "#F472B6", "#64748B", "#60A5FA", "#FB923C"],
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.8)",
        height=390,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def plotly_error_histogram(
    ground_truth: np.ndarray,
    reconstructed: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> go.Figure:
    """Interactive Plotly histogram comparing masked vs unmasked error distributions."""
    abs_err = np.abs(np.asarray(reconstructed, dtype=np.float32) - np.asarray(ground_truth, dtype=np.float32))
    fig = go.Figure()
    if mask is not None:
        bin_mask = mask > 0.5
        if np.any(bin_mask):
            fig.add_trace(
                go.Histogram(
                    x=abs_err[bin_mask],
                    name="Masked Region (Predicted)",
                    opacity=0.75,
                    marker_color="#F472B6",
                    nbinsx=40,
                )
            )
        if np.any(~bin_mask):
            fig.add_trace(
                go.Histogram(
                    x=abs_err[~bin_mask],
                    name="Unmasked Region (Known)",
                    opacity=0.60,
                    marker_color="#38BDF8",
                    nbinsx=40,
                )
            )
    else:
        fig.add_trace(go.Histogram(x=abs_err.ravel(), name="All Pixels", marker_color="#38BDF8", nbinsx=40))

    fig.update_layout(
        title="Error Distribution Histogram (Masked vs. Unmasked)",
        barmode="overlay",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.8)",
        xaxis_title="Absolute Error ([0, 1] intensity scale)",
        yaxis_title="Pixel Count",
        height=380,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    return fig


def plotly_training_curves(history: pd.DataFrame) -> go.Figure:
    """Interactive Plotly training & validation loss curves."""
    fig = go.Figure()
    if not history.empty and "epoch" in history.columns:
        fig.add_trace(go.Scatter(x=history["epoch"], y=history["train_loss"], mode="lines+markers", name="Train Loss", line=dict(color="#22D3EE", width=2.5)))
        fig.add_trace(go.Scatter(x=history["epoch"], y=history["val_loss"], mode="lines+markers", name="Val Loss", line=dict(color="#F472B6", width=2.5)))
        if "val_masked_l1" in history.columns:
            fig.add_trace(go.Scatter(x=history["epoch"], y=history["val_masked_l1"], mode="lines+markers", name="Val Masked L1", line=dict(color="#14B8A6", width=2, dash="dot")))
    fig.update_layout(
        title="Training & Validation Loss History",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,20,40,0.85)",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        height=360,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    return fig


def plotly_context_uncertainty(uncertainty_map: np.ndarray) -> go.Figure:
    """Interactive Plotly heatmap of spatial context-distance ambiguity inside the mask."""
    fig = go.Figure(
        data=go.Heatmap(
            z=np.flipud(np.asarray(uncertainty_map, dtype=np.float32)),
            colorscale="Tealrose",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Rel. Ambiguity"),
            hovertemplate="x=%{x}, y=%{y}<br>Context Distance=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Spatial Context-Distance Uncertainty Proxy (0 = Known Pixel, 1 = Deepest Interior)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,20,40,0.85)",
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title="X (px)",
        yaxis_title="Y (px)",
    )
    return fig
