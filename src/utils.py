"""Shared utilities for configuration, reproducibility, device detection, and directory management."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml


RESEARCH_DISCLAIMER = (
    "Research Prototype Only: SCANSCULPT AI is intended solely for algorithmic "
    "reconstruction research and educational evaluation. It is NOT a clinical "
    "diagnostic system. Generated pixels do not recover true missing anatomy."
)


def get_project_root() -> Path:
    """Return the root directory of the SCANSCULPT AI project."""
    return Path(__file__).resolve().parent.parent


def resolve_path(path_value: str | Path, root: Optional[Path] = None) -> Path:
    """Resolve a relative path against the project root or return an absolute path."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    base = root if root is not None else get_project_root()
    return (base / path).resolve()


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration and return a dictionary."""
    if config_path is None:
        cfg_file = get_project_root() / "configs" / "config.yaml"
    else:
        cfg_file = resolve_path(config_path)

    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    return config


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preference: str = "auto") -> torch.device:
    """Select computation device ('cuda', 'mps', or 'cpu') based on availability."""
    pref = (preference or "auto").strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA requested in configuration, but no CUDA GPU is available.")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_directories(config: Dict[str, Any], root: Optional[Path] = None) -> Dict[str, Path]:
    """Ensure all configured data, checkpoint, and output directories exist."""
    paths_cfg = config.get("paths", {})
    resolved: Dict[str, Path] = {}
    default_dirs = {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "sample_dir": "data/sample",
        "checkpoint_dir": "models/checkpoints",
        "reconstructions_dir": "outputs/reconstructions",
        "reports_dir": "outputs/reports",
    }
    for key, fallback in default_dirs.items():
        dir_path = resolve_path(paths_cfg.get(key, fallback), root=root)
        dir_path.mkdir(parents=True, exist_ok=True)
        resolved[key] = dir_path
    return resolved


def setup_logging(
    name: str = "scansculpt",
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Configure and return a clean console/file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def is_supported_mri_file(path: Path) -> bool:
    """Return True if path has a supported image or NIfTI extension."""
    name_lower = path.name.lower()
    return (
        name_lower.endswith(".png")
        or name_lower.endswith(".jpg")
        or name_lower.endswith(".jpeg")
        or name_lower.endswith(".nii")
        or name_lower.endswith(".nii.gz")
    )


def discover_image_files(directory: Path) -> List[Path]:
    """Recursively discover supported MRI image/volume files in a directory."""
    if not directory.exists():
        return []
    files = [
        p
        for p in sorted(directory.rglob("*"))
        if p.is_file() and is_supported_mri_file(p)
    ]
    return files


def inspect_checkpoints(checkpoint_dir: Path) -> List[Dict[str, Any]]:
    """List available PyTorch checkpoints and read lightweight metadata."""
    if not checkpoint_dir.exists():
        return []
    results: List[Dict[str, Any]] = []
    for ckpt_path in sorted(checkpoint_dir.glob("*.pt")) + sorted(checkpoint_dir.glob("*.pth")):
        info: Dict[str, Any] = {
            "name": ckpt_path.name,
            "path": str(ckpt_path),
            "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
            "epoch": None,
            "val_loss": None,
            "is_synthetic_smoke": False,
        }
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                info["epoch"] = payload.get("epoch")
                info["val_loss"] = payload.get("val_loss")
                info["is_synthetic_smoke"] = bool(payload.get("is_synthetic_smoke", False))
                info["model_config"] = payload.get("model_config", {})
        except Exception as exc:  # pragma: no cover - defensive read
            info["load_error"] = str(exc)
        results.append(info)
    return results


def get_dataset_status(config: Dict[str, Any], root: Optional[Path] = None) -> Dict[str, Any]:
    """Summarize files present across raw, processed, and sample directories."""
    dirs = ensure_directories(config, root=root)
    raw_files = discover_image_files(dirs["raw_dir"])
    processed_files = discover_image_files(dirs["processed_dir"])
    sample_files = discover_image_files(dirs["sample_dir"])
    return {
        "raw_count": len(raw_files),
        "processed_count": len(processed_files),
        "sample_count": len(sample_files),
        "raw_files": [str(p) for p in raw_files],
        "processed_files": [str(p) for p in processed_files],
        "sample_files": [str(p) for p in sample_files],
        "has_real_data": (len(raw_files) + len(processed_files)) > 0,
    }


def generate_synthetic_phantom_slice(
    size: int = 256,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a single synthetic brain-like phantom slice in [0, 1] for smoke tests ONLY.

    WARNING: Synthetic phantom images are NOT real MRI scans and must never be used
    to draw scientific or clinical conclusions.
    """
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:size, :size]
    cy, cx = size / 2.0, size / 2.0

    # Outer skull/head ellipse
    rx = size * rng.uniform(0.34, 0.38)
    ry = size * rng.uniform(0.40, 0.44)
    head = (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) <= 1.0

    # Brain parenchyma
    brain_rx = rx * 0.88
    brain_ry = ry * 0.88
    brain = (((x - cx) / brain_rx) ** 2 + ((y - cy) / brain_ry) ** 2) <= 1.0

    # Ventricles (darker butterfly-like interior)
    vent_l = (((x - (cx - size * 0.06)) / (size * 0.045)) ** 2 + ((y - cy) / (size * 0.11)) ** 2) <= 1.0
    vent_r = (((x - (cx + size * 0.06)) / (size * 0.045)) ** 2 + ((y - cy) / (size * 0.11)) ** 2) <= 1.0
    ventricles = vent_l | vent_r

    # Synthetic structural variation (gyri-like sinusoidal texture + focal blob)
    yy, xx = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size), indexing="ij")
    freq = rng.uniform(6.0, 10.0)
    phase = rng.uniform(0, 2 * np.pi)
    texture = 0.08 * np.sin(freq * xx + phase) * np.cos(freq * yy - phase)

    img = np.zeros((size, size), dtype=np.float32)
    img[head] = 0.25  # skull / outer rim
    img[brain] = 0.65 + texture[brain]
    img[ventricles] = 0.18

    # Optional smooth cortical intensity blob
    bx = cx + rng.uniform(-0.15, 0.15) * size
    by = cy + rng.uniform(-0.18, 0.18) * size
    br = size * rng.uniform(0.05, 0.09)
    blob = np.exp(-(((x - bx) ** 2 + (y - by) ** 2) / (2.0 * br ** 2)))
    img = img + (0.18 * blob * brain)

    # Mild Gaussian Rician-like noise inside foreground
    noise = rng.normal(0.0, 0.015, size=(size, size)).astype(np.float32)
    img = np.where(head, img + noise, 0.0)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def create_gitkeep_placeholders(root: Optional[Path] = None) -> None:
    """Create .gitkeep files in empty data/models/outputs subdirectories."""
    base = root if root is not None else get_project_root()
    subdirs = [
        "data/raw",
        "data/processed",
        "data/sample",
        "models/checkpoints",
        "outputs/reconstructions",
        "outputs/reports",
    ]
    for rel in subdirs:
        d = base / rel
        d.mkdir(parents=True, exist_ok=True)
        gitkeep = d / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.write_text("", encoding="utf-8")
