"""Model checkpoint loading, compatibility validation, and MRI reconstruction inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch

from src.model import UNet2D
from src.preprocessing import ensure_2d_grayscale, prepare_model_inputs
from src.utils import get_device, set_seed


class CheckpointNotFoundError(FileNotFoundError):
    """Raised when a requested model checkpoint is missing."""


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint file is malformed or incompatible with UNet2D."""


@dataclass
class ReconstructionResult:
    """Outputs of a single-slice MRI reconstruction run."""

    masked_input: np.ndarray
    binary_mask: np.ndarray
    predicted_raw: np.ndarray
    composite_reconstructed: np.ndarray
    context_distance_uncertainty: np.ndarray
    checkpoint_metadata: Dict[str, Any] = field(default_factory=dict)
    reproducibility_info: Dict[str, Any] = field(default_factory=dict)
    saved_path: Optional[Path] = None


def build_missing_checkpoint_message(checkpoint_path: Path) -> str:
    """Return actionable setup instructions when no trained checkpoint is found."""
    return (
        f"Model checkpoint not found at '{checkpoint_path}'.\n"
        "SCANSCULPT AI never substitutes an untrained random model for a missing checkpoint.\n"
        "To train a model before running inference:\n"
        "  1. Place MRI slices (.png/.jpg/.nii/.nii.gz) in data/raw/ or data/processed/.\n"
        "  2. Run training: python train.py --epochs 20 --batch-size 8\n"
        "  3. Or verify the software pipeline with synthetic phantom data (NOT real MRI):\n"
        "     python train.py --smoke-test --epochs 2\n"
    )


def verify_checkpoint_compatibility(
    checkpoint_path: Union[str, Path],
    expected_in_channels: Optional[int] = None,
    expected_out_channels: Optional[int] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Inspect a checkpoint file and verify UNet2D architecture and weight compatibility."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        return False, build_missing_checkpoint_message(ckpt_path), {}

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, f"Failed to read checkpoint '{ckpt_path}': {exc}", {}

    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        return (
            False,
            f"Malformed checkpoint '{ckpt_path}': missing 'model_state_dict'.",
            {},
        )

    m_cfg = payload.get("model_config", {})
    in_ch = int(m_cfg.get("in_channels", 2))
    out_ch = int(m_cfg.get("out_channels", 1))
    if expected_in_channels is not None and in_ch != int(expected_in_channels):
        return (
            False,
            f"Checkpoint input channels ({in_ch}) do not match expected ({expected_in_channels}).",
            {},
        )
    if expected_out_channels is not None and out_ch != int(expected_out_channels):
        return (
            False,
            f"Checkpoint output channels ({out_ch}) do not match expected ({expected_out_channels}).",
            {},
        )

    try:
        model = UNet2D(
            in_channels=in_ch,
            out_channels=out_ch,
            base_filters=int(m_cfg.get("base_filters", 32)),
            depth=int(m_cfg.get("depth", 4)),
            bilinear=bool(m_cfg.get("bilinear", True)),
            use_batchnorm=bool(m_cfg.get("use_batchnorm", True)),
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        return False, f"Incompatible state_dict in '{ckpt_path.name}': {exc}", {}

    meta = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_name": ckpt_path.name,
        "epoch": payload.get("epoch"),
        "val_loss": payload.get("val_loss"),
        "train_loss": payload.get("train_loss"),
        "is_synthetic_smoke": bool(payload.get("is_synthetic_smoke", False)),
        "model_config": model.get_model_config(),
    }
    return True, f"Checkpoint '{ckpt_path.name}' is compatible with UNet2D.", meta


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[torch.device] = None,
    expected_in_channels: Optional[int] = None,
) -> Tuple[UNet2D, Dict[str, Any], torch.device]:
    """Load and verify a trained UNet2D model and metadata from a checkpoint file."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise CheckpointNotFoundError(build_missing_checkpoint_message(ckpt_path))

    ok, msg, meta = verify_checkpoint_compatibility(
        ckpt_path,
        expected_in_channels=expected_in_channels,
    )
    if not ok:
        raise CheckpointCompatibilityError(msg)

    resolved_device = device if device is not None else get_device("auto")
    payload = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
    m_cfg = meta["model_config"]

    model = UNet2D(
        in_channels=int(m_cfg["in_channels"]),
        out_channels=int(m_cfg["out_channels"]),
        base_filters=int(m_cfg["base_filters"]),
        depth=int(m_cfg["depth"]),
        bilinear=bool(m_cfg["bilinear"]),
        use_batchnorm=bool(m_cfg["use_batchnorm"]),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(resolved_device)
    model.eval()

    meta["device"] = str(resolved_device)
    return model, meta, resolved_device


def compute_boundary_uncertainty_proxy(mask: np.ndarray) -> np.ndarray:
    """Compute a normalized [0, 1] spatial context-distance ambiguity proxy inside the mask.

    Pixels deeper inside the masked region lie farther from observed unmasked context
    and therefore carry greater structural uncertainty during statistical reconstruction.
    Known pixels (mask == 0) receive 0.0.
    """
    bin_mask = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.uint8)
    if not np.any(bin_mask):
        return np.zeros(bin_mask.shape, dtype=np.float32)

    # Distance from each masked pixel (1) to nearest known pixel (0)
    dist = cv2.distanceTransform(bin_mask, distanceType=cv2.DIST_L2, maskSize=5).astype(np.float32)
    max_dist = float(np.max(dist))
    if max_dist <= 1e-8:
        return np.zeros(bin_mask.shape, dtype=np.float32)
    return np.clip(dist / max_dist, 0.0, 1.0).astype(np.float32)


def save_reconstruction_image(image: np.ndarray, output_path: Union[str, Path]) -> Path:
    """Save a normalized [0, 1] grayscale reconstruction slice as an 8-bit PNG."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    uint8_img = (clipped * 255.0).round().astype(np.uint8)
    Image.fromarray(uint8_img, mode="L").save(out_path)
    return out_path


def reconstruct_slice(
    masked_image: np.ndarray,
    mask: np.ndarray,
    model: Optional[UNet2D] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
    save_path: Optional[Union[str, Path]] = None,
    checkpoint_metadata: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> ReconstructionResult:
    """Reconstruct missing MRI regions deterministically using a trained UNet2D model.

    Combines generated pixels inside `mask == 1` with known pixels from `masked_image` (`mask == 0`).
    """
    set_seed(int(seed))
    ckpt_meta: Dict[str, Any] = dict(checkpoint_metadata or {})
    if model is None:
        if checkpoint_path is None:
            raise CheckpointNotFoundError(
                "Either an instantiated `model` or a valid `checkpoint_path` must be supplied."
            )
        model, loaded_meta, resolved_device = load_model_from_checkpoint(checkpoint_path, device=device)
        ckpt_meta.update(loaded_meta)
    else:
        resolved_device = device if device is not None else next(model.parameters()).device
        model.eval()

    img_2d = np.clip(ensure_2d_grayscale(masked_image), 0.0, 1.0).astype(np.float32)
    bin_mask = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
    if img_2d.shape != bin_mask.shape:
        raise ValueError(f"masked_image shape {img_2d.shape} does not match mask shape {bin_mask.shape}.")

    clean_masked, two_ch_tensor = prepare_model_inputs(img_2d, bin_mask, add_batch_dim=True)
    if getattr(model, "in_channels", 2) == 1:
        model_input = two_ch_tensor[:, :1, :, :].to(resolved_device)
    else:
        model_input = two_ch_tensor.to(resolved_device)

    model.validate_input(model_input)
    with torch.no_grad():
        pred_tensor = model(model_input)

    predicted_raw = np.clip(pred_tensor.squeeze(0).squeeze(0).detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)
    composite = np.where(bin_mask > 0.5, predicted_raw, clean_masked).astype(np.float32)
    uncertainty_map = compute_boundary_uncertainty_proxy(bin_mask)

    saved: Optional[Path] = None
    if save_path is not None:
        saved = save_reconstruction_image(composite, save_path)

    return ReconstructionResult(
        masked_input=clean_masked,
        binary_mask=bin_mask,
        predicted_raw=predicted_raw,
        composite_reconstructed=composite,
        context_distance_uncertainty=uncertainty_map,
        checkpoint_metadata=ckpt_meta,
        reproducibility_info={
            "seed": int(seed),
            "device": str(resolved_device),
            "torch_version": torch.__version__,
            "input_tensor_shape": list(model_input.shape),
        },
        saved_path=saved,
    )
