"""PyTorch Dataset for paired ground-truth MRI slices and synthetic damage masks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data_loader import SUPPORTED_NIFTI_EXTENSIONS, extract_nifti_slice, load_mri_file
from src.masking import SUPPORTED_MASK_TYPES, apply_mask, generate_mask
from src.preprocessing import preprocess_for_inference, preprocess_for_training


@dataclass
class SliceReference:
    """Reference to either a 2D image file, a specific NIfTI slice, or an in-memory array."""

    source_id: str
    file_path: Optional[Path] = None
    slice_index: Optional[int] = None
    axis: int = 2
    in_memory_slice: Optional[np.ndarray] = None
    is_synthetic: bool = False


def collect_slice_references(
    paths: Sequence[Path],
    axis: int = 2,
    min_foreground_ratio: float = 0.05,
    max_slices_per_volume: int = 24,
) -> List[SliceReference]:
    """Expand 2D image files and 3D NIfTI volumes into a list of informative SliceReferences."""
    refs: List[SliceReference] = []
    for path in sorted(paths):
        lower = path.name.lower()
        if any(lower.endswith(ext) for ext in SUPPORTED_NIFTI_EXTENSIONS):
            nii = nib.load(str(path))
            vol = nii.get_fdata(dtype=np.float32)
            if vol.ndim == 4:
                vol = vol[..., 0]
            if vol.ndim == 2:
                refs.append(SliceReference(source_id=path.name, file_path=path, slice_index=0, axis=axis))
                continue

            num_slices = vol.shape[axis]
            v_min, v_max = float(np.min(vol)), float(np.max(vol))
            threshold = v_min + 0.08 * max(1e-6, v_max - v_min)

            valid_indices: List[int] = []
            for idx in range(num_slices):
                slc, _, _ = extract_nifti_slice(vol, slice_index=idx, axis=axis)
                fg_ratio = float(np.mean(slc > threshold))
                if fg_ratio >= min_foreground_ratio:
                    valid_indices.append(idx)

            if not valid_indices and num_slices > 0:
                valid_indices = [num_slices // 2]

            if len(valid_indices) > max_slices_per_volume:
                step = np.linspace(0, len(valid_indices) - 1, max_slices_per_volume, dtype=int)
                valid_indices = [valid_indices[i] for i in step]

            for idx in valid_indices:
                refs.append(
                    SliceReference(
                        source_id=f"{path.name}#slice{idx}",
                        file_path=path,
                        slice_index=idx,
                        axis=axis,
                    )
                )
        else:
            refs.append(SliceReference(source_id=path.name, file_path=path))
    return refs


class MRIDamageDataset(Dataset):
    """Dataset yielding 2-channel inputs [masked_image, mask] and 1-channel ground truth."""

    def __init__(
        self,
        references: Sequence[SliceReference],
        image_size: int = 256,
        mask_types: Sequence[str] = SUPPORTED_MASK_TYPES,
        mask_ratio_range: Tuple[float, float] = (0.12, 0.30),
        training: bool = True,
        seed: int = 42,
    ) -> None:
        self.references = list(references)
        self.image_size = int(image_size)
        self.mask_types = list(mask_types)
        self.mask_ratio_range = mask_ratio_range
        self.training = bool(training)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.references)

    def _load_raw_slice(self, ref: SliceReference) -> np.ndarray:
        if ref.in_memory_slice is not None:
            return ref.in_memory_slice
        if ref.file_path is None:
            raise ValueError(f"SliceReference '{ref.source_id}' has neither file_path nor in_memory_slice.")
        loaded = load_mri_file(ref.file_path, slice_index=ref.slice_index, axis=ref.axis)
        return loaded.image

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ref = self.references[idx]
        raw_slice = self._load_raw_slice(ref)

        if self.training:
            gt = preprocess_for_training(raw_slice, target_size=self.image_size)
            rng = np.random.default_rng()
            mask_seed = int(rng.integers(0, 2**31 - 1))
        else:
            gt = preprocess_for_inference(raw_slice, target_size=self.image_size)
            rng = np.random.default_rng(self.seed + idx)
            mask_seed = self.seed + idx

        mask_type = str(self.mask_types[int(rng.integers(0, len(self.mask_types)))])
        size_frac = float(rng.uniform(self.mask_ratio_range[0], self.mask_ratio_range[1]))
        num_regions = int(rng.integers(2, 4)) if mask_type == "multi_region" else 1

        mask = generate_mask(
            shape=(self.image_size, self.image_size),
            mask_type=mask_type,
            size_frac=size_frac,
            num_regions=num_regions,
            seed=mask_seed,
        )
        masked_img, gt_copy = apply_mask(gt, mask, fill_value=0.0)

        input_arr = np.stack([masked_img, mask], axis=0).astype(np.float32)  # (2, H, W)
        target_arr = gt_copy[np.newaxis, :, :].astype(np.float32)  # (1, H, W)
        mask_arr = mask[np.newaxis, :, :].astype(np.float32)  # (1, H, W)

        return {
            "input": torch.from_numpy(input_arr),
            "target": torch.from_numpy(target_arr),
            "mask": torch.from_numpy(mask_arr),
            "source_id": ref.source_id,
            "mask_type": mask_type,
            "is_synthetic": ref.is_synthetic,
        }
