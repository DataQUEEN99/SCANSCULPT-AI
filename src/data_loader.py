"""MRI data loading module supporting PNG, JPG/JPEG, and NIfTI (.nii, .nii.gz) inputs."""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_2D_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SUPPORTED_NIFTI_EXTENSIONS = {".nii", ".nii.gz"}


class DataLoadingError(ValueError):
    """Raised when an input file cannot be loaded or validated as an MRI image."""


@dataclass
class MRILoadResult:
    """Container for a loaded 2D MRI slice and its provenance metadata."""

    image: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _get_extension(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    return Path(lower).suffix


def _read_source_bytes(source: Union[str, Path, bytes, BinaryIO], filename: Optional[str] = None) -> Tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataLoadingError(f"File does not exist: {path}")
        if not path.is_file():
            raise DataLoadingError(f"Path is not a regular file: {path}")
        raw = path.read_bytes()
        resolved_name = filename or path.name
        return raw, resolved_name

    if isinstance(source, bytes):
        if not filename:
            raise DataLoadingError("Filename must be provided when loading raw bytes.")
        return source, filename

    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        raw = source.read()
        resolved_name = filename or getattr(source, "name", None) or "uploaded_input"
        return raw, str(resolved_name)

    raise DataLoadingError(f"Unsupported input source type: {type(source).__name__}")


def _load_nifti_from_bytes(raw_bytes: bytes, ext: str) -> nib.spatialimages.SpatialImage:
    suffix = ".nii.gz" if ext == ".nii.gz" else ".nii"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        img = nib.load(str(tmp_path))
        # Materialize array data before removing temporary file
        _ = img.get_fdata(dtype=np.float32)
        return img
    except Exception as exc:
        raise DataLoadingError(f"Failed to parse NIfTI volume: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def inspect_nifti_volume(
    source: Union[str, Path, bytes, BinaryIO],
    filename: Optional[str] = None,
    axis: int = 2,
) -> Dict[str, Any]:
    """Inspect a NIfTI volume's shape, voxel spacing, and slice count along the chosen axis."""
    raw_bytes, resolved_name = _read_source_bytes(source, filename=filename)
    ext = _get_extension(resolved_name)
    if ext not in SUPPORTED_NIFTI_EXTENSIONS:
        raise DataLoadingError(f"Expected a NIfTI file (.nii or .nii.gz), got '{resolved_name}'.")
    if len(raw_bytes) == 0:
        raise DataLoadingError(f"NIfTI file '{resolved_name}' is empty.")

    nii = _load_nifti_from_bytes(raw_bytes, ext)
    data = nii.get_fdata(dtype=np.float32)
    if data.ndim < 2 or data.ndim > 4:
        raise DataLoadingError(
            f"Unsupported NIfTI dimensionality {data.ndim}D for '{resolved_name}'. Expected 2D, 3D, or 4D."
        )

    if data.ndim == 4:
        # Take first timepoint/modality volume for inspection
        data_3d = data[..., 0]
    elif data.ndim == 2:
        data_3d = data[:, :, np.newaxis]
    else:
        data_3d = data

    if axis < 0 or axis >= 3:
        raise DataLoadingError(f"Invalid slice axis {axis}. Expected 0 (sagittal), 1 (coronal), or 2 (axial).")

    num_slices = int(data_3d.shape[axis])
    zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
    return {
        "filename": Path(resolved_name).name,
        "shape": tuple(int(s) for s in data.shape),
        "num_slices": num_slices,
        "default_slice": num_slices // 2,
        "axis": axis,
        "voxel_spacing": zooms,
        "dtype": str(nii.get_data_dtype()),
    }


def extract_nifti_slice(
    volume: np.ndarray,
    slice_index: Optional[int] = None,
    axis: int = 2,
) -> Tuple[np.ndarray, int, int]:
    """Extract a 2D slice from a 2D/3D/4D NIfTI array along the specified axis."""
    if volume.ndim == 2:
        return volume.astype(np.float32), 0, 1

    if volume.ndim == 4:
        volume = volume[..., 0]

    if volume.ndim != 3:
        raise DataLoadingError(f"Expected 2D, 3D, or 4D NIfTI volume, got shape {volume.shape}.")

    if axis < 0 or axis >= 3:
        raise DataLoadingError(f"Axis must be 0, 1, or 2; got {axis}.")

    num_slices = volume.shape[axis]
    if num_slices == 0:
        raise DataLoadingError("NIfTI volume contains zero slices along the selected axis.")

    idx = num_slices // 2 if slice_index is None else int(slice_index)
    if idx < 0 or idx >= num_slices:
        raise DataLoadingError(
            f"Slice index {idx} out of bounds for axis {axis} with {num_slices} slices."
        )

    if axis == 0:
        slice_2d = volume[idx, :, :]
    elif axis == 1:
        slice_2d = volume[:, idx, :]
    else:
        slice_2d = volume[:, :, idx]

    # Rotate NIfTI axial slice for standard radiological/top-up orientation
    slice_2d = np.rot90(slice_2d, k=1)
    return slice_2d.astype(np.float32), idx, int(num_slices)


def _validate_image_array(arr: np.ndarray, filename: str) -> List[str]:
    warnings: List[str] = []
    if arr.size == 0 or min(arr.shape[:2]) < 16:
        raise DataLoadingError(
            f"Image '{filename}' is too small ({arr.shape}) to be a valid MRI slice (minimum 16x16)."
        )
    if not np.all(np.isfinite(arr)):
        warnings.append("Non-finite values (NaN/Inf) were detected and replaced with 0.")
    finite_arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.ptp(finite_arr)) <= 1e-8:
        warnings.append(
            "Image has near-zero intensity variance (uniform/blank slice); check slice index or input file."
        )
    return warnings


def load_mri_file(
    source: Union[str, Path, bytes, BinaryIO],
    filename: Optional[str] = None,
    slice_index: Optional[int] = None,
    axis: int = 2,
    volume_index: int = 0,
) -> MRILoadResult:
    """Load a PNG, JPG/JPEG, or NIfTI (.nii / .nii.gz) MRI input and return a 2D float32 slice.

    Args:
        source: File path, raw bytes, or binary stream.
        filename: Filename hint required when passing bytes or an unnamed stream.
        slice_index: Slice index for 3D/4D NIfTI volumes (defaults to middle slice).
        axis: Slice axis for NIfTI volumes (0=sagittal, 1=coronal, 2=axial).
        volume_index: Volume index for 4D NIfTI inputs (default 0).

    Returns:
        MRILoadResult containing the 2D float32 image, metadata, and validation warnings.
    """
    raw_bytes, resolved_name = _read_source_bytes(source, filename=filename)
    if len(raw_bytes) == 0:
        raise DataLoadingError(f"Input file '{resolved_name}' is empty.")

    ext = _get_extension(resolved_name)
    warnings: List[str] = []

    if ext in SUPPORTED_NIFTI_EXTENSIONS:
        nii = _load_nifti_from_bytes(raw_bytes, ext)
        vol = nii.get_fdata(dtype=np.float32)
        if vol.ndim < 2 or vol.ndim > 4:
            raise DataLoadingError(
                f"Unsupported NIfTI dimensionality {vol.ndim}D in '{resolved_name}'."
            )
        if vol.ndim == 4:
            if volume_index < 0 or volume_index >= vol.shape[3]:
                raise DataLoadingError(
                    f"4D volume_index {volume_index} out of bounds (0..{vol.shape[3]-1})."
                )
            warnings.append(
                f"4D NIfTI volume detected ({vol.shape}); extracted volume index {volume_index}."
            )
            vol = vol[..., volume_index]

        slice_2d, used_idx, num_slices = extract_nifti_slice(vol, slice_index=slice_index, axis=axis)
        warnings.extend(_validate_image_array(slice_2d, resolved_name))
        slice_2d = np.nan_to_num(slice_2d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
        metadata = {
            "filename": Path(resolved_name).name,
            "file_format": f"NIfTI ({ext})",
            "original_shape": tuple(int(s) for s in nii.shape),
            "slice_shape": tuple(int(s) for s in slice_2d.shape),
            "slice_index": used_idx,
            "num_slices": num_slices,
            "axis": axis,
            "voxel_spacing": zooms,
            "dtype": str(nii.get_data_dtype()),
            "intensity_min": float(np.min(slice_2d)),
            "intensity_max": float(np.max(slice_2d)),
            "intensity_mean": float(np.mean(slice_2d)),
            "intensity_std": float(np.std(slice_2d)),
            "converted_from_color": False,
        }
        return MRILoadResult(image=slice_2d, metadata=metadata, warnings=warnings)

    if ext in SUPPORTED_2D_EXTENSIONS:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                original_mode = pil_img.mode
                orig_size = pil_img.size  # (W, H)
                if original_mode in ("RGB", "RGBA", "P", "CMYK"):
                    arr_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
                    # Check whether channels actually differ (true color image vs grayscale saved as RGB)
                    channel_diff = float(
                        np.max(np.abs(arr_rgb[..., 0] - arr_rgb[..., 1]))
                        + np.max(np.abs(arr_rgb[..., 1] - arr_rgb[..., 2]))
                    )
                    if channel_diff > 1e-3:
                        warnings.append(
                            f"Color image ({original_mode}) detected and converted to luminance grayscale. "
                            "Verify that this input is an authentic grayscale MRI scan rather than an arbitrary photo or screenshot."
                        )
                    else:
                        warnings.append(
                            f"Image stored as {original_mode} with identical channels; converted to 1-channel grayscale."
                        )
                    gray_img = pil_img.convert("L")
                    arr = np.asarray(gray_img, dtype=np.float32)
                elif original_mode in ("L", "I;16", "I", "F"):
                    arr = np.asarray(pil_img, dtype=np.float32)
                else:
                    warnings.append(
                        f"Image mode '{original_mode}' converted to grayscale; verify medical scan provenance."
                    )
                    arr = np.asarray(pil_img.convert("L"), dtype=np.float32)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise DataLoadingError(f"Invalid or corrupted image file '{resolved_name}': {exc}") from exc

        h, w = arr.shape[:2]
        aspect_ratio = max(h, w) / max(1, min(h, w))
        if aspect_ratio > 2.0:
            warnings.append(
                f"Unusual aspect ratio ({w}x{h}) for an axial brain MRI slice; confirm input orientation and cropping."
            )

        warnings.extend(_validate_image_array(arr, resolved_name))
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        metadata = {
            "filename": Path(resolved_name).name,
            "file_format": ext.lstrip(".").upper(),
            "original_shape": (int(h), int(w)),
            "slice_shape": (int(h), int(w)),
            "slice_index": None,
            "num_slices": 1,
            "axis": None,
            "voxel_spacing": None,
            "dtype": original_mode,
            "pil_size": orig_size,
            "intensity_min": float(np.min(arr)),
            "intensity_max": float(np.max(arr)),
            "intensity_mean": float(np.mean(arr)),
            "intensity_std": float(np.std(arr)),
            "converted_from_color": original_mode not in ("L", "I;16", "I", "F"),
        }
        return MRILoadResult(image=arr, metadata=metadata, warnings=warnings)

    raise DataLoadingError(
        f"Unsupported file format for '{resolved_name}'. Supported formats: PNG, JPG/JPEG, NIfTI (.nii, .nii.gz)."
    )
