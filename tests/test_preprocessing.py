"""Tests for MRI data loading, preprocessing, invalid inputs, and 2D U-Net dimensions."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from PIL import Image

from src.data_loader import DataLoadingError, inspect_nifti_volume, load_mri_file
from src.model import UNet2D, count_parameters
from src.preprocessing import (
    normalize_intensity,
    prepare_model_inputs,
    preprocess_for_inference,
    preprocess_for_training,
    resize_mri_slice,
)
from src.reconstruction import CheckpointNotFoundError, load_model_from_checkpoint


def test_load_grayscale_png_and_jpg(tmp_path: Path) -> None:
    arr = np.linspace(0, 255, 128 * 128, dtype=np.uint8).reshape(128, 128)
    png_path = tmp_path / "slice.png"
    jpg_path = tmp_path / "slice.jpg"
    Image.fromarray(arr, mode="L").save(png_path)
    Image.fromarray(arr, mode="L").save(jpg_path)

    res_png = load_mri_file(png_path)
    res_jpg = load_mri_file(jpg_path)

    assert res_png.image.shape == (128, 128)
    assert res_png.image.dtype == np.float32
    assert res_png.metadata["file_format"] == "PNG"
    assert res_jpg.image.shape == (128, 128)
    assert res_jpg.metadata["file_format"] == "JPG"


def test_color_image_triggers_warning(tmp_path: Path) -> None:
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    rgb[..., 1] = 20
    rgb_path = tmp_path / "color.png"
    Image.fromarray(rgb, mode="RGB").save(rgb_path)

    res = load_mri_file(rgb_path)
    assert res.image.shape == (64, 64)
    assert res.metadata["converted_from_color"] is True
    assert any("Color image" in w for w in res.warnings)


def test_load_nifti_3d_volume_and_slice_selection(tmp_path: Path) -> None:
    vol = np.random.default_rng(7).uniform(0, 500, size=(64, 72, 10)).astype(np.float32)
    nii_path = tmp_path / "brain_vol.nii.gz"
    nib.save(nib.Nifti1Image(vol, affine=np.eye(4)), str(nii_path))

    info = inspect_nifti_volume(nii_path, axis=2)
    assert info["num_slices"] == 10
    assert info["default_slice"] == 5

    res = load_mri_file(nii_path, slice_index=3, axis=2)
    assert res.image.ndim == 2
    assert res.metadata["slice_index"] == 3
    assert res.metadata["num_slices"] == 10

    with pytest.raises(DataLoadingError):
        load_mri_file(nii_path, slice_index=99, axis=2)


def test_invalid_file_handling(tmp_path: Path) -> None:
    with pytest.raises(DataLoadingError):
        load_mri_file(tmp_path / "nonexistent.png")

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(DataLoadingError):
        load_mri_file(empty_file)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an mri", encoding="utf-8")
    with pytest.raises(DataLoadingError):
        load_mri_file(bad_ext)

    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"not_valid_png_bytes")
    with pytest.raises(DataLoadingError):
        load_mri_file(corrupt_png)


def test_normalization_and_reproducible_preprocessing() -> None:
    raw = np.array([[10.0, 50.0], [110.0, 210.0]], dtype=np.float32)
    norm = normalize_intensity(raw)
    assert np.isclose(norm.min(), 0.0)
    assert np.isclose(norm.max(), 1.0)

    const = np.full((32, 32), 42.0, dtype=np.float32)
    norm_const = normalize_intensity(const)
    assert np.all(norm_const == 0.0)

    sample = np.random.default_rng(12).uniform(0.0, 1000.0, size=(180, 220)).astype(np.float32)
    p1 = preprocess_for_inference(sample, target_size=256)
    p2 = preprocess_for_inference(sample, target_size=256)
    p_train = preprocess_for_training(sample, target_size=256)

    assert p1.shape == (256, 256)
    assert p1.dtype == np.float32
    assert float(p1.min()) >= 0.0 and float(p1.max()) <= 1.0
    assert np.array_equal(p1, p2)
    assert p_train.shape == (256, 256)

    resized = resize_mri_slice(sample, target_size=256)
    assert resized.shape == (256, 256)


@pytest.mark.parametrize("depth,base_filters,bilinear", [(3, 16, True), (4, 32, False)])
def test_unet2d_input_output_dimensions(depth: int, base_filters: int, bilinear: bool) -> None:
    model = UNet2D(
        in_channels=2,
        out_channels=1,
        base_filters=base_filters,
        depth=depth,
        bilinear=bilinear,
    )
    img = np.random.default_rng(0).uniform(0.0, 1.0, size=(256, 256)).astype(np.float32)
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[80:140, 80:140] = 1.0

    _, inp = prepare_model_inputs(img, mask, add_batch_dim=True)
    assert inp.shape == (1, 2, 256, 256)

    out = model(inp)
    assert out.shape == (1, 1, 256, 256)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert count_parameters(model)["total_parameters"] > 0


def test_missing_checkpoint_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(CheckpointNotFoundError) as exc_info:
        load_model_from_checkpoint(tmp_path / "missing_ckpt.pt")
    assert "train.py" in str(exc_info.value)
