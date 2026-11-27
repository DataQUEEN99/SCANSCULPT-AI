# SCANSCULPT AI — Technical & Research Project Report

**Project Title:** SCANSCULPT AI — Deep Learning-Based Medical Image Reconstruction and Synthetic MRI Damage Analysis Platform  
**Version:** 1.0.0  
**Date:** November 27, 2026  
**Status:** Complete Software Prototype (Verified with Automated Tests and Synthetic Software Smoke Tests; Real-MRI Training Awaits User-Supplied Dataset)

> **Important Scientific & Clinical Disclaimer:**  
> SCANSCULPT AI is a **research and educational prototype**, not a clinical diagnostic or therapeutic system. Generated intensities inside masked regions are learned statistical estimates conditioned on unmasked surrounding context and **do not recover actual missing patient anatomy or pathology**.

---

## 1. Abstract
SCANSCULPT AI is a modular, reproducible Python and PyTorch research platform designed to evaluate deep learning reconstruction on artificially damaged brain magnetic resonance imaging (MRI) slices. The system provides multi-format neuroimaging ingestion (PNG, JPG/JPEG, NIfTI `.nii`/`.nii.gz`), deterministic `256×256` grayscale `[0, 1]` preprocessing, an artificial MRI damage engine (rectangular, circular, irregular, and multi-region masks) that isolates ground-truth slices, a configurable 2D U-Net trained with a combined global and masked-region L1 objective, reference-guarded quantitative evaluation (`PSNR`, `SSIM`, `MAE`, `MSE`, and masked/unmasked error decomposition), anonymized experiment logging, and a dark-themed 7-page Streamlit workbench. Software correctness was verified across 26+ unit/integration tests and an end-to-end CPU synthetic phantom smoke test; authentic neuroimaging benchmarking awaits user-provided real MRI data (e.g., BraTS) and optional GPU acceleration.

---

## 2. Introduction
In neuroimaging research pipelines, brain MRI acquisitions frequently encounter localized signal dropouts, truncated fields of view, or slice corruption. Before any learned image inpainting or reconstruction model can be studied reliably, researchers require a transparent software sandbox where synthetic degradations are controlled, ground-truth reference images remain strictly isolated from model inputs, and reconstruction fidelity inside damaged regions is measured separately from copied intact context. SCANSCULPT AI addresses this gap by combining PyTorch deep learning workflows with strict scientific guardrails and interactive visual diagnostics.

---

## 3. Problem Statement
Standard image inpainting demos often obscure critical methodological flaws in medical imaging research:
1. Evaluating reconstruction metrics globally without isolating the masked region allows intact copied pixels (`mask == 0`) to artificially inflate PSNR and suppress MAE.
2. Unpaired uploads without ground truth are sometimes evaluated improperly or paired with unverified synthetic outputs.
3. Missing model checkpoints can silently fall back to untrained weights if strict validation is omitted.

SCANSCULPT AI solves these challenges by enforcing ground-truth isolation, masked-region metric decomposition, strict checkpoint compatibility verification, and clear provenance separation between synthetic smoke-test artifacts and real-MRI models.

---

## 4. Research Objectives
1. Implement multi-format MRI loading supporting 2D images (PNG, JPG/JPEG) and 3D/4D NIfTI volumes (`.nii`, `.nii.gz`) with interactive plane and slice selection.
2. Standardize deterministic `256×256` 1-channel grayscale `[0, 1]` preprocessing for both training and inference.
3. Develop a parameterized artificial damage generator supporting rectangular, circular, irregular brush, and multi-region masks (`1 = missing, 0 = known`).
4. Build and train a configurable 2D U-Net (`UNet2D`) taking `[masked_mri, binary_mask]` as a 2-channel input and outputting `[0, 1]` intensities via Sigmoid.
5. Quantify reconstruction quality using PSNR, SSIM, MAE, MSE, and masked/unmasked breakdowns exclusively when ground truth is available.
6. Provide anonymized experiment tracking, context-distance ambiguity mapping, and exportable research reports inside a polished Streamlit dashboard.

---

## 5. Methodology
The experimental workflow proceeds through five deterministic stages:
1. **Ingestion & Provenance Validation (`src/data_loader.py`):** Reads 2D images or NIfTI slices, checks finite values and minimum spatial dimensions (`>=16×16`), and warns explicitly if color RGB inputs are converted to grayscale.
2. **Deterministic Preprocessing (`src/preprocessing.py`):** Converts inputs to `float32` grayscale, resizes to `256×256` (`INTER_AREA` for downsampling, `INTER_LINEAR` for upsampling), and normalizes intensities to `[0.0, 1.0]` with zero-variance safety.
3. **Ground-Truth-Preserving Damage Simulation (`src/masking.py`):** Applies seeded binary masks (`1.0` for damaged pixels, `0.0` for intact context) while returning a separate copy of the original reference slice.
4. **Supervised Training (`train.py`, `src/losses.py`):** Optimizes `UNet2D` with Adam (`lr = 1e-3`, `weight_decay = 1e-5`) using:
   $$\mathcal{L}_{\text{total}} = \lambda_{\text{global}} \cdot \text{MAE}_{\text{global}} + \lambda_{\text{masked}} \cdot \text{MAE}_{\text{masked}}$$
   with default weights $\lambda_{\text{global}} = 1.0$ and $\lambda_{\text{masked}} = 5.0$, keeping the best checkpoint by lowest validation loss.
5. **Composite Reconstruction & Guarded Evaluation (`src/reconstruction.py`, `src/metrics.py`):** Preserves known pixels (`mask == 0`) from the input, fills missing pixels (`mask == 1`) with model predictions, computes a normalized Euclidean distance-to-boundary ambiguity map, and rejects metric computation if `ground_truth is None`.

---

## 6. System Architecture

```mermaid
flowchart TB
    Input["MRI Input: PNG / JPG / NIfTI (.nii, .nii.gz)"] --> Loader["src/data_loader.py: Validation & Slice Extraction"]
    Loader --> Preproc["src/preprocessing.py: 256x256 Grayscale [0,1]"]
    Preproc --> Masking["src/masking.py: Rect / Circular / Irregular / Multi-Region"]
    Preproc -. "Isolated Reference" .-> Eval["src/metrics.py: PSNR, SSIM, MAE, MSE, Masked Error"]
    Masking --> Model["src/model.py: UNet2D (2-ch Input -> Sigmoid 1-ch Output)"]
    Model --> Recon["src/reconstruction.py: Composite Blending & Distance Proxy"]
    Recon --> Eval
    Eval --> Exp["src/experiments.py & app.py: Registry, Heatmaps, Reports"]
```

---

## 7. Dataset Description
SCANSCULPT AI is architected for public brain MRI datasets such as **BraTS (Brain Tumor Segmentation Challenge)** and **IXI**, stored under `data/raw/` or `data/processed/`. Because restricted neuroimaging datasets cannot be redistributed or scraped automatically, users download datasets subject to their respective licenses and data-use agreements.

For automated software verification in environments without local MRI volumes, `train.py --smoke-test` and `evaluate.py --smoke-test` generate procedural ellipsoid brain-like phantoms (`is_synthetic=True`, `is_synthetic_smoke=True`). These synthetic phantoms validate tensor pipelines, optimizer steps, checkpoint serialization, and UI workflows only; they are never presented as biological or clinical MRI findings.

---

## 8. Model Architecture
The reconstruction backbone (`UNet2D` in `src/model.py`) is a configurable 2D U-Net:
- **Input Tensor:** `(B, 2, 256, 256)` concatenating `[masked_mri_1ch, binary_mask_1ch]`.
- **Encoder:** Initial `DoubleConv` (`Conv2d(3×3) -> BatchNorm2d -> ReLU` × 2) followed by `depth - 1` `DownBlock` stages (`MaxPool2d(2) -> DoubleConv`), doubling channels at each scale (`32 -> 64 -> 128 -> 256` for `base_filters=32, depth=4`).
- **Bottleneck:** `DownBlock` expanding to `512` feature channels at `16×16` resolution.
- **Decoder:** `depth` `UpBlock` stages (bilinear upsampling + `1×1` conv or `ConvTranspose2d`, spatial alignment, skip-connection concatenation, `DoubleConv`).
- **Output Head:** `Conv2d(1×1)` + `Sigmoid()` producing `(B, 1, 256, 256)` predictions bounded in `[0, 1]` (`7,240,513` total parameters at default settings).
- **Tensor Validation:** `UNet2D.validate_input` enforces 4D shape, exact `in_channels`, minimum spatial dimensions `>= 2**depth`, and finite values.

---

## 9. Implementation Summary
- **Languages & Frameworks:** Python 3.11.9, PyTorch `2.5.1+cpu`, NumPy, Pandas, OpenCV (`opencv-python-headless`), Pillow, NiBabel, scikit-image, Matplotlib, Plotly, Streamlit, PyYAML, pytest.
- **Dashboard (`app.py`):** 7-page dark-navy research UI (`Overview`, `MRI Upload`, `Damage Simulation`, `AI Reconstruction`, `Evaluation`, `Experiments`, `Research Report`) with CSV, JSON, Markdown, and high-DPI PNG exports.
- **Experiment Management (`src/experiments.py`):** Generates anonymized `EXP-YYYYMMDD-HHMMSS-<HEX>` IDs, strips directory paths to filenames only, and persists run histories to `outputs/reports/experiments_registry.json` and `experiments_registry.csv`.

---

## 10. Evaluation Metrics
| Metric | Scope | Mathematical Role |
| :--- | :--- | :--- |
| **PSNR (dB)** | Global & Masked | Logarithmic ratio of `[0, 1]` signal peak to MSE; higher indicates lower pixel error. |
| **SSIM** | Global Slice | Structural similarity combining luminance, contrast, and local correlation (`[0, 1]`). |
| **MAE** | Global, Masked, Unmasked | Mean L1 intensity error on `[0, 1]`. `masked_mae` isolates `mask == 1` accuracy. |
| **MSE / RMSE** | Global & Masked | Mean squared / root-mean-squared error, sensitive to localized structural outliers. |

---

## 11. Actual Experimental & Verification Results
At submission time, **no real MRI dataset is present in `data/raw/` or `data/processed/`**, so real-MRI benchmark metrics are intentionally **unreported (awaiting dataset training)**.

Verified software execution results observed in this environment:
- **Automated Test Suite (`pytest -v`):** All unit and integration tests pass on Python 3.11.9 (`2.5.1+cpu`).
- **Synthetic Software Smoke Test (`train.py --smoke-test --epochs 2 --batch-size 4 --smoke-samples 8`):** Verified training loop, combined L1 + masked L1 optimization, validation logging, and checkpoint saving (`smoke_test_best_model.pt`, `7,240,513` parameters; synthetic phantom `val_loss = 2.1692`, `val_masked_l1 = 0.3596` at epoch 2).
- **Synthetic Evaluation Smoke Test (`evaluate.py --smoke-test --smoke-samples 4`):** Verified batch inference and CSV/figure export (`Mean PSNR: 21.81 dB`, `Mean SSIM: 0.9439`, `Mean Masked MAE: 0.3132` strictly on 4 synthetic phantoms).
- **Streamlit UI Verification:** Verified all 7 dashboard pages via `streamlit.testing.v1.AppTest` and live headless server startup (`HTTP 200` on `/_stcore/health`).

---

## 12. Limitations
1. **Non-Clinical Research Prototype:** Statistical inpainting cannot recover unseen patient anatomy, lesions, or clinical truth.
2. **Awaiting Real Neuroimaging Training:** Real-MRI reconstruction accuracy requires training on BraTS, IXI, or equivalent datasets.
3. **2D Slice Independence:** Adjacent 3D slices are processed independently rather than via volumetric 3D convolutions.
4. **L1 Smoothing Bias:** Pixel-wise L1 losses favor smooth low-frequency fills over crisp high-frequency textures.
5. **Synthetic Mask Simplification:** Rectangular/circular/brush masks simplify physical MRI acquisition artifacts (e.g., k-space undersampling, motion, susceptibility).

---

## 13. Future Enhancements
- Extend backbone to 3D U-Net, 2.5D multi-slice context, or conditional diffusion/transformer architectures.
- Incorporate perceptual (feature-space) and multi-scale SSIM losses alongside L1 reconstruction loss.
- Add physics-informed k-space undersampling degradation models.
- Implement Monte Carlo Dropout / deep ensemble epistemic uncertainty estimation.

---

## 14. References
1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
2. Menze, B. H., et al. (2015). *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*. IEEE Transactions on Medical Imaging, 34(10), 1993–2024.
3. Bakas, S., et al. (2017). *Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features*. Scientific Data, 4, 170117.
4. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image quality assessment: From error visibility to structural similarity*. IEEE Transactions on Image Processing, 13(4), 600–612.
