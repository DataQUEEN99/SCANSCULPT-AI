<<<<<<< HEAD
# SCANSCULPT AI

**Deep Learning-Based Medical Image Reconstruction and Synthetic MRI Damage Analysis Platform**

> **Important Scientific & Clinical Disclaimer:**  
> SCANSCULPT AI is a **research prototype**, not a clinical diagnostic or therapeutic system. Generated pixels inside masked regions are statistical estimates learned from unmasked context and **do not recover actual missing patient anatomy**. Never use outputs for medical decision-making or claim clinical validation.

---

## 1. Project Overview & Problem Statement

Brain MRI scans in research archives frequently experience localized signal dropouts, field-of-view cropping, or slice corruption. Rigorously benchmarking deep learning reconstruction models requires a reproducible testbed where:

1. Authentic reference MRI slices are isolated separately as **ground truth**.
2. Configurable artificial damage masks (rectangular, circular, irregular, multi-region) are applied reproducibly.
3. A 2D encoder-decoder U-Net predicts missing intensities from `[masked_image, binary_mask]`.
4. Quantitative metrics (**PSNR**, **SSIM**, **MAE**, **MSE**, and **masked-region error**) are computed **strictly** when verified ground truth is available.
5. Anonymized experiments and publication-structured reports are logged without storing any patient-identifying metadata.

---

## 2. Core Capabilities

- **Multi-Format MRI Loading**: Supports **PNG**, **JPG/JPEG**, and **NIfTI** (`.nii`, `.nii.gz`) with interactive axial/coronal/sagittal slice scrubbing, intensity diagnostics, and non-grayscale warnings.
- **Reproducible Preprocessing**: Deterministic `256×256` 1-channel grayscale conversion and `[0, 1]` normalization across training and inference.
- **Artificial Damage Engine**: Rectangular, circular, irregular brush, and multi-region masks (`1 = missing, 0 = known`) with visual boundary overlays.
- **Reliable 2D U-Net Backbone**: Configurable encoder-decoder depth, filter count, BatchNorm + ReLU, skip connections, Sigmoid `[0, 1]` output, input tensor validation, and strict checkpoint compatibility checks.
- **Context-Distance Uncertainty Proxy**: Computes Euclidean distance inside the masked region to the nearest known boundary pixel as an explicit indicator of structural ambiguity.
- **Research-Grade Evaluation & Experiment Registry**: Global vs. Masked vs. Unmasked breakdown, loss curves, error histograms, anonymized experiment registry (`JSON`/`CSV`), and downloadable Markdown/PNG/CSV reports.

---

## 3. System Architecture & Workflow Diagrams

```mermaid
flowchart LR
    A["MRI Input<br/>(PNG / JPG / NIfTI)"] --> B["Data Loader<br/>(Slice & Validation)"]
    B --> C["Preprocessing<br/>(256x256, Grayscale [0,1])"]
    C --> D{"Ground Truth<br/>Available?"}
    D -- "Yes (Reference)" --> E["Preserved Ground Truth"]
    D -- "No (Unpaired)" --> F["GT Guard: Metrics Disabled"]
    C --> G["Masking Engine<br/>(Rect / Circle / Irregular / Multi)"]
    G --> H["2-Channel Input<br/>[Masked MRI, Binary Mask]"]
    H --> I["UNet2D Model<br/>(Encoder-Decoder + Skip Connections)"]
    I --> J["Composite Output<br/>(Known + Predicted Pixels)"]
    E --> K["Evaluation & Heatmaps<br/>(PSNR, SSIM, MAE, MSE, Masked Error)"]
    J --> K
    K --> L["Anonymized Experiment Registry<br/>& Research Report Export"]
```

```text
+-------------------+      +---------------------+      +--------------------------+
|  data/raw/        | ---> | train.py            | ---> | models/checkpoints/      |
|  data/processed/  |      | (Combined L1 +      |      |   best_model.pt          |
+-------------------+      |  Masked L1 Loss)    |      |   last_model.pt          |
                           +---------------------+      +--------------------------+
                                                                     |
                                                                     v
+-------------------+      +---------------------+      +--------------------------+
|  Streamlit UI     | <--- | src/reconstruction  | <--- | Checkpoint Compatibility |
|  app.py (7 Pages) |      | (Deterministic Eval)|      | & Tensor Validation      |
+-------------------+      +---------------------+      +--------------------------+
```

### Project Directory Structure

```text
SCANSCULPT-AI/
├── app.py                              # 7-page dark-navy Streamlit research dashboard
├── train.py                            # PyTorch training pipeline (with --smoke-test mode)
├── evaluate.py                         # Batch evaluation & figure/CSV export CLI
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore
├── configs/
│   └── config.yaml                     # Centralized paths, model, training, and metric settings
├── data/
│   ├── raw/                            # Downloaded real MRI datasets (e.g., BraTS)
│   ├── processed/                      # Optional preprocessed 2D slices
│   └── sample/                         # Optional local sample MRI slices
├── models/
│   └── checkpoints/                    # Saved .pt checkpoints
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # PNG/JPG/NIfTI loader, NIfTI plane/slice inspection
│   ├── preprocessing.py                # Reproducible 256x256 [0,1] normalization & tensor prep
│   ├── masking.py                      # Rectangular, circular, irregular, multi-region masks
│   ├── dataset.py                      # PyTorch Dataset & informative NIfTI slice collector
│   ├── model.py                        # Configurable 2D U-Net with tensor dimension validation
│   ├── losses.py                       # Combined global L1 + masked-region L1 loss
│   ├── reconstruction.py               # Compatibility check, inference, composite & distance proxy
│   ├── metrics.py                      # PSNR, SSIM, MAE, MSE, masked/unmasked error breakdown
│   ├── visualization.py                # Matplotlib publication figures & Plotly dark charts
│   ├── experiments.py                  # Anonymized experiment registry & Markdown report builder
│   └── utils.py                        # Config, seeding, device detection, synthetic smoke helper
├── tests/
│   ├── test_preprocessing.py           # Loading, invalid inputs, normalization, UNet shapes
│   ├── test_masking.py                 # Mask patterns, coverage, GT preservation
│   ├── test_metrics.py                 # PSNR, SSIM, MAE, MSE, masked error & GT guard
│   └── test_experiments_and_reliability.py  # Experiment registry, report export, compatibility
└── outputs/
    ├── reconstructions/                # Saved reconstructed PNG slices
    └── reports/                        # Training curves, evaluation CSVs, experiment registry
```

---

## 4. Installation (Windows PowerShell)

Requires **Python 3.11+**.

```powershell
# 1. Navigate to the project root
cd C:\Users\khush\OneDrive\Desktop\SCANSCULPT-AI

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(For NVIDIA CUDA GPU acceleration, install the matching CUDA PyTorch build from https://pytorch.org/get-started/locally/.)*

---

## 5. Dataset Acquisition & Setup (e.g., BraTS)

SCANSCULPT AI does **not** automatically scrape or bundle restricted clinical datasets. To train on authentic brain MRI volumes:

1. Obtain access to a public neuroimaging dataset under its respective license and terms of use:
   - **BraTS (Brain Tumor Segmentation Challenge)** via Synapse / TCIA / Kaggle (`.nii` / `.nii.gz` T1, T1ce, T2, FLAIR volumes).
   - **IXI Brain Development Dataset** (`.nii.gz` structural MRI volumes).
2. Place downloaded `.nii`, `.nii.gz`, `.png`, or `.jpg` files inside:
   - `data/raw/` (or `data/processed/`)
3. Optional: Place 1–2 representative local test scans in `data/sample/` for interactive UI testing.

---

## 6. Model Training Instructions

### Train on Real MRI Data (`data/raw/` or `data/processed/`)

```powershell
.\.venv\Scripts\python.exe train.py --epochs 20 --batch-size 8 --lr 0.001
```

Key flags:
- `--data-dir <path>`: override MRI input folder
- `--depth 4 --base-filters 32`: configure U-Net capacity
- `--device auto|cpu|cuda`: select CPU or GPU execution
- `--seed 42`: enforce deterministic splits and initialization

### Software Verification Smoke Test (Synthetic Phantoms Only)

When no real MRI dataset is locally present, verify the end-to-end training pipeline using clearly labeled procedural phantom slices:

```powershell
.\.venv\Scripts\python.exe train.py --smoke-test --epochs 2 --batch-size 4 --smoke-samples 8
```

> **Note:** Smoke-test checkpoints (`smoke_test_best_model.pt`) carry `is_synthetic_smoke=True` and must **never** be presented as trained real-MRI performance.

---

## 7. Inference & Batch Evaluation

```powershell
# Evaluate a trained real-MRI checkpoint
.\.venv\Scripts\python.exe evaluate.py --checkpoint models/checkpoints/best_model.pt --mask-type rectangular --mask-size 0.25

# Verify evaluation in synthetic smoke mode
.\.venv\Scripts\python.exe evaluate.py --checkpoint models/checkpoints/smoke_test_best_model.pt --smoke-test --mask-type circular
```

---

## 8. Launching the Streamlit Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Dashboard Pages
1. **Overview**: Model architecture summary, checkpoint readiness badge, dataset counts, and training curves.
2. **MRI Upload**: PNG/JPG/NIfTI ingestion, interactive slice plane/index scrubbing, metadata display, and Reference vs. Unpaired mode.
3. **Damage Simulation**: Rectangular, circular, irregular, and multi-region mask controls with side-by-side ground truth preservation.
4. **AI Reconstruction**: Checkpoint compatibility verification, reproducible inference, downloadable output PNGs, difference heatmap, and context-distance ambiguity map.
5. **Evaluation**: Global vs. Masked vs. Unmasked comparison table, interactive metric charts, error histograms, and CSV export.
6. **Experiments**: Anonymized experiment logger (`EXP-...`), registry table, and CSV/JSON export.
7. **Research Report**: Complete structured report with Markdown, CSV, comparison panel, and heatmap downloads.

---

## 9. Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 10. Evaluation Methodology, Limitations & Ethical Considerations

- **Reference-Guarded Metrics**: PSNR, SSIM, MAE, and MSE are computed exclusively when an intact ground-truth slice is available. Unpaired uploads disable reference metrics cleanly.
- **Masked vs. Unmasked Separation**: Global metrics can look artificially optimistic when 75%+ of pixels are copied intact; SCANSCULPT AI isolates `masked_mae` and `masked_mse` strictly inside `mask == 1`.
- **Non-Clinical Boundary**: Deep neural networks infer plausible textures from training distributions; generated pixels cannot reconstruct true patient-specific lesions or missing anatomy.
- **Privacy & Anonymization**: Experiment registries assign randomized `EXP-...` IDs and strip filesystem paths, avoiding storage of patient-identifying metadata.

---

## 11. Screenshots & Verified Smoke Outputs

### Live Dashboard Overview
![SCANSCULPT AI Dashboard Overview](docs/screenshots/dashboard_overview.png)

### Synthetic Smoke-Test Reconstruction Panel & Error Heatmap
*(Generated strictly from CPU synthetic phantom verification — not real patient MRI.)*

![Synthetic Smoke-Test Comparison Panel](docs/screenshots/smoke_comparison_panel.png)

![Synthetic Smoke-Test Error Heatmap](docs/screenshots/smoke_error_heatmap.png)

![Synthetic Smoke-Test Training Curves](docs/screenshots/smoke_training_curves.png)

---

## 12. Project Report, Contributing & License

- **Full Technical & Research Report:** [docs/SCANSULPT_AI_PROJECT_REPORT.md](docs/SCANSULPT_AI_PROJECT_REPORT.md)
- **Contributing Guidelines:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **License:** [MIT License](LICENSE)

---

## 13. Citation & Dataset Licensing

When using BraTS or similar public neuroimaging benchmarks, cite the original authors and comply with their dataset licenses:
- Menze et al., *"The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)"*, IEEE Transactions on Medical Imaging, 2015.
- Bakas et al., *"Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features"*, Scientific Data, 2017.
=======
# SCANSCULPT-AI
AI-Powered MRI Reconstruction Research Platform
>>>>>>> origin/main
