# Contributing to SCANSCULPT AI

Thank you for your interest in contributing to **SCANSCULPT AI**. Please follow these engineering and scientific standards when submitting pull requests or issues.

## Scientific & Ethical Guardrails
1. **Non-Clinical Prototype:** Never claim clinical validation, diagnostic accuracy, or anatomical recovery of unseen patient pathology.
2. **Ground-Truth Integrity:** Reference metrics (`PSNR`, `SSIM`, `MAE`, `MSE`) must never be computed or displayed when a verified ground-truth image is unavailable.
3. **No Fabricated Results:** Do not check in synthetic smoke-test numbers as real MRI benchmarks. Always distinguish `is_synthetic_smoke` / `is_synthetic` artifacts from real MRI datasets.
4. **No Patient PHI:** Never commit patient-identifiable scans, clinical headers, or sensitive metadata.

## Development Workflow (Windows PowerShell)
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run full automated test suite
.\.venv\Scripts\pytest.exe -v

# Run headless UI check
.\.venv\Scripts\streamlit.exe run app.py --server.headless true
```

## Code Quality Checklist
- Keep modules cohesive and typed (`from __future__ import annotations`).
- Update or add unit tests in `tests/` for any new masking strategy, model configuration, preprocessing step, or metric.
- Keep file paths configurable via `configs/config.yaml` and `src/utils.py`.
- Confirm `pytest -v` passes completely before opening a pull request.
