# Image Classification with CIFAR-10

A reproducible, Polars-first computer vision pipeline and CIFAR-10 image classification lab comparing three convolutional neural network paradigms under an identical stratified data split (`45,000` Train / `5,000` Validation / `10,000` Test, `seed=42`) and an equivalent 25-epoch training budget.

## Architecture Overview

The repository enforces a clean boundary between a reusable, dataset-agnostic computer vision engine and the CIFAR-10 assignment layer:

- **`src/vision_core/`** — Dataset-agnostic engine (zero imports from `cifar10_lab`):
  - `runtime.py`: Reproducible RNG seeding, auto compute device resolution (`cuda > mps > cpu`), CUDA-only AMP, DataLoader worker sizing, and hardware snapshots (`HardwareInfo`).
  - `data/`: Polars Parquet ingestion, deterministic per-class stratified train/validation splitting (`seed=42`), on-demand PIL `PolarsImageDataset`, and EDA summary computation.
  - `models/utils.py`: Exact parameter counts, weights-only serialization (`best_weights.pt`), `requires_grad` toggling, and module shape tracing.
  - `training/trainer.py`: Custom multi-stage PyTorch trainer with sample-weighted epoch metrics, `best_val_accuracy` (tie-broken by `val_loss`) checkpointing, per-epoch resume state, and completion markers (`summary.json`).
  - `evaluation/metrics.py`: Full test-set evaluation using reloaded `best_weights.pt`, Macro Precision/Recall/F1, confusion matrix, per-class metrics, and top confused pairs.
  - `visualization/plots.py`: Notebook- and headless-safe Matplotlib/Seaborn plots (`eda_sample_grid.png`, `eda_class_distribution.png`, `learning_curves.png`, `confusion_matrices.png`, `misclassified_best_model.png`).
- **`src/cifar10_lab/`** — CIFAR-10 assignment package built around `vision_core`:
  - `constants.py` & `config.py`: Exact EN/VI 10-class mappings, ImageNet normalization stats, transform documentation, and Pydantic v2 YAML config schemas (`configs/full.yaml`, `configs/smoke.yaml`).
  - `data.py`: HuggingFace `uoft-cs/cifar10` Parquet download/cache (`data/raw/`) and persisted split manifest (`data/splits/cifar10_split_seed42.parquet`).
  - `models/`: Model 01 (`CustomCIFAR10CNN`), Models 02 & 03 (`resnet18`), backbone/head parameter splitting, and unified `build_model` registry.
  - `workflows.py`: Shared orchestration functions (`run_prepare`, `run_eda`, `run_train`, `run_train_all`, `run_evaluate`, `run_compare_and_export`) called by **both** the CLI and the Jupyter notebook to eliminate logic duplication.
  - `colab.py`: Google Colab detection, optional Drive persistence setup, and Markdown hardware summaries.
  - `packager.py` & `cli.py`: Strict ZIP submission builder (`cifar10 pack`) and Typer/Rich CLI (`cifar10`).

## Mandatory Model Scenarios

| ID | Model Key | Architecture & Initialization | Total Params | Weights Size | Training Schedule (`full.yaml`) |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 01 | `custom_cnn` | Custom 4-stage CNN (`Conv2d`/`BN`/`ReLU`/`MaxPool` + `AdaptiveAvgPool2d` + MLP head), random Kaiming init | `1,207,402` | `~4.63 MB` | 1 stage, 25 epochs (`lr=1e-3`, AdamW, Cosine) |
| 02 | `resnet18_scratch` | `torchvision.models.resnet18(weights=None)` with `fc = Linear(512, 10)` | `11,181,642` | `~42.73 MB` | 1 stage, 25 epochs (`lr=1e-3`, AdamW, Cosine) |
| 03 | `resnet18_finetune` | Identical `resnet18` topology initialized with `ResNet18_Weights.IMAGENET1K_V1` | `11,181,642` | `~42.73 MB` | Stage 1: 3 epochs frozen backbone (`head_lr=1e-3`) -> Stage 2: 22 epochs full unfreeze (`backbone_lr=1e-4`, `head_lr=3e-4`) |

## Quickstart (`uv`)

### Prerequisites
- Python `>=3.11,<3.13` (pinned to `3.12` via `.python-version`)
- [`uv`](https://docs.astral.sh/uv/) package manager

### Install Dependencies
Standard PyPI PyTorch wheels are used with zero mandatory `--extra` flags (automatically detects CPU, Apple MPS, or CUDA GPUs at runtime):

```bash
uv sync
```

### Run Code Quality Checks & Tests

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

All tests are offline and use synthetic multi-class Parquet datasets generated on demand in temporary directories.

## CLI Reference (`uv run cifar10 ...`)

### Configuration Presets

| Preset | Path | Resolution | Batch Size | Split / Subsampling | Epochs | Artifacts Dir | Purpose |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **Smoke** | `configs/smoke.yaml` | `64 × 64` | `32` | `400` train / `100` val / `200` test (post-split stratified) | `2` (`1+1`) | `artifacts/smoke` | Fast local CPU verification |
| **Full** | `configs/full.yaml` | `96 × 96` | `64` | `45,000` train / `5,000` val / `10,000` test | `25` (`3+22`) | `artifacts` | Final GPU assignment run |

### Local CPU Smoke Pipeline

```bash
uv run cifar10 prepare --config configs/smoke.yaml
uv run cifar10 eda --config configs/smoke.yaml
uv run cifar10 train --model all --config configs/smoke.yaml
uv run cifar10 eval --model all --config configs/smoke.yaml
uv run cifar10 compare --config configs/smoke.yaml
```

### Full GPU Pipeline

```bash
uv run cifar10 prepare --config configs/full.yaml
uv run cifar10 eda --config configs/full.yaml
uv run cifar10 train --model all --config configs/full.yaml
uv run cifar10 eval --model all --config configs/full.yaml
uv run cifar10 compare --config configs/full.yaml
```

### Available Commands & Options
- `prepare [--config PATH] [--force] [--output-dir PATH]` — Download/cache `uoft-cs/cifar10` Parquet shards and generate the deterministic `seed=42` stratified split manifest.
- `eda [--config PATH] [--output-dir PATH]` — Export Polars EDA tables (`eda_split_counts.csv`, `eda_class_distribution.csv`, `eda_image_stats.json`) and plots (`eda_sample_grid.png`, `eda_class_distribution.png`).
- `train [--model custom_cnn|resnet18_scratch|resnet18_finetune|all] [--config PATH] [--device auto|cpu|cuda|mps] [--epochs INT] [--batch-size INT] [--output-dir PATH] [--force]` — Run multi-stage training, saving `best_weights.pt`, `resume_state.pt`, `history.parquet`, `history.csv`, and `summary.json`. Skips already-completed models unless `--force` is passed.
- `eval [--model ...] [--config PATH] [--device ...] [--batch-size INT] [--output-dir PATH]` — Reload each model's `best_weights.pt`, evaluate on the held-out Test set, and export `per_class_report_<model>.csv`.
- `compare [--config PATH] [--device ...] [--output-dir PATH]` — Generate `results/metrics.csv` (all 10 required metrics), `results/learning_curves.png`, `results/confusion_matrices.png`, `results/misclassified_best_model.png` (>= 20 misclassified images), and `results/top_confused_pairs_<model>.csv`.
- `pack --name <HoTen> [--notebook PATH] [--results-dir PATH] [--report PATH] [--output-dir PATH] [--allow-missing-report]` — Validate required outputs and build `dist/CIFAR10_Assignment_<HoTen>.zip`.

## Google Colab GPU Runbook

1. Open the unified notebook directly in Google Colab:
   [Open `notebooks/CIFAR10_Assignment.ipynb` in Colab](https://colab.research.google.com/github/D3etMe4n/cifar10-image-classification/blob/main/notebooks/CIFAR10_Assignment.ipynb)
2. Select a GPU runtime (**Runtime -> Change runtime type -> T4 GPU**).
3. *(Optional)* In the configuration cell, set `USE_GOOGLE_DRIVE = True` to persist `data/`, `artifacts/`, and `results/` to Google Drive (`MyDrive/CIFAR10_Assignment/`), and optionally set `AUTO_UNASSIGN_COLAB = True` (recommended with Drive persistence) to automatically call `google.colab.runtime.unassign()` once execution finishes. Keep `FORCE_RETRAIN = False` so disconnected sessions automatically skip already-completed models and resume smoothly.
4. Execute **Runtime -> Run all**. The bootstrap cell clones this repository and invokes `cifar10_lab.colab.install_colab_dependencies` (`hatchling`, `editables`, lightweight missing packages, and `pip install --no-build-isolation --no-deps --ignore-requires-python -e .`) so Colab's preinstalled CUDA PyTorch and Python 3.13 runtime remain intact, then runs all 10 assignment sections (`configs/full.yaml`, 25 epochs, FP16 AMP).
5. After execution completes cleanly, download the executed `CIFAR10_Assignment.ipynb` (retaining all outputs) and the `results/` folder (`metrics.csv`, `learning_curves.png`, `confusion_matrices.png`, `misclassified_best_model.png`, `per_class_report_*.csv`, `top_confused_pairs_*.csv`).

### Local Headless Notebook Smoke Test

To verify the notebook executes end-to-end on local CPU using `configs/smoke.yaml` without altering `notebooks/CIFAR10_Assignment.ipynb`:

```bash
JUPYTER_DATA_DIR=/tmp/jupyter_data \
JUPYTER_RUNTIME_DIR=/tmp/jupyter_runtime \
JUPYTER_CONFIG_DIR=/tmp/jupyter_config \
IPYTHONDIR=/tmp/ipython \
MPLCONFIGDIR=/tmp/mplconfig \
CIFAR10_CONFIG=configs/smoke.yaml \
CIFAR10_OUTPUT_DIR=/tmp/cifar10_nb_smoke \
uv run jupyter nbconvert --to notebook --execute notebooks/CIFAR10_Assignment.ipynb \
  --output /tmp/cifar10_nb_executed.ipynb
```

## Submission Checklist

1. Place the executed Colab notebook (with outputs preserved) at `notebooks/CIFAR10_Assignment.ipynb` (or pass `--notebook path/to/executed.ipynb`).
2. Ensure `results/` contains the final `full.yaml` outputs:
   - `results/metrics.csv`
   - `results/learning_curves.png`
   - `results/confusion_matrices.png`
3. Fill in the experimental tables, figures, error analysis, and discussion details in `report/report_template.md`, then export a **3–5 page PDF** to `report/report.pdf`.
4. Build and verify the submission ZIP archive:

```bash
uv run cifar10 pack --name NguyenVanA
```

This creates `dist/CIFAR10_Assignment_NguyenVanA.zip` with the exact required internal structure:

```text
CIFAR10_Assignment/
├── CIFAR10_Assignment.ipynb
├── report.pdf
└── results/
    ├── confusion_matrices.png
    ├── learning_curves.png
    └── metrics.csv
```

## Repository Structure

```text
cifar10-image-classification/
├── configs/
│   ├── full.yaml
│   └── smoke.yaml
├── notebooks/
│   └── CIFAR10_Assignment.ipynb
├── report/
│   └── report_template.md
├── src/
│   ├── vision_core/
│   └── cifar10_lab/
├── tests/
├── pyproject.toml
├── uv.lock
└── README.md
```

## License

Licensed under the [Apache License 2.0](LICENSE).
