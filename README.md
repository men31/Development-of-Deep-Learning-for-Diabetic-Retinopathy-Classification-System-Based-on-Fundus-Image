# DR Grading

**A reusable Python package for retinal image classification and feature-based machine learning.**

This project reorganizes a diabetic retinopathy grading research codebase into reproducible workflows: train a DenseNet or Swin classifier, export image embeddings, and evaluate classical classifiers on those embeddings. A small marimo app explores saved results; a MkDocs site documents the package and experiment protocol.

## What is included

- **Image models:** DenseNet161, Swin V2 Small/Base, and additional research architectures.
- **Training:** PyTorch Lightning, validation-based checkpoint selection, macro F1, quadratic weighted kappa, and Matthews correlation coefficient.
- **Feature pipeline:** deterministic HDF5 export with labels and source-image paths.
- **Classical ML:** a CLI baseline with fold-local scaling and SMOTE; Python APIs for grid search, voting, stacking, and optional gradient boosting.
- **Reproducibility:** YAML configurations, saved class mappings, seeds, regression tests, and CI.
- **Presentation:** a reactive marimo results explorer and Material for MkDocs documentation.

## Install

Python 3.11 or newer is required; Python 3.12 is the primary development environment.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[ml,notebooks,docs,dev]"
dr-grading --help
```

For GPU training, install a matching PyTorch/torchvision build for your system before installing this package. Model construction downloads torchvision pretrained weights on first use. Install `.[ml,boosting]` to use the optional XGBoost/LightGBM builders.

## Run an experiment

Prepare a directory with `train`, `val`, and `test` splits. Each split contains the same five class directories named `0` through `4`. See [data preparation](docs/data.md) for the exact layout and split requirements.

Update `data_dir` in `configs/swin.yaml`, then run from the repository root:

```bash
dr-grading train --config configs/swin.yaml
```

The command prints the selected checkpoint path. Use that path below:

```bash
dr-grading extract --config configs/swin.yaml --checkpoint "PATH_TO_BEST.ckpt" --output outputs/features
dr-grading train-ml --features outputs/features --output outputs/ml
```

Training writes a versioned run directory containing the configuration, class mapping, CSV metrics, best checkpoint, and test metrics. Feature extraction preserves split membership and exports each image once. The ML command saves `results.csv`, `report.json`, and the fitted pipeline.

## Explore results and documentation

```bash
marimo run notebooks/results_explorer.py
# For editing: marimo edit notebooks/results_explorer.py
mkdocs serve
```

Upload the `results.csv` produced by `train-ml` into the marimo app. You can combine rows from comparable experiments in one CSV. The app also contains an explicitly labelled synthetic example for previewing its layout; these are **not research results**.

## Repository layout

```text
configs/                 Example experiment configurations
src/dr_grading/
  cli.py                 Command-line entry point
  config.py              Configuration validation
  data.py                Image loading and balanced sampling
  workflows.py           Training and embedding export
  models/                Image architectures and Lightning wrapper
  ml.py                  Feature-classifier baseline
  classical/             Search and ensemble APIs
  preprocessing.py       Fourier transforms
notebooks/               One marimo results explorer (.py)
docs/                    MkDocs documentation and API reference
tests/                   Regression and workflow tests
.github/workflows/       Tests, package build, documentation checks
```

## Results and scope

Historical logs and model artifacts are not included. This reorganized package has no claimed benchmark score; run the documented protocol before publishing performance numbers. Existing checkpoints may need architecture-specific configuration or state-key migration. See [migration notes](docs/migration.md) and [evaluation protocol](docs/experiments.md).

The code is for research and has not been validated as a clinical diagnostic system.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Before opening a PR:

```bash
python -m pytest
python -m build
mkdocs build --strict
```

No license has been assigned in this export. The repository owner should choose an appropriate license before inviting external reuse or contributions.
