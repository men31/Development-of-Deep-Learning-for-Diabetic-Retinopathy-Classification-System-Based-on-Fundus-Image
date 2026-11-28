# Getting started

Use Python 3.11 or later. Create and activate a virtual environment, then install:

```bash
python -m pip install -e ".[ml,notebooks,docs,dev]"
dr-grading --help
```

The base installation supports image workflows. The `ml` extra adds feature classifiers,
`boosting` adds LightGBM and XGBoost, `notebooks` adds marimo and Plotly, `docs` adds
MkDocs, and `dev` adds pytest and the package builder.

## Configuration

Copy `configs/swin.yaml` or `configs/densenet.yaml` and change `data_dir` to your
dataset location. Relative paths are resolved from the current working directory.
Run commands from the repository root. `num_workers: 0` is a portable default.

`freeze_backbone: true` freezes backbone parameter gradients while training the
classifier head. With DenseNet, BatchNorm running statistics still update in train
mode. Set `freeze_backbone: false` for full parameter fine-tuning.

The default transforms resize RGB images and scale pixels to `[0, 1]`, retaining
the source project's input convention. They do not apply ImageNet normalization.
The clean default uses only horizontal flips for augmentation, so this is not an
exact reproduction of the stronger augmentations in the historical scripts.

## Commands

```bash
dr-grading train --config configs/swin.yaml
dr-grading extract --config configs/swin.yaml --checkpoint "PATH_TO_BEST.ckpt" --output outputs/features
dr-grading train-ml --features outputs/features --output outputs/ml
```

Use a matching saved run configuration for extraction. Checkpoints are loaded as
Python serialization artifacts; only load checkpoints you created or trust.

For a one-batch training check, add `--fast-dev-run`. This needs a dataset and
pretrained weights but skips checkpoint/report generation. It is not an experiment.
