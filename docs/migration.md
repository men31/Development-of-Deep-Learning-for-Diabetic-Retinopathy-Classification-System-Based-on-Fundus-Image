# Migration from the research repository

This directory is a standalone export. It does not depend on its parent repository.

| Original location | Organized replacement |
| --- | --- |
| `dr_grading/models/*_module.py` | `src/dr_grading/models/` with descriptive lowercase filenames |
| `dr_grading/models/LightningModelWrapper.py` | `src/dr_grading/models/lightning.py` |
| `dr_grading/datasets/GenericDataset.py` | `src/dr_grading/data.py` |
| `train_pl_2.py`, `train_pl_3.py` | `dr-grading train` and YAML configs |
| Feature-extraction experiments | `dr-grading extract` |
| `dr_grading/ML/` | `src/dr_grading/classical/` |
| `train_ML_1.py`, `train_ML_2.py` | Reusable classical APIs plus a smaller `dr-grading train-ml` baseline |
| Jupyter result notebooks | One `notebooks/results_explorer.py` marimo app |

## Repairs included

- Register Lightning learning-rate schedulers through `configure_optimizers`.
- Keep weighted-sampler indices aligned with the training dataset.
- Execute optional encoder, backbone, and classifier in the Swin forward pass.
- Return a reshaped tensor from `View`; repair default SwiGLU hidden layers.
- Handle default MoE hidden dimensions consistently.
- Avoid stale predictions after failed classical-model searches and exclude failed models from selection.
- Select classical models by CV score alone, without a test-score tiebreaker.
- Correct inverse Fourier operation without shifting and limit shifts to spatial axes.

## Scope and compatibility

The broken legacy `train_1.py` entry point, duplicate dataset wrappers, unfinished
`models/new.py`, machine-diagnostic scripts, local Optuna studies, and standalone
tabular HPO experiments are not part of the supported package. Their source remains
in the original repository. No `.ipynb`, datasets, results, checkpoints, or caches
are needed by this export.

Module import paths changed. Old pickled Python objects may reference unavailable
module names. Prefer state dictionaries and reconstruct matching architectures.
Historical checkpoints can have different head sizes or numbers of classes; the
CLI does not automatically infer these settings. The original `train_pl_3.py` used
a custom `[512]` Swin head, while this CLI uses the class default head.

The Python APIs retain additional research architectures, but the documented CLI
and tests concentrate on the DenseNet/Swin workflow. Re-run experiments after these
changes instead of assuming equivalence to historical logs.
