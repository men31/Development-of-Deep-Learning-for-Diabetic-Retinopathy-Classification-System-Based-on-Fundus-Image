# DR Grading

A Python package for exploring diabetic retinopathy grading with image models and classical classifiers. The project separates reusable model code, experiment configuration, and result presentation.

## Workflow

```text
Explicit image splits
        |
        v
DenseNet / Swin training ----> validation-selected checkpoint
                                      |
                                      v
                           deterministic feature export
                                      |
                                      v
                         fold-local scaling + SMOTE + ML
                                      |
                                      v
                         test report + marimo explorer
```

Start with [installation](getting-started.md), prepare the [dataset layout](data.md),
and follow the [experiment protocol](experiments.md). The [Python API](api.md)
documents reusable components.

## Project status

This is a reorganized research package. It does not distribute trained weights,
datasets, or verified benchmark results. The marimo demo uses synthetic scores.
The software is not a clinically validated diagnostic system.
