# Experiment protocol

## Image classification

The trainer selects the best checkpoint using validation macro F1, then evaluates
that checkpoint on the held-out test split. A versioned output directory contains
the YAML configuration, class mapping, CSV history, checkpoint, and JSON test metrics.
The Lightning wrapper registers a StepLR schedule: a factor of 0.1 every 10 epochs.

## Feature classification

Extract features with deterministic transforms, no weighted sampling, and inference
mode. The baseline scales features before SMOTE and fits both inside each CV fold.
It tunes logistic regression regularization using macro F1. The test split is used
only after hyperparameter selection; the available `val.h5` is not used by this CLI.

The retained `dr_grading.classical` API supports larger grid searches and ensembles.
Those legacy grids can be expensive. They retain their historical SMOTE-before-scaling
order; the new baseline uses scaling first. Treat these as distinct experiment protocols.

When embeddings come from a supervised backbone trained on all training images,
downstream CV is conditional on that fitted backbone. It is not an unbiased estimate
of the whole image-to-prediction workflow. For that estimate, retrain the feature
extractor within each outer fold or use a separately held-out evaluation split.

## Reporting

Report split sizes, class frequencies, random seeds, image resolution, augmentation,
backbone weights, trainable layers, selection metric, and per-class performance.
Use macro F1 for class-balanced summary performance and quadratic weighted kappa
for ordinal agreement. Keep test evaluation separate from model selection, including
when comparing architectures or ensemble variants.

Historical result directories are deliberately not imported as benchmarks because
their full training and split provenance has not been verified for this package.
The reorganization includes behavior changes; old and new scores are not directly
comparable without rerunning a fixed protocol.
