# Python API

## Configuration

::: dr_grading.config.TrainConfig

::: dr_grading.config.load_config

## Image data

::: dr_grading.data.ImageDataModule

## Workflows

::: dr_grading.workflows.train_image

::: dr_grading.workflows.extract_features

## Feature classification

::: dr_grading.ml.build_pipeline

::: dr_grading.ml.train_feature_model

## Advanced models

Architectures are available from `dr_grading.models` or their individual modules.
For example, `dr_grading.models.resnet.ResNet50` and
`dr_grading.models.densenet.DenseNet161_MoE` retain the original research implementations.
The CLI supports DenseNet161 and Swin V2 Small/Base; additional architectures are
Python-only research components and are not covered by the same end-to-end checks.

The `dr_grading.classical` package exports `build_sklearn_pipelines`,
`build_gbm_pipelines`, `build_voting_pipelines`, `build_stacking_pipelines`,
and `train_evaluate_models`. Install the `ml` extra before importing it; install
`boosting` as well when selecting XGBoost or LightGBM.
