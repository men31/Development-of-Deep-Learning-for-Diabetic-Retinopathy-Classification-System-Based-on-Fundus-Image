# Contributing

Install the package with `python -m pip install -e ".[ml,notebooks,docs,dev]"`.
Keep reusable logic in `src/dr_grading`; keep notebooks focused on presenting results.

## Development workflow

1. Open an issue describing the problem, proposed change, and affected workflow.
2. Create a branch and make a focused change.
3. Add a regression test for changed behavior. Tests must use synthetic data and must not download model weights or datasets.
4. Run `python -m pytest`, `python -m build`, `marimo check notebooks/results_explorer.py`, and `mkdocs build --strict`.
5. Document configuration changes and include validation evidence in the pull request.

Use explicit function arguments and configuration files rather than absolute local paths. Keep optional ML dependencies out of the base package import. New model wrappers must return logits shaped `(batch_size, num_classes)` and document their feature representation.

## Reporting experiments

Include the data source, split-generation method, seed, class mapping, preprocessing, architecture, checkpoint selection metric, and environment versions. Report macro F1 and quadratic weighted kappa alongside per-class results. Never tune on the test set. Synthetic demonstration data must be labelled as such.

Do not commit patient images, credentials, model checkpoints, or generated logs. Share a minimal synthetic reproduction for bug reports.

The owner must select a project license before accepting external code contributions. Dependencies and datasets retain their own terms.
