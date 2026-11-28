# Results explorer

The single marimo notebook is a Python file at `notebooks/results_explorer.py`.
It visualizes exported metrics without loading training data or checkpoints.

```bash
marimo run notebooks/results_explorer.py
marimo edit notebooks/results_explorer.py
```

Upload `results.csv` from the feature-classifier workflow. Required columns are
`model`, `cv_f1`, and `test_f1`; optional columns are `test_qwk` and `test_mcc`.
Rows should describe runs evaluated on the same split and protocol. A metric selector
controls the comparison chart. A synthetic example is available to preview the app
without running training; its values are not project benchmark results.

Image training produces `test_metrics.json` and a Lightning history CSV, which have
different schemas and cannot be uploaded directly to this viewer. Convert image
results deliberately and label the validation metric correctly rather than presenting
it as cross-validation.

See the upstream [marimo application guide](https://docs.marimo.io/guides/apps/)
for serving notebooks and the [file input API](https://docs.marimo.io/api/inputs/file/)
for the upload interface.
