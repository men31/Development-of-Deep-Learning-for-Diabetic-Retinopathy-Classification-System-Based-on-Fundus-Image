"""Explore saved feature-classifier metrics; no training dependencies required."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import io
    import marimo as mo
    import pandas as pd
    import plotly.express as px
    return io, mo, pd, px


@app.cell
def _(mo):
    mo.md("""
    # DR Grading · Results explorer

    Compare feature-classifier runs evaluated with the same dataset split and
    protocol. Upload a `results.csv` exported by `dr-grading train-ml`, or preview
    the interface using **synthetic demonstration scores**.
    """)
    return


@app.cell
def _(mo):
    upload = mo.ui.file(filetypes=[".csv"], multiple=False, label="Upload results.csv")
    demo = mo.ui.checkbox(value=True, label="Use synthetic demo when no file is uploaded")
    mo.vstack([upload, demo])
    return demo, upload


@app.cell
def _(demo, io, mo, pd, upload):
    result_data = None
    notice = "Upload a CSV to begin."
    if upload.value:
        try:
            result_data = pd.read_csv(io.BytesIO(upload.value[0].contents))
            _required = {"model", "cv_f1", "test_f1"}
            if not _required.issubset(result_data.columns):
                raise ValueError("Required columns: model, cv_f1, test_f1")
            if result_data.empty:
                raise ValueError("The CSV contains no results")
            if result_data["model"].isna().any():
                raise ValueError("Every row must have a model name")
            for _column in ("cv_f1", "test_f1", "test_qwk", "test_mcc"):
                if _column in result_data:
                    result_data[_column] = pd.to_numeric(result_data[_column], errors="raise")
                    _minimum = 0 if _column.endswith("f1") else -1
                    if not result_data[_column].between(_minimum, 1).all():
                        raise ValueError(f"Invalid or missing values in {_column}")
            notice = "Uploaded results. Confirm that rows use comparable evaluation protocols."
        except Exception as _error:
            result_data = None
            notice = f"Could not read results: {_error}"
    elif demo.value:
        result_data = pd.DataFrame({
            "model": ["Example run A", "Example run B", "Example run C"],
            "cv_f1": [0.62, 0.68, 0.71],
            "test_f1": [0.60, 0.65, 0.67],
            "test_qwk": [0.72, 0.76, 0.79],
            "test_mcc": [0.54, 0.61, 0.63],
        })
        notice = "SYNTHETIC DEMO — illustrative values only; not project benchmark results."
    mo.md(notice)
    return (result_data,)


@app.cell
def _(mo, result_data):
    mo.stop(result_data is None, mo.md("A valid results table is needed to display charts."))
    metric = mo.ui.dropdown(
        options=[_name for _name in ("cv_f1", "test_f1", "test_qwk", "test_mcc")
                 if _name in result_data.columns],
        value="test_f1", label="Metric",
    )
    metric
    return (metric,)


@app.cell
def _(metric, mo, px, result_data):
    _chart = px.bar(result_data, x="model", y=metric.value, color="model",
                    title=f"Comparison · {metric.value}", text_auto=".3f")
    _chart.update_layout(showlegend=False, template="plotly_white")
    _chart.update_yaxes(range=[-1 if metric.value in {"test_qwk", "test_mcc"} else 0, 1])
    mo.ui.plotly(_chart)
    return


@app.cell
def _(mo, result_data):
    mo.ui.table(result_data)
    return


@app.cell
def _(mo):
    mo.md("""
    **Reading the metrics.** Macro F1 weights each grade equally. Quadratic weighted
    kappa (QWK) accounts for ordered disagreement. MCC summarizes the confusion
    matrix. CV F1 describes the tuning folds; test metrics describe the held-out
    evaluation. Do not select hyperparameters using the displayed test scores.
    """)
    return


if __name__ == "__main__":
    app.run()
