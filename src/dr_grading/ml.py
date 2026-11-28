"""Feature classifiers with preprocessing fitted inside cross-validation folds."""

import csv
import json
from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, cohen_kappa_score, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .utils import load_dataset_from_hdf5


def build_pipeline(seed=42, k_neighbors=5):
    """Scale, oversample training folds, and fit a multinomial linear classifier."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=seed, k_neighbors=k_neighbors)),
        ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
    ])


def train_feature_model(features_dir, output_dir, folds=5, seed=42):
    """Tune C on training folds; evaluate the test split only after selection.

    Inputs must be original, non-oversampled features. The image backbone must
    not have been trained on validation or test images. CV on supervised features
    from a backbone fitted on the entire training split is conditional on that
    backbone and is not an unbiased estimate of the full two-stage pipeline.
    """
    if folds < 2:
        raise ValueError("folds must be at least 2")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty; select a new directory")
    features = Path(features_dir)
    X_train, y_train = load_dataset_from_hdf5(features / "train.h5")
    X_test, y_test = load_dataset_from_hdf5(features / "test.h5")
    _, counts = np.unique(y_train, return_counts=True)
    smallest_fold = int(counts.min() - np.ceil(counts.min() / folds))
    if counts.min() < folds or smallest_fold < 2:
        raise ValueError("Not enough examples per class for stratified CV and SMOTE")
    pipeline = build_pipeline(seed, k_neighbors=min(5, smallest_fold - 1))
    search = GridSearchCV(
        pipeline, {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        scoring="f1_macro", n_jobs=-1, error_score="raise",
    )
    search.fit(X_train, y_train)
    predictions = search.predict(X_test)
    scores = {
        "model": "LogisticRegression", "cv_f1": float(search.best_score_),
        "test_f1": float(f1_score(y_test, predictions, average="macro")),
        "test_qwk": float(cohen_kappa_score(y_test, predictions, weights="quadratic")),
        "test_mcc": float(matthews_corrcoef(y_test, predictions)),
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, output / "model.joblib")
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores))
        writer.writeheader()
        writer.writerow(scores)
    report = {**scores, "best_params": search.best_params_, "seed": seed, "folds": folds,
              "features_dir": str(features.resolve()),
              "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0)}
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))
    return report
