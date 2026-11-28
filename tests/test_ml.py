import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier

from dr_grading.ml import train_feature_model
from dr_grading.utils import save_dataset_to_hdf5
from dr_grading.classical import train_evaluate_models


def test_feature_workflow_writes_loadable_results(tmp_path):
    features = tmp_path / "features"
    features.mkdir()
    X, y = make_classification(n_samples=60, n_features=6, random_state=42)
    # Fixed distinct slices of synthetic data, not benchmark results.
    save_dataset_to_hdf5(X[:40], y[:40], features / "train.h5")
    save_dataset_to_hdf5(X[40:], y[40:], features / "test.h5")
    output = tmp_path / "results"
    report = train_feature_model(features, output, folds=2)
    assert 0 <= report["test_f1"] <= 1
    assert (output / "results.csv").exists()
    import joblib
    model = joblib.load(output / "model.joblib")
    assert model.predict(X[40:]).shape == (20,)
    with pytest.raises(FileExistsError):
        train_feature_model(features, output, folds=2)


def test_failed_first_search_does_not_abort_following_models(tmp_path):
    X = np.arange(80).reshape(40, 2)
    y = np.array([0, 1] * 20)
    pipelines = {
        "invalid": (DummyClassifier(), {"invalid_parameter": [1]}),
        "valid": (DummyClassifier(strategy="most_frequent"), {}),
    }
    results, best = train_evaluate_models(
        X_train=X, y_train=y, X_test=X, y_test=y, pipeline=pipelines,
        n_splits=2, save_model_dir=str(tmp_path),
    )
    assert results["invalid"].best_estimator is None
    assert best is results["valid"]
