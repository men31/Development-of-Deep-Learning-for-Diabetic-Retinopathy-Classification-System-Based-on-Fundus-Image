"""
Pipeline that
▪ splits data
▪ oversamples the *training folds only* with SMOTE
▪ tunes Logistic Regression, Random Forest & HistGradientBoosting via GridSearchCV
▪ evaluates on the held‑out test set
▪ *returns* every model’s best estimator/params **and** the single overall best model

Author : ChatGPT  (2025‑04‑18)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple, Literal, Union, List, Dict, Optional, Tuple, Union

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.preprocessing import StandardScaler


def build_sklearn_pipelines(random_state: int) -> Dict[str, Tuple[Pipeline, Any]]:
    """
    Create Pipelines and parameter grids for all five algorithms.
    Grids are deliberately compact; enlarge them for deeper tuning.
    """
    return {
        # ───────── Logistic Regression ─────────
        "LogisticRegression": (
            Pipeline(
                steps=[
                    ("smote", SMOTE(random_state=random_state)),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=500,
                            solver="saga",
                            n_jobs=-1,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                # "clf__max_iter": [100, 500, 1000, 2000],
                "clf__max_iter": [100, 500, 1000],
                "clf__penalty": ["elasticnet"],
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                # "clf__l1_ratio": [0.0, 0.1, 0.5, 0.9, 1.0],
                "clf__l1_ratio": [0.0, 0.5, 1.0],
            },
        ),
        # ───────── Decision Tree ─────────
        "DecisionTree": (
            Pipeline(
                steps=[
                    ("smote", SMOTE(random_state=42)),
                    ("scaler", StandardScaler()),
                    ("clf", DecisionTreeClassifier(random_state=42)),
                ]
            ),
            {
                "clf__max_depth": [None, 5, 10, 20],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__criterion": ["gini", "entropy"],
            },
        ),
        # ───────── SVC ─────────
        "SVC": (
            Pipeline(
                steps=[
                    ("smote", SMOTE(random_state=42)),
                    ("scaler", StandardScaler()),
                    ("clf", SVC(probability=True, random_state=42)),
                ]
            ),
            {
                "clf__C": [0.1, 1, 10],
                "clf__kernel": ["linear", "rbf", "poly"],
                "clf__gamma": ["scale", "auto"],
            },
        ),
        # ───────── Random Forest ─────────
        "RandomForest": (
            Pipeline(
                steps=[
                    ("smote", SMOTE(random_state=random_state)),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        RandomForestClassifier(random_state=random_state, n_jobs=-1),
                    ),
                ]
            ),
            {
                # "clf__n_estimators": [300, 600, 900],
                "clf__n_estimators": [300, 600],
                # "clf__max_depth": [None, 5, 10, 20],
                "clf__max_depth": [None, 5, 10, 10],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        # ───────── HistGradientBoosting ─────────
        "HistGradientBoosting": (
            Pipeline(
                steps=[
                    ("smote", SMOTE(random_state=random_state)),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        HistGradientBoostingClassifier(random_state=random_state),
                    ),
                ]
            ),
            {
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__max_iter": [100, 500, 1000],
                "clf__max_depth": [None, 5, 10, 20],
                "clf__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
    }


def build_gbm_pipelines(
    random_state: int, mode: Literal["binary", "multi"] = "binary"
) -> Dict[str, Tuple[Pipeline, Any]]:
    """
    Create Pipelines and parameter grids for all five algorithms.
    Grids are deliberately compact; enlarge them for deeper tuning.
    """
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    if mode == "binary":
        xgb_objective = "binary:logistic"
        lgbm_objective = "binary"
        catboost_loss_function = "Logloss"
    elif mode == "multi":
        xgb_objective = "multi:softmax"
        lgbm_objective = "multiclass"
        catboost_loss_function = "MultiClass"
    else:
        raise ValueError("[-] Model must be either 'binary' or 'multi'")

    return {
        # ───────── XGBoost ─────────
        "XGBoost": (
            Pipeline(
                steps=[
                    ("smote", SMOTE(random_state=random_state)),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        XGBClassifier(
                            objective=xgb_objective,
                            eval_metric="logloss",
                            # tree_method="hist",
                            n_jobs=-1,
                            random_state=random_state,
                            # device="cuda",
                        ),
                    ),
                ]
            ),
            {
                # "clf__n_estimators": [200, 400, 600],
                "clf__n_estimators": [200, 300, 400],
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
        ),
        # ───────── LightGBM ─────────
        "LightGBM": (
            Pipeline(
                steps=[
                    ("smote", SMOTE(random_state=random_state)),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LGBMClassifier(
                            objective=lgbm_objective,
                            n_jobs=-1,
                            random_state=random_state,
                            # eval_metric="logloss",
                            # device="gpu",
                        ),
                    ),
                ]
            ),
            {
                # "clf__n_estimators": [200, 400, 600],
                "clf__n_estimators": [200, 300, 400],
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__max_depth": [-1, 7, 15],
                "clf__num_leaves": [31, 63, 127],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
        ),
        # "CatBoost": (
        #     Pipeline(
        #         steps=[
        #             ("smote", SMOTE(random_state=random_state)),
        #             (
        #                 "clf",
        #                 CatBoostClassifier(
        #                     random_seed=random_state,
        #                     verbose=0,
        #                     loss_function=catboost_loss_function,
        #                     # task_type="GPU",
        #                     # devices="0",
        #                 ),
        #             ),
        #         ]
        #     ),
        #     {
        #         "clf__iterations": [250, 500, 1000],
        #         "clf__learning_rate": [0.03, 0.1],
        #         "clf__depth": [4, 6, 8],
        #         "clf__l2_leaf_reg": [1, 3, 5],
        #         "clf__border_count": [32, 64],
        #     },
        # ),
    }


def build_stacking_pipelines(
    estimators: Union[Dict[str, Tuple[Pipeline, Any]], List[str]],
    final_estimator: Union[Tuple[Any, Any], str],
    random_state: int = 42,
    mode: Literal["binary", "multi"] = "binary",
) -> Dict[str, Tuple[Pipeline, Any]]:
    """
    Create Pipelines and parameter grids for all five algorithms.
    Grids are deliberately compact; enlarge them for deeper tuning.
    """
    pipeline = build_sklearn_pipelines(random_state=random_state)
    if isinstance(estimators, list) and any(name in {"XGBoost", "LightGBM"} for name in estimators) or isinstance(final_estimator, str) and final_estimator in {"XGBoost", "LightGBM"}:
        pipeline.update(build_gbm_pipelines(random_state=random_state, mode=mode))
    if isinstance(estimators, list):
        model_dict = {}
        for a_estimator in estimators:
            model_dict[a_estimator] = pipeline[a_estimator]
        estimators = model_dict

    # construct the estimators for stacking
    hparams_dict = {}
    selected_estimators = []
    for name, (pipe, grid) in estimators.items():
        selected_estimators.append((name, pipe))
        if grid is None or len(grid) == 0:
            continue
        for a_hparams_name, a_hparams_grid in grid.items():
            hparams_dict[f"clf__{name}__{a_hparams_name}"] = a_hparams_grid

    # # construct the final estimator
    if isinstance(final_estimator, str):
        final_estimator = pipeline[final_estimator]
        for a_hparams_name, a_hparams_grid in final_estimator[1].items():
            hparams_dict[f"clf__final_estimator__{a_hparams_name.split('__')[-1]}"] = (
                a_hparams_grid
            )

        selected_final_estimator = final_estimator[0][-1]
    else:
        if isinstance(final_estimator[1], dict):
            for a_hparams_name, a_hparams_grid in final_estimator[1].items():
                hparams_dict[f"clf__final_estimator__{a_hparams_name}"] = a_hparams_grid

        selected_final_estimator = final_estimator[0]

    return {
        # ───────── Stacking ─────────
        "Stacking": (
            Pipeline(
                steps=[
                    # ("smote", SMOTE(random_state=random_state)),
                    # ("scaler", StandardScaler()),
                    (
                        "clf",
                        StackingClassifier(
                            estimators=selected_estimators,
                            final_estimator=selected_final_estimator,
                        ),
                    ),
                ]
            ),
            hparams_dict,
        ),
    }


def build_voting_pipelines(
    estimators: Union[Dict[str, Tuple[Pipeline, Any]], List[str]],
    voting: Literal["hard", "soft"] = "soft",
    random_state: int = 42,
    mode: Literal["binary", "multi"] = "binary",
) -> Dict[str, Tuple[Pipeline, Any]]:
    """
    Create Pipelines and parameter grids for all five algorithms.
    Grids are deliberately compact; enlarge them for deeper tuning.
    """
    if isinstance(estimators, list):
        pipeline = build_sklearn_pipelines(random_state=random_state)
        if any(name in {"XGBoost", "LightGBM"} for name in estimators):
            pipeline.update(build_gbm_pipelines(random_state=random_state, mode=mode))
        model_dict = {}
        for a_estimator in estimators:
            model_dict[a_estimator] = pipeline[a_estimator]
        estimators = model_dict

    # construct the estimators for stacking
    hparams_dict = {}
    selected_estimators = []
    for name, (pipe, grid) in estimators.items():
        selected_estimators.append((name, pipe))
        if grid is None or len(grid) == 0:
            continue
        for a_hparams_name, a_hparams_grid in grid.items():
            hparams_dict[f"clf__{name}__{a_hparams_name}"] = a_hparams_grid

    return {
        # ───────── Voting ─────────
        "Voting": (
            Pipeline(
                steps=[
                    # ("smote", SMOTE(random_state=random_state)),
                    # ("scaler", StandardScaler()),
                    (
                        "clf",
                        VotingClassifier(
                            estimators=selected_estimators,
                            voting=voting,
                        ),
                    ),
                ]
            ),
            hparams_dict,
        ),
    }
