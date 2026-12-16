"""
================================================================================
Module: model_utils.py
Description: Reusable regression and classification model training, hyperparameter
             search, and evaluation helpers for Scikit-Learn estimators.
Author: Data / ML Utility Suite
Python: >= 3.10
================================================================================
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


def run_hyperparameter_search(
    estimator: BaseEstimator,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    param_grid: dict[str, Any] | None = None,
    search_type: str = "grid",
    scoring: str | Callable[..., float] | None = None,
    cv: int = 5,
    n_iter: int = 20,
    n_jobs: int = -1,
    random_state: int = 42,
) -> tuple[BaseEstimator, dict[str, Any], dict[str, Any] | None]:
    """Fit an estimator directly or via GridSearchCV / RandomizedSearchCV.

    Parameters
    ----------
    estimator : BaseEstimator
        Unfitted Scikit-Learn estimator.
    X_train : pd.DataFrame | np.ndarray
        Training features.
    y_train : pd.Series | np.ndarray
        Training target.
    param_grid : dict[str, Any] | None, default=None
        Parameter search space. If ``None`` or empty, fits ``estimator`` directly.
    search_type : {'grid', 'random'}, default='grid'
        Search strategy used when ``param_grid`` is non-empty.
    scoring : str | Callable[..., float] | None, default=None
        Scorer passed to cross-validation search.
    cv : int, default=5
        Number of cross-validation folds.
    n_iter : int, default=20
        Number of sampled combinations for ``'random'`` search.
    n_jobs : int, default=-1
        Parallel jobs passed to search estimator.
    random_state : int, default=42
        Random seed for ``'random'`` search.

    Returns
    -------
    tuple[BaseEstimator, dict[str, Any], dict[str, Any] | None]
        Fitted best estimator, selected parameter dictionary, and ``cv_results_``
        (or ``None`` if no search was performed).
    """
    if not param_grid:
        estimator.fit(X_train, y_train)
        return estimator, estimator.get_params(deep=False), None

    if search_type == "grid":
        search: BaseEstimator = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
        )
    elif search_type == "random":
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state,
        )
    else:
        raise ValueError("search_type must be 'grid' or 'random'.")

    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, search.cv_results_


def evaluate_regressor(
    estimator: BaseEstimator,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    param_grid: dict[str, Any] | None = None,
    search_type: str = "grid",
    scoring: str = "r2",
    cv: int = 5,
    n_iter: int = 20,
    inverse_y_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Train, optionally tune, and evaluate a regression model on test data.

    Parameters
    ----------
    estimator : BaseEstimator
        Unfitted regression estimator.
    X_train : pd.DataFrame | np.ndarray
        Training features.
    y_train : pd.Series | np.ndarray
        Training target.
    X_test : pd.DataFrame | np.ndarray
        Test features.
    y_test : pd.Series | np.ndarray
        Test target.
    param_grid : dict[str, Any] | None, default=None
        Hyperparameter grid or distribution dictionary.
    search_type : {'grid', 'random'}, default='grid'
        Hyperparameter search strategy.
    scoring : str, default='r2'
        Cross-validation scoring metric.
    cv : int, default=5
        Number of CV splits.
    n_iter : int, default=20
        Number of iterations for randomized search.
    inverse_y_fn : Callable[[np.ndarray], np.ndarray] | None, default=None
        Optional inverse transformation applied to predictions and ``y_test``
        before computing metrics (e.g., ``np.expm1``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``'model'``, ``'best_params'``, ``'r2'``,
        ``'rmse'``, ``'mae'``, and ``'cv_results'``.
    """
    best_model, best_params, cv_results = run_hyperparameter_search(
        estimator=estimator,
        X_train=X_train,
        y_train=y_train,
        param_grid=param_grid,
        search_type=search_type,
        scoring=scoring,
        cv=cv,
        n_iter=n_iter,
    )

    y_pred_raw = np.asarray(best_model.predict(X_test))
    y_true_raw = np.asarray(y_test)

    if inverse_y_fn is not None:
        y_pred = np.asarray(inverse_y_fn(y_pred_raw))
        y_true = np.asarray(inverse_y_fn(y_true_raw))
    else:
        y_pred = y_pred_raw
        y_true = y_true_raw

    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    return {
        "model": best_model,
        "best_params": best_params,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "cv_results": cv_results,
    }


def evaluate_classifier(
    estimator: BaseEstimator,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    param_grid: dict[str, Any] | None = None,
    search_type: str = "grid",
    scoring: str = "f1_weighted",
    cv: int = 5,
    n_iter: int = 20,
    average: str = "weighted",
) -> dict[str, Any]:
    """Train, optionally tune, and evaluate a classification model on test data.

    Parameters
    ----------
    estimator : BaseEstimator
        Unfitted classification estimator.
    X_train : pd.DataFrame | np.ndarray
        Training features.
    y_train : pd.Series | np.ndarray
        Training labels.
    X_test : pd.DataFrame | np.ndarray
        Test features.
    y_test : pd.Series | np.ndarray
        Test labels.
    param_grid : dict[str, Any] | None, default=None
        Hyperparameter grid or distribution dictionary.
    search_type : {'grid', 'random'}, default='grid'
        Hyperparameter search strategy.
    scoring : str, default='f1_weighted'
        Cross-validation scoring metric.
    cv : int, default=5
        Number of CV splits.
    n_iter : int, default=20
        Number of iterations for randomized search.
    average : str, default='weighted'
        Averaging mode for multi-class precision, recall, and F1 metrics.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``'model'``, ``'best_params'``, ``'accuracy'``,
        ``'precision'``, ``'recall'``, ``'f1'``, ``'report'``, and ``'cv_results'``.
    """
    best_model, best_params, cv_results = run_hyperparameter_search(
        estimator=estimator,
        X_train=X_train,
        y_train=y_train,
        param_grid=param_grid,
        search_type=search_type,
        scoring=scoring,
        cv=cv,
        n_iter=n_iter,
    )

    y_pred = best_model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(
        precision_score(y_test, y_pred, average=average, zero_division=0)
    )
    rec = float(recall_score(y_test, y_pred, average=average, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average=average, zero_division=0))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    return {
        "model": best_model,
        "best_params": best_params,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "report": report,
        "cv_results": cv_results,
    }