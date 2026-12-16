"""
================================================================================
Module: preprocessing_utils.py
Description: Generic feature typing, collinearity diagnostics, and Scikit-Learn
             preprocessing pipeline helpers without data leakage.
Author: Data / ML Utility Suite
Python: >= 3.10
================================================================================
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def select_existing_features(
    features: Iterable[str], available_columns: Iterable[str]
) -> list[str]:
    """Filter requested feature names to keep only columns present in a DataFrame.

    Parameters
    ----------
    features : Iterable[str]
        Desired feature names in priority order.
    available_columns : Iterable[str]
        Columns present in the target DataFrame.

    Returns
    -------
    list[str]
        Existing column names preserving original order.
    """
    available_set = set(available_columns)
    return [col for col in features if col in available_set]


def infer_feature_groups(
    df: pd.DataFrame,
    target_col: str | None = None,
    explicit_categorical: Iterable[str] = (),
    explicit_numeric: Iterable[str] = (),
    discrete_int_threshold: int = 15,
) -> dict[str, list[str]]:
    """Infer binary, categorical, and continuous feature groups from a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    target_col : str | None, default=None
        Optional target column name to exclude from feature groups.
    explicit_categorical : Iterable[str], default=()
        Column names forced into the ``'categorical'`` group if present.
    explicit_numeric : Iterable[str], default=()
        Column names forced into the ``'continuous'`` group if present.
    discrete_int_threshold : int, default=15
        Maximum unique values for non-binary integers treated as categorical
        when not explicitly specified.

    Returns
    -------
    dict[str, list[str]]
        Dictionary with keys ``'binary'``, ``'categorical'``, and ``'continuous'``.
    """
    forced_cat = set(explicit_categorical)
    forced_num = set(explicit_numeric)

    binary_cols: list[str] = []
    categorical_cols: list[str] = []
    continuous_cols: list[str] = []

    for col in df.columns:
        if col == target_col:
            continue
        series = df[col].dropna()
        unique_vals = set(series.unique())
        n_unique = len(unique_vals)

        if col in forced_cat:
            categorical_cols.append(col)
        elif col in forced_num:
            continuous_cols.append(col)
        elif unique_vals.issubset({0, 1}) and n_unique <= 2:
            binary_cols.append(col)
        elif pd.api.types.is_float_dtype(series):
            continuous_cols.append(col)
        elif pd.api.types.is_integer_dtype(series):
            if n_unique <= discrete_int_threshold:
                categorical_cols.append(col)
            else:
                continuous_cols.append(col)
        else:
            categorical_cols.append(col)

    return {
        "binary": binary_cols,
        "categorical": categorical_cols,
        "continuous": continuous_cols,
    }


def find_correlated_pairs(
    X: pd.DataFrame,
    threshold: float = 0.8,
    method: str = "pearson",
) -> list[tuple[str, str, float]]:
    """Find numeric feature pairs whose absolute correlation exceeds a threshold.

    Parameters
    ----------
    X : pd.DataFrame
        Feature DataFrame.
    threshold : float, default=0.8
        Minimum absolute correlation threshold (strictly greater than).
    method : str, default='pearson'
        Correlation method supported by ``DataFrame.corr``.

    Returns
    -------
    list[tuple[str, str, float]]
        Sorted list of ``(feature_a, feature_b, abs_correlation)`` tuples.
    """
    numeric_df = X.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return []

    corr_abs = numeric_df.corr(method=method).abs()
    pairs: list[tuple[str, str, float]] = []
    cols = corr_abs.columns

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_abs.iloc[i, j])
            if not np.isnan(val) and val > threshold:
                pairs.append((str(cols[i]), str(cols[j]), val))

    return sorted(pairs, key=lambda item: item[2], reverse=True)


def rank_target_correlations(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    top_n: int | None = 10,
    method: str = "pearson",
) -> pd.Series:
    """Rank numeric features by absolute correlation with a numeric target.

    Parameters
    ----------
    X : pd.DataFrame
        Feature DataFrame.
    y : pd.Series | np.ndarray
        Target values aligned with ``X``.
    top_n : int | None, default=10
        Number of top features to return, or ``None`` for all numeric features.
    method : str, default='pearson'
        Correlation method supported by ``DataFrame.corr``.

    Returns
    -------
    pd.Series
        Absolute correlations sorted descending.
    """
    numeric_df = X.select_dtypes(include=[np.number]).copy()
    target_series = pd.Series(y, index=X.index, name="__target__")
    combined = pd.concat([numeric_df, target_series], axis=1)

    scores = (
        combined.corr(method=method)["__target__"]
        .drop(labels=["__target__"], errors="ignore")
        .abs()
        .dropna()
        .sort_values(ascending=False)
    )
    return scores.head(top_n) if top_n is not None else scores


def drop_collinear_features(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    threshold: float = 0.9,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop redundant numeric features while keeping the feature more correlated with y.

    Parameters
    ----------
    X : pd.DataFrame
        Feature DataFrame.
    y : pd.Series | np.ndarray
        Target vector used to break ties in favor of higher target correlation.
    threshold : float, default=0.9
        Absolute inter-feature correlation threshold above which features are
        considered redundant.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        Filtered feature DataFrame and sorted list of dropped column names.
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return X.copy(), []

    target_scores = rank_target_correlations(
        X[numeric_cols], y, top_n=None, method="pearson"
    ).fillna(0.0)
    corr_abs = X[numeric_cols].corr().abs()

    to_drop: set[str] = set()
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            col_a = numeric_cols[i]
            col_b = numeric_cols[j]
            if corr_abs.loc[col_a, col_b] > threshold:
                score_a = float(target_scores.get(col_a, 0.0))
                score_b = float(target_scores.get(col_b, 0.0))
                if score_a >= score_b:
                    to_drop.add(col_b)
                else:
                    to_drop.add(col_a)

    dropped = sorted(to_drop)
    return X.drop(columns=dropped, errors="ignore"), dropped


def build_tabular_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    scaler: BaseEstimator | None = None,
    numeric_imputer_strategy: str = "median",
    categorical_imputer_strategy: str = "most_frequent",
) -> ColumnTransformer:
    """Build a reusable Scikit-Learn ColumnTransformer for tabular features.

    Parameters
    ----------
    numeric_columns : list[str]
        Numeric feature names.
    categorical_columns : list[str]
        Categorical feature names.
    scaler : BaseEstimator | None, default=None
        Scaler applied after numeric imputation (defaults to ``RobustScaler()``).
    numeric_imputer_strategy : str, default='median'
        Imputation strategy for numeric columns.
    categorical_imputer_strategy : str, default='most_frequent'
        Imputation strategy for categorical columns.

    Returns
    -------
    ColumnTransformer
        Unfitted Scikit-Learn column transformer.
    """
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_columns:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=numeric_imputer_strategy))
        ]
        if scaler is not None:
            num_steps.append(("scaler", clone(scaler)))
        else:
            num_steps.append(("scaler", RobustScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_columns))

    if categorical_columns:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy=categorical_imputer_strategy)),
                (
                    "encoder",
                    OneHotEncoder(
                        drop="first", handle_unknown="ignore", sparse_output=False
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_columns))

    if not transformers:
        raise ValueError(
            "At least one non-empty list of numeric or categorical columns is required."
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def fit_transform_splits(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame | None = None,
    X_test: pd.DataFrame | None = None,
    numeric_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
    scaler: BaseEstimator | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, ColumnTransformer]:
    """Fit a tabular ColumnTransformer on X_train and transform val/test splits.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature DataFrame.
    X_val : pd.DataFrame | None, default=None
        Optional validation feature DataFrame.
    X_test : pd.DataFrame | None, default=None
        Optional test feature DataFrame.
    numeric_columns : list[str] | None, default=None
        Numeric columns; inferred automatically if ``None``.
    categorical_columns : list[str] | None, default=None
        Categorical columns; inferred automatically if ``None``.
    scaler : BaseEstimator | None, default=None
        Scaler passed to :func:`build_tabular_preprocessor`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None, np.ndarray | None, ColumnTransformer]
        Transformed train matrix, optional validation matrix, optional test matrix,
        and the fitted ``ColumnTransformer``.
    """
    num_cols = (
        numeric_columns
        if numeric_columns is not None
        else X_train.select_dtypes(include=[np.number]).columns.tolist()
    )
    cat_cols = (
        categorical_columns
        if categorical_columns is not None
        else X_train.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
    )

    preprocessor = build_tabular_preprocessor(
        numeric_columns=num_cols,
        categorical_columns=cat_cols,
        scaler=scaler,
    )
    X_train_out = preprocessor.fit_transform(X_train)
    X_val_out = preprocessor.transform(X_val) if X_val is not None else None
    X_test_out = preprocessor.transform(X_test) if X_test is not None else None

    return X_train_out, X_val_out, X_test_out, preprocessor