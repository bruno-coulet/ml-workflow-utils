"""
================================================================================
Module: cleaning_utils.py
Description: Generic utilities for data diagnostics, vectorized text cleaning,
             and leakage-safe train/test cleaning workflows using pandas and NumPy.
Author: Data / ML Utility Suite
Python: >= 3.10
================================================================================
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute data types, missing counts, and fill rates for each column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to inspect.

    Returns
    -------
    pd.DataFrame
        Summary DataFrame with columns ``['dtype', 'missing_count', 'fill_rate_pct']``
        sorted by ``missing_count`` descending.
    """
    total_rows = len(df)
    missing_count = df.isna().sum()
    fill_rate_pct = (
        (df.count() / total_rows * 100).round(2)
        if total_rows > 0
        else pd.Series(0.0, index=df.columns)
    )
    return pd.DataFrame(
        {
            "dtype": df.dtypes,
            "missing_count": missing_count,
            "fill_rate_pct": fill_rate_pct,
        }
    ).sort_values(by="missing_count", ascending=False)


def count_duplicates(
    df: pd.DataFrame, subset: Iterable[str] | None = None
) -> int:
    """Count duplicated rows in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    subset : Iterable[str] | None, default=None
        Optional column names used to identify duplicates.

    Returns
    -------
    int
        Number of duplicate records (keeping the first occurrence).
    """
    cols = list(subset) if subset is not None else None
    return int(df.duplicated(subset=cols, keep="first").sum())


def get_special_columns(
    df: pd.DataFrame, max_modalities: int = 20
) -> dict[str, list[str]]:
    """Categorize DataFrame columns by structural and cardinality properties.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to analyze.
    max_modalities : int, default=20
        Unique non-null value threshold above which text/categorical columns
        are flagged as high cardinality.

    Returns
    -------
    dict[str, list[str]]
        Dictionary with keys ``'empty'``, ``'constant'``, ``'numeric'``,
        ``'categorical'``, ``'high_cardinality'``, and ``'boolean'``.
    """
    string_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    boolean_cols: list[str] = []
    for col in df.columns:
        non_null = set(df[col].dropna().unique())
        if non_null and non_null.issubset({True, False, 0, 1}) and all(
            isinstance(v, (bool, np.bool_, int, np.integer)) for v in non_null
        ):
            boolean_cols.append(col)

    return {
        "empty": df.columns[df.isna().all()].tolist(),
        "constant": df.columns[df.nunique(dropna=False) <= 1].tolist(),
        "numeric": df.select_dtypes(include=["number"]).columns.tolist(),
        "categorical": string_cols,
        "high_cardinality": [
            col
            for col in string_cols
            if df[col].nunique(dropna=True) > max_modalities
        ],
        "boolean": boolean_cols,
    }


def normalize_text_columns(
    df: pd.DataFrame,
    columns: Iterable[str] | None = None,
    null_tokens: Iterable[str] = ("nan", "none", "null", ""),
) -> pd.DataFrame:
    """Normalize text columns by lowercasing, stripping accents, and standardizing nulls.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : Iterable[str] | None, default=None
        Specific columns to normalize. If ``None``, selects object/string columns.
    null_tokens : Iterable[str], default=('nan', 'none', 'null', '')
        Lowercased string tokens converted back to ``np.nan``.

    Returns
    -------
    pd.DataFrame
        Copy of the DataFrame with normalized text columns.
    """
    result = df.copy()
    target_cols = (
        list(columns)
        if columns is not None
        else result.select_dtypes(include=["object", "string"]).columns.tolist()
    )
    tokens_to_na = {t.lower() for t in null_tokens}

    for col in target_cols:
        if col not in result.columns:
            continue
        non_na_mask = result[col].notna()
        series = result.loc[non_na_mask, col].astype(str).str.strip().str.lower()
        series = series.str.normalize("NFD").str.replace(
            r"[\u0300-\u036f]", "", regex=True
        )
        series = series.replace({tok: np.nan for tok in tokens_to_na})
        result[col] = result[col].astype("object")
        result.loc[non_na_mask, col] = series

    return result


def fit_clean_state(
    X_train: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """Fit cleaning statistics exclusively on training features to prevent leakage.

    Supported keys in ``config``:
    - ``drop_na_threshold`` (float, default=1.0): Drop columns with missing fraction
      strictly greater than this threshold.
    - ``columns_to_drop`` (list[str], default=[]): Explicit columns to remove.
    - ``mode_cols`` (list[str], default=[]): Columns imputed with training mode.
    - ``replace_maps`` (dict[str, dict[Any, Any]], default={}): Value replacements
      applied before numeric coercion/imputation.
    - ``numeric_median_cols`` (list[str], default=[]): Columns coerced to numeric
      and imputed with training median.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature DataFrame.
    config : dict[str, Any]
        Cleaning configuration dictionary.

    Returns
    -------
    dict[str, Any]
        Fitted cleaning state to pass into :func:`transform_clean`.
    """
    X = X_train.copy()
    state: dict[str, Any] = {
        "modes": {},
        "medians": {},
        "cols_to_drop": [],
        "replace_maps": dict(config.get("replace_maps", {})),
    }

    threshold = float(config.get("drop_na_threshold", 1.0))
    high_na_cols = X.columns[X.isna().mean() > threshold].tolist()
    explicit_drop = [c for c in config.get("columns_to_drop", []) if c in X.columns]
    cols_to_drop = list(dict.fromkeys(high_na_cols + explicit_drop))
    state["cols_to_drop"] = cols_to_drop
    X = X.drop(columns=cols_to_drop, errors="ignore")

    for col, mapping in state["replace_maps"].items():
        if col in X.columns:
            X[col] = X[col].replace(mapping)

    for col in config.get("mode_cols", []):
        if col in X.columns:
            modes = X[col].dropna().mode()
            if not modes.empty:
                state["modes"][col] = modes.iloc[0]
                X[col] = X[col].fillna(state["modes"][col])

    for col in config.get("numeric_median_cols", []):
        if col in X.columns:
            coerced = pd.to_numeric(X[col], errors="coerce")
            median_val = coerced.median()
            if pd.notna(median_val):
                state["medians"][col] = float(median_val)

    return state


def transform_clean(
    X: pd.DataFrame, state: dict[str, Any]
) -> pd.DataFrame:
    """Apply a fitted cleaning state to train, validation, test, or inference data.

    Parameters
    ----------
    X : pd.DataFrame
        Feature DataFrame to transform.
    state : dict[str, Any]
        State dictionary produced by :func:`fit_clean_state`.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with leakage-free imputations applied.
    """
    out = X.copy()

    cols_to_drop = state.get("cols_to_drop", [])
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop, errors="ignore")

    for col, mapping in state.get("replace_maps", {}).items():
        if col in out.columns:
            out[col] = out[col].replace(mapping)

    for col, mode_val in state.get("modes", {}).items():
        if col in out.columns:
            out[col] = out[col].fillna(mode_val)

    for col, median_val in state.get("medians", {}).items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(median_val)

    return out


def fit_transform_clean(
    X_train: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit cleaning state on training data and return cleaned training features.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature DataFrame.
    config : dict[str, Any]
        Cleaning configuration dictionary.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned training DataFrame and fitted state dictionary.
    """
    state = fit_clean_state(X_train, config)
    cleaned_train = transform_clean(X_train, state)
    return cleaned_train, state