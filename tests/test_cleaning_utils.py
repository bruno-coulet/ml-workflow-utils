import numpy as np
import pandas as pd

from ml_utils.cleaning_utils import (
    count_duplicates,
    fit_transform_clean,
    get_missing_summary,
    get_special_columns,
    normalize_text_columns,
    transform_clean,
)


def test_get_missing_summary_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0, 1.0],
            "b": ["x", "y", "z", "x"],
        }
    )
    summary = get_missing_summary(df)
    assert list(summary.columns) == ["dtype", "missing_count", "fill_rate_pct"]
    assert summary.index[0] == "a"
    assert summary.loc["a", "missing_count"] == 1
    assert summary.loc["a", "fill_rate_pct"] == 75.0
    assert count_duplicates(df) == 1


def test_get_special_columns() -> None:
    df = pd.DataFrame(
        {
            "empty_col": [np.nan, np.nan, np.nan],
            "const_col": ["same", "same", "same"],
            "bool_col": [0, 1, 1],
            "num_col": [10.5, 20.0, 30.2],
            "high_card_col": [f"id_{i}" for i in range(25)][:3],
        }
    )
    special = get_special_columns(df, max_modalities=2)
    assert "empty_col" in special["empty"]
    assert "const_col" in special["constant"]
    assert "bool_col" in special["boolean"]
    assert "high_card_col" in special["high_cardinality"]


def test_normalize_text_columns() -> None:
    df = pd.DataFrame(
        {
            "label": ["  Été  ", "NaN", "Café"],
            "num": [1, 2, 3],
        }
    )
    cleaned = normalize_text_columns(df)
    assert cleaned.loc[0, "label"] == "ete"
    assert pd.isna(cleaned.loc[1, "label"])
    assert cleaned.loc[2, "label"] == "cafe"
    assert cleaned["num"].tolist() == [1, 2, 3]


def test_fit_transform_and_transform_clean_no_leakage() -> None:
    train_df = pd.DataFrame(
        {
            "keep_num": [10.0, 20.0, np.nan, 30.0],
            "drop_me": [np.nan, np.nan, np.nan, 1.0],
            "cat": ["a", "b", np.nan, "a"],
        }
    )
    test_df = pd.DataFrame(
        {
            "keep_num": [np.nan, 100.0],
            "drop_me": [5.0, 6.0],
            "cat": [np.nan, "b"],
        }
    )
    config = {
        "drop_na_threshold": 0.5,
        "mode_cols": ["cat"],
        "numeric_median_cols": ["keep_num"],
    }

    train_out, state = fit_transform_clean(train_df, config)
    test_out = transform_clean(test_df, state)

    assert "drop_me" not in train_out.columns
    assert "drop_me" not in test_out.columns
    # Train median of [10, 20, 30] is 20.0 (must not leak 100.0 from test)
    assert test_out.loc[0, "keep_num"] == 20.0
    assert test_out.loc[0, "cat"] == "a"