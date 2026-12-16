import numpy as np
import pandas as pd
import pytest

from ml_utils.preprocessing_utils import (
    drop_collinear_features,
    find_correlated_pairs,
    fit_transform_splits,
    infer_feature_groups,
    rank_target_correlations,
    select_existing_features,
)


def test_feature_selection_and_group_inference() -> None:
    df = pd.DataFrame(
        {
            "bin_flag": [0, 1, 0, 1],
            "cat_city": ["Paris", "Lyon", "Nice", "Paris"],
            "cont_area": [45.5, 62.0, 80.2, 55.1],
            "target": [100, 150, 200, 120],
        }
    )
    assert select_existing_features(["cat_city", "missing_col"], df.columns) == [
        "cat_city"
    ]
    groups = infer_feature_groups(df, target_col="target")
    assert groups["binary"] == ["bin_flag"]
    assert "cat_city" in groups["categorical"]
    assert "cont_area" in groups["continuous"]


def test_correlations_and_drop_collinear() -> None:
    X = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0],
            "f1_dup": [2.0, 4.0, 6.0, 8.0],
            "f2": [10.0, 5.0, 2.0, 1.0],
        }
    )
    y = pd.Series([2.0, 4.0, 6.0, 8.0])

    pairs = find_correlated_pairs(X, threshold=0.95)
    assert any(set(p[:2]) == {"f1", "f1_dup"} for p in pairs)

    ranked = rank_target_correlations(X, y, top_n=2)
    assert len(ranked) == 2

    reduced, dropped = drop_collinear_features(X, y, threshold=0.95)
    assert len(dropped) == 1
    assert dropped[0] in {"f1", "f1_dup"}
    assert dropped[0] not in reduced.columns


def test_fit_transform_splits_shapes() -> None:
    X_train = pd.DataFrame({"num": [1.0, 2.0, 3.0], "cat": ["a", "b", "a"]})
    X_val = pd.DataFrame({"num": [4.0], "cat": ["c"]})
    X_test = pd.DataFrame({"num": [5.0], "cat": ["b"]})

    tr, va, te, transformer = fit_transform_splits(X_train, X_val=X_val, X_test=X_test)
    assert transformer is not None
    assert tr.shape[0] == 3
    assert va is not None and va.shape[0] == 1
    assert te is not None and te.shape[0] == 1
    assert tr.shape[1] == va.shape[1] == te.shape[1]


def test_fit_transform_splits_empty_raises() -> None:
    empty_df = pd.DataFrame(index=[0, 1])
    with pytest.raises(ValueError):
        fit_transform_splits(empty_df)