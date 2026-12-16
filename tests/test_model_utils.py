import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge

from ml_utils.model_utils import evaluate_classifier, evaluate_regressor


def test_evaluate_regressor_with_grid_search() -> None:
    X, y = make_regression(
        n_samples=60, n_features=5, noise=0.5, random_state=42
    )
    X_df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    y_ser = pd.Series(y)

    res = evaluate_regressor(
        estimator=Ridge(),
        X_train=X_df.iloc[:45],
        y_train=y_ser.iloc[:45],
        X_test=X_df.iloc[45:],
        y_test=y_ser.iloc[45:],
        param_grid={"alpha": [0.1, 1.0]},
        cv=3,
    )
    assert "r2" in res and "rmse" in res and "mae" in res
    assert res["best_params"]["alpha"] in {0.1, 1.0}
    assert np.isfinite(res["r2"])


def test_evaluate_classifier() -> None:
    X, y = make_classification(
        n_samples=60, n_features=4, n_informative=3, n_redundant=0, random_state=42
    )
    res = evaluate_classifier(
        estimator=LogisticRegression(max_iter=200),
        X_train=X[:45],
        y_train=y[:45],
        X_test=X[45:],
        y_test=y[45:],
        param_grid={"C": [0.1, 1.0]},
        cv=3,
    )
    assert 0.0 <= res["accuracy"] <= 1.0
    assert 0.0 <= res["f1"] <= 1.0
    assert "report" in res