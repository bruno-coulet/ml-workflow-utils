# `ml-utils`

Reusable Python utilities for data cleaning, tabular preprocessing, model evaluation, and MLflow experiment tracking across data analysis, machine learning, deep learning, and AI projects.

## Repository Structure

```text
.
├── pyproject.toml
├── README.md
├── src/
│   └── ml_utils/
│       ├── __init__.py
│       ├── cleaning_utils.py
│       ├── preprocessing_utils.py
│       ├── model_utils.py
│       └── tracking_utils.py
└── tests/
    ├── test_cleaning_utils.py
    ├── test_preprocessing_utils.py
    ├── test_model_utils.py
    └── test_tracking_utils.py
```

## Installation
Install in editable mode for local development across projects:

```Bash
pip install -e ".[dev]"
```
Or install a tagged version directly from GitHub in another project environment:

```Bash
pip install "git+[https://github.com/](https://github.com/)<your-org>/ml-workflow-utils.git@v0.1.0"
```

## Modules Overview

- ``cleaning_utils.py``:

Missing-value summaries, duplicate counts, column type/cardinality inspection, vectorized text normalization, and leakage-free fit_clean_state / transform_clean / fit_transform_clean.

- ``preprocessing_utils.py``:

Feature selection helpers, binary/categorical/continuous feature inference, collinearity & target correlation analysis, and ColumnTransformer builders (build_tabular_preprocessor, fit_transform_splits).

- ``model_utils.py``:

Hyperparameter search (GridSearchCV / RandomizedSearchCV) and standardized regression & classification evaluation (evaluate_regressor, evaluate_classifier).

- ``tracking_utils.py``:

MLflow tracking URI resolution, experiment creation/restoration, classification report flattening, epoch history logging, artifact logging, and unified run tracking (log_training_run).

### Quick Usage Example
```Python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from ml_utils.cleaning_utils import fit_transform_clean, transform_clean
from ml_utils.model_utils import evaluate_regressor
from ml_utils.preprocessing_utils import fit_transform_splits

train_df = pd.DataFrame(
    {
        "city": ["Paris", "Lyon", "Marseille", "Paris"],
        "rooms": [2.0, 3.0, None, 4.0],
        "price": [250000.0, 210000.0, 185000.0, 340000.0],
    }
)
test_df = pd.DataFrame(
    {
        "city": ["Lyon", "Nice"],
        "rooms": [None, 2.0],
        "price": [220000.0, 270000.0],
    }
)

clean_cfg = {
    "drop_na_threshold": 0.5,
    "numeric_median_cols": ["rooms"],
}
X_train_clean, clean_state = fit_transform_clean(
    train_df.drop(columns=["price"]), clean_cfg
)
X_test_clean = transform_clean(test_df.drop(columns=["price"]), clean_state)

X_tr, X_te, _, _ = fit_transform_splits(X_train_clean, X_test=X_test_clean)
results = evaluate_regressor(
    estimator=RandomForestRegressor(n_estimators=20, random_state=42),
    X_train=X_tr,
    y_train=train_df["price"],
    X_test=X_te,
    y_test=test_df["price"],
)
print(results["r2"], results["mae"])
```

## Running Tests

Install the package with test dependencies (`pytest`):

```bash
pip install -e ".[dev]"
````

Run the test suite:
```Bash
pytest
```

