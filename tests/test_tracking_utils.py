from pathlib import Path

import mlflow
import pytest

from ml_utils.tracking_utils import (
    ensure_experiment,
    flatten_classification_report,
    log_training_run,
)


def test_flatten_classification_report() -> None:
    report = {
        "0": {"precision": 0.8, "recall": 0.9, "f1-score": 0.847},
        "accuracy": 0.85,
        "macro avg": {"precision": 0.8, "recall": 0.9, "f1-score": 0.847},
    }
    flat = flatten_classification_report(report)
    assert flat["accuracy"] == 0.85
    assert flat["0_f1_score"] == 0.847
    assert flat["macro_avg_precision"] == 0.8


def test_log_training_run_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    tracking_uri = f"file:{tmp_path / 'mlruns'}"
    artifact_file = tmp_path / "notes.txt"
    artifact_file.write_text("run note", encoding="utf-8")

    exp_id = ensure_experiment("unit_test_exp", tracking_uri=tracking_uri)
    assert exp_id is not None

    run_id = log_training_run(
        run_name="test_run",
        params={"lr": 0.01, "batch_size": 32},
        metrics={"val_loss": 0.25},
        history={"loss": [0.6, 0.3]},
        artifacts={artifact_file: "configs"},
        tracking_uri=tracking_uri,
    )

    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.data.params["lr"] == "0.01"
    assert run.data.metrics["val_loss"] == 0.25