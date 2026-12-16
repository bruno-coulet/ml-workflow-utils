"""
================================================================================
Module: tracking_utils.py
Description: Generic MLflow experiment initialization, metric flattening,
             epoch history logging, and artifact/model tracking helpers.
Author: Data / ML Utility Suite
Python: >= 3.10
================================================================================
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import Experiment
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def resolve_tracking_uri(
    tracking_uri: str | None = None,
    default_uri: str = "file:./mlruns",
    env_var: str = "MLFLOW_TRACKING_URI",
) -> str:
    """Resolve the MLflow tracking URI from explicit argument, env var, or default.

    Parameters
    ----------
    tracking_uri : str | None, default=None
        Explicit URI taking highest priority.
    default_uri : str, default='file:./mlruns'
        Fallback URI if neither ``tracking_uri`` nor environment variable is set.
    env_var : str, default='MLFLOW_TRACKING_URI'
        Environment variable name checked when ``tracking_uri`` is ``None``.

    Returns
    -------
    str
        Resolved tracking URI string.
    """
    if tracking_uri:
        return tracking_uri
    env_uri = os.getenv(env_var)
    return env_uri if env_uri else default_uri


def ensure_experiment(
    experiment_name: str,
    tracking_uri: str | None = None,
    default_uri: str = "file:./mlruns",
) -> str:
    """Create, retrieve, or restore an MLflow experiment and set it active.

    Parameters
    ----------
    experiment_name : str
        Target MLflow experiment name.
    tracking_uri : str | None, default=None
        Optional MLflow tracking URI.
    default_uri : str, default='file:./mlruns'
        Fallback URI when ``tracking_uri`` and env variable are unset.

    Returns
    -------
    str
        Active experiment ID.
    """
    uri = resolve_tracking_uri(tracking_uri=tracking_uri, default_uri=default_uri)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    experiment: Experiment | None = None
    try:
        experiment = client.get_experiment_by_name(experiment_name)
    except MlflowException:
        experiment = None

    if experiment is None:
        try:
            experiment_id = client.create_experiment(experiment_name)
        except MlflowException:
            refreshed = client.get_experiment_by_name(experiment_name)
            experiment_id = refreshed.experiment_id if refreshed else "0"
    elif experiment.lifecycle_stage == "deleted":
        client.restore_experiment(experiment.experiment_id)
        experiment_id = experiment.experiment_id
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_name=experiment_name)
    return experiment_id


def flatten_classification_report(
    report_dict: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, float]:
    """Flatten a scikit-learn classification report dictionary into scalar metrics.

    Parameters
    ----------
    report_dict : Mapping[str, Any]
        Output of ``sklearn.metrics.classification_report(..., output_dict=True)``.
    prefix : str, default=''
        Optional prefix prepended to metric keys.

    Returns
    -------
    dict[str, float]
        Flat mapping of metric names to float values.
    """
    metrics: dict[str, float] = {}
    key_prefix = f"{prefix}_" if prefix else ""

    for label, entry in report_dict.items():
        clean_label = str(label).replace(" ", "_").replace("-", "_")
        if label == "accuracy" and isinstance(entry, (int, float)):
            metrics[f"{key_prefix}accuracy"] = float(entry)
        elif isinstance(entry, Mapping):
            for metric_name in ("precision", "recall", "f1-score"):
                if metric_name in entry and isinstance(
                    entry[metric_name], (int, float)
                ):
                    clean_metric = metric_name.replace("-", "_")
                    metrics[f"{key_prefix}{clean_label}_{clean_metric}"] = float(
                        entry[metric_name]
                    )

    return metrics


def log_epoch_history(
    history: Mapping[str, Sequence[float]] | Sequence[Mapping[str, float]],
) -> None:
    """Log per-epoch training metrics to the active MLflow run.

    Supports either a metric-keyed dict ``{'loss': [0.5, 0.3]}`` or a list of
    epoch dicts ``[{'loss': 0.5}, {'loss': 0.3}]``.

    Parameters
    ----------
    history : Mapping[str, Sequence[float]] | Sequence[Mapping[str, float]]
        Epoch-by-epoch training history.
    """
    if isinstance(history, Mapping):
        if not history:
            return
        max_steps = max((len(vals) for vals in history.values()), default=0)
        for step in range(max_steps):
            step_metrics: dict[str, float] = {}
            for metric_name, values in history.items():
                if step < len(values):
                    step_metrics[metric_name] = float(values[step])
            if step_metrics:
                mlflow.log_metrics(step_metrics, step=step)
    else:
        for step, epoch_dict in enumerate(history):
            scalar_metrics = {
                k: float(v)
                for k, v in epoch_dict.items()
                if isinstance(v, (int, float))
            }
            if scalar_metrics:
                mlflow.log_metrics(scalar_metrics, step=step)


def log_artifacts_if_exist(
    artifacts: Mapping[str, str | Path],
) -> None:
    """Log existing local files or directories as MLflow artifacts.

    Parameters
    ----------
    artifacts : Mapping[str, str | Path]
        Mapping of ``{local_path: artifact_subfolder}``.
    """
    for raw_path, artifact_path in artifacts.items():
        path = Path(raw_path)
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
        elif path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=artifact_path)


def log_training_run(
    run_name: str,
    params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float] | None = None,
    report_dict: Mapping[str, Any] | None = None,
    history: Mapping[str, Sequence[float]] | Sequence[Mapping[str, float]] | None = None,
    artifacts: Mapping[str, str | Path] | None = None,
    figures: Mapping[str, Any] | None = None,
    log_model_fn: Any | None = None,
    tracking_uri: str | None = None,
    default_uri: str = "file:./mlruns",
) -> str:
    """Log parameters, metrics, history, figures, artifacts, and model in a run.

    Parameters
    ----------
    run_name : str
        Name of the MLflow run.
    params : Mapping[str, Any] | None, default=None
        Run hyperparameters logged via ``mlflow.log_params``.
    metrics : Mapping[str, float] | None, default=None
        Summary evaluation metrics logged via ``mlflow.log_metrics``.
    report_dict : Mapping[str, Any] | None, default=None
        Optional classification report dictionary flattened into metrics.
    history : Mapping | Sequence | None, default=None
        Optional per-epoch training history.
    artifacts : Mapping[str, str | Path] | None, default=None
        Optional mapping of ``{local_path: artifact_path}``.
    figures : Mapping[str, Any] | None, default=None
        Optional mapping of ``{artifact_filename: figure_object}``.
    log_model_fn : Callable[[], None] | None, default=None
        Optional zero-arg callable invoked inside the run to log a model
        (e.g., ``lambda: mlflow.sklearn.log_model(clf, "model")``).
    tracking_uri : str | None, default=None
        Optional MLflow tracking URI.
    default_uri : str, default='file:./mlruns'
        Fallback URI if no URI is provided.

    Returns
    -------
    str
        MLflow run ID of the completed run.
    """
    uri = resolve_tracking_uri(tracking_uri=tracking_uri, default_uri=default_uri)
    mlflow.set_tracking_uri(uri)

    with mlflow.start_run(run_name=run_name) as active_run:
        if params:
            clean_params = {
                k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                for k, v in params.items()
            }
            mlflow.log_params(clean_params)

        if history is not None:
            log_epoch_history(history)

        combined_metrics: dict[str, float] = {}
        if metrics:
            combined_metrics.update({k: float(v) for k, v in metrics.items()})
        if report_dict:
            combined_metrics.update(flatten_classification_report(report_dict))
        if combined_metrics:
            mlflow.log_metrics(combined_metrics)

        if figures:
            for filename, fig in figures.items():
                mlflow.log_figure(fig, filename)

        if artifacts:
            log_artifacts_if_exist(artifacts)

        if log_model_fn is not None:
            log_model_fn()

        return active_run.info.run_id