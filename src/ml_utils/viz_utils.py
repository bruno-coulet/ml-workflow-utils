"""
================================================================================
Module: viz_utils.py
Description: Reusable visualization helpers for training learning curves and
             classification confusion matrices, saved directly to disk for
             MLflow artifact logging.
Author: Data / ML Utility Suite
Python: >= 3.10
================================================================================
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def save_learning_curves(
    history: Any,
    output_path: str | Path,
    metric: str = "accuracy",
    loss_key: str = "loss",
    title_prefix: str = "",
    figsize: tuple[float, float] = (12.0, 4.5),
    dpi: int = 150,
    close: bool = True,
) -> Path:
    """Plot and save training/validation loss and metric learning curves.

    Parameters
    ----------
    history : keras.callbacks.History | Mapping[str, Sequence[float]]
        Training history object (with a ``.history`` attribute) or metric
        dictionary mapping metric names to per-epoch value sequences.
    output_path : str | Path
        Destination file path for the saved figure (e.g., ``'curves.png'``).
    metric : str, default='accuracy'
        Primary metric key to plot alongside ``loss_key``. Expects
        ``f'val_{metric}'`` when validation history is available.
    loss_key : str, default='loss'
        Training loss key. Expects ``f'val_{loss_key}'`` for validation loss.
    title_prefix : str, default=''
        Optional prefix prepended to subplot titles.
    figsize : tuple[float, float], default=(12.0, 4.5)
        Matplotlib figure size ``(width, height)`` in inches.
    dpi : int, default=150
        Resolution used when saving the figure.
    close : bool, default=True
        Whether to close the figure after saving to free memory.

    Returns
    -------
    Path
        Resolved path to the saved image file.
    """
    hist_dict: Mapping[str, Sequence[float]] = (
        history.history if hasattr(history, "history") else history
    )
    if not isinstance(hist_dict, Mapping) or not hist_dict:
        raise ValueError(
            "history must be a non-empty mapping or a Keras History object."
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prefix = f"{title_prefix} - " if title_prefix else ""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Loss subplot
    ax_loss = axes[0]
    if loss_key in hist_dict:
        epochs = range(1, len(hist_dict[loss_key]) + 1)
        ax_loss.plot(epochs, hist_dict[loss_key], label=f"Train {loss_key}")
    val_loss_key = f"val_{loss_key}"
    if val_loss_key in hist_dict:
        epochs = range(1, len(hist_dict[val_loss_key]) + 1)
        ax_loss.plot(epochs, hist_dict[val_loss_key], label=f"Val {loss_key}")
    ax_loss.set_title(f"{prefix}Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(True, linestyle="--", alpha=0.4)

    # Metric subplot
    ax_metric = axes[1]
    if metric in hist_dict:
        epochs = range(1, len(hist_dict[metric]) + 1)
        ax_metric.plot(epochs, hist_dict[metric], label=f"Train {metric}")
    val_metric_key = f"val_{metric}"
    if val_metric_key in hist_dict:
        epochs = range(1, len(hist_dict[val_metric_key]) + 1)
        ax_metric.plot(epochs, hist_dict[val_metric_key], label=f"Val {metric}")
    ax_metric.set_title(f"{prefix}{metric.capitalize()}")
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel(metric.capitalize())
    ax_metric.legend()
    ax_metric.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)

    return out_path


def save_confusion_matrix(
    y_true: Sequence[Any] | np.ndarray,
    y_pred: Sequence[Any] | np.ndarray,
    output_path: str | Path,
    class_names: Sequence[str] | None = None,
    normalize: str | None = None,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
    figsize: tuple[float, float] = (8.0, 6.5),
    dpi: int = 150,
    close: bool = True,
) -> Path:
    """Compute, plot, and save a classification confusion matrix.

    Parameters
    ----------
    y_true : Sequence[Any] | np.ndarray
        Ground-truth target labels.
    y_pred : Sequence[Any] | np.ndarray
        Predicted labels aligned with ``y_true``.
    output_path : str | Path
        Destination file path for the saved figure (e.g., ``'cm.png'``).
    class_names : Sequence[str] | None, default=None
        Optional display labels for classes.
    normalize : {'true', 'pred', 'all'} | None, default=None
        Normalization mode passed to ``sklearn.metrics.confusion_matrix``.
    title : str, default='Confusion Matrix'
        Title displayed above the matrix.
    cmap : str, default='Blues'
        Matplotlib colormap name.
    figsize : tuple[float, float], default=(8.0, 6.5)
        Matplotlib figure size ``(width, height)`` in inches.
    dpi : int, default=150
        Resolution used when saving the figure.
    close : bool, default=True
        Whether to close the figure after saving to free memory.

    Returns
    -------
    Path
        Resolved path to the saved image file.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    values_format = ".2f" if normalize else "d"

    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )
    disp.plot(ax=ax, cmap=cmap, values_format=values_format, colorbar=True)
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)

    return out_path