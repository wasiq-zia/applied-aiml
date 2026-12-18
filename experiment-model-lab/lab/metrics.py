"""Scoring helpers for regression, classification, and sequences."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, y_pred, y_proba=None, labels=None) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    average = "binary" if len(np.unique(y_true)) == 2 else "macro"
    pos_label = None
    if average == "binary":
        classes = list(labels) if labels is not None else list(np.unique(np.concatenate([y_true, y_pred])))
        pos_label = classes[-1]
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(
            precision_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0)
        ),
        "F1": float(f1_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0)),
        "Macro F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    metrics["AUC"] = float("nan")
    if y_proba is not None:
        try:
            proba = np.asarray(y_proba)
            if proba.ndim == 1 or proba.shape[1] == 2:
                scores = proba if proba.ndim == 1 else proba[:, 1]
                metrics["AUC"] = float(roc_auc_score(y_true, scores))
            else:
                metrics["AUC"] = float(
                    roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
                )
        except ValueError:
            metrics["AUC"] = float("nan")
    return metrics


def sequence_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def confusion(y_true, y_pred, labels=None):
    return confusion_matrix(y_true, y_pred, labels=labels)
