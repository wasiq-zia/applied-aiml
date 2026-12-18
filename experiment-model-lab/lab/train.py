"""Fit and score tabular models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from lab.catalog import MODEL_BY_ID
from lab.data import infer_task_from_target
from lab.metrics import classification_metrics, regression_metrics
from lab.models.numpy_net import NumpyMLP
from lab.models.tabular import build_tabular_estimator, parse_hidden_layers
from lab.preprocess import prepare_tabular_features, transform_tabular_features


class ScaledTargetModel:
    """Fit a regressor on a standardized target, then map predictions back."""

    def __init__(self, inner):
        self.inner = inner
        self.y_scaler = StandardScaler()

    def fit(self, x, y):
        y_scaled = self.y_scaler.fit_transform(np.asarray(y, dtype=float).reshape(-1, 1)).ravel()
        self.inner.fit(x, y_scaled)
        return self

    def predict(self, x):
        pred = np.asarray(self.inner.predict(x), dtype=float)
        return self.y_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()

    @property
    def loss_curve_(self):
        return getattr(self.inner, "loss_curve_", None)

    @property
    def loss_history(self):
        return getattr(self.inner, "loss_history", None)


def _encode_target(target: pd.Series, task: str):
    if task == "regression":
        y = pd.to_numeric(target, errors="coerce")
        if y.isna().any():
            raise ValueError("Regression targets must be numeric.")
        return y.to_numpy(dtype=float), None
    encoder = LabelEncoder()
    y = encoder.fit_transform(target.astype(str))
    if len(encoder.classes_) < 2:
        raise ValueError("Classification needs at least two target classes.")
    return y, encoder


def run_tabular_experiment(
    features: pd.DataFrame,
    target: pd.Series | None,
    model_id: str,
    params: dict[str, Any],
    prepare: bool,
    use_regularization: bool,
) -> dict[str, Any]:
    spec = MODEL_BY_ID[model_id]
    if target is None:
        raise ValueError("A target column is required to train and score this model.")
    task = spec["task"]
    if task == "auto":
        task = infer_task_from_target(target)
    if len(features) < 20:
        raise ValueError("Need at least 20 rows to train and score a model.")

    y, encoder = _encode_target(target, task)
    stratify = y if task == "classification" else None
    try:
        x_train_df, x_test_df, y_train, y_test = train_test_split(
            features,
            y,
            test_size=float(params.get("test_size", 0.2)),
            random_state=int(params.get("random_state", 42)),
            stratify=stratify,
        )
    except ValueError as exc:
        raise ValueError(f"Could not split the table: {exc}") from exc

    x_train, transformer, feature_names = prepare_tabular_features(x_train_df, prepare)
    x_test = transform_tabular_features(x_test_df, transformer, prepare, feature_names)
    random_state = int(params.get("random_state", 42))

    loss_history = None
    estimator = None
    if model_id == "numpy_mlp":
        n_outputs = 1 if task == "regression" or len(np.unique(y_train)) == 2 else len(np.unique(y_train))
        estimator = NumpyMLP(
            hidden_layers=parse_hidden_layers(params.get("hidden_layers", "32,16")),
            task=task,
            n_outputs=n_outputs,
            learning_rate=float(params.get("learning_rate", 0.05)),
            epochs=int(params.get("max_iter", 200)),
            weight_decay=float(params.get("alpha", 0.0005)) if use_regularization else 0.0,
            random_state=random_state,
        )
        if task == "regression":
            estimator = ScaledTargetModel(estimator)
        estimator.fit(x_train, y_train)
        y_pred = estimator.predict(x_test)
        y_train_pred = estimator.predict(x_train)
        y_proba = estimator.predict_proba(x_test) if task == "classification" else None
        loss_history = estimator.loss_history
    else:
        estimator = build_tabular_estimator(
            model_id, task, params, use_regularization, random_state
        )
        if model_id == "mlp_regressor":
            estimator = ScaledTargetModel(estimator)
        estimator.fit(x_train, y_train)
        y_pred = estimator.predict(x_test)
        y_train_pred = estimator.predict(x_train)
        y_proba = estimator.predict_proba(x_test) if hasattr(estimator, "predict_proba") else None
        if getattr(estimator, "loss_curve_", None) is not None:
            loss_history = list(estimator.loss_curve_)
        elif hasattr(estimator, "named_steps") and hasattr(estimator.named_steps.get("model"), "loss_curve_"):
            loss_history = list(estimator.named_steps["model"].loss_curve_)

    class_names = None
    y_true_display = y_test
    y_pred_display = y_pred
    y_train_display = y_train
    y_train_pred_display = y_train_pred
    if encoder is not None:
        class_names = list(encoder.classes_)
        y_true_display = encoder.inverse_transform(y_test)
        y_pred_display = encoder.inverse_transform(np.asarray(y_pred).astype(int))
        y_train_display = encoder.inverse_transform(y_train)
        y_train_pred_display = encoder.inverse_transform(np.asarray(y_train_pred).astype(int))

    if task == "regression":
        metrics = regression_metrics(y_test, y_pred)
        train_metrics = regression_metrics(y_train, y_train_pred)
    else:
        metrics = classification_metrics(y_true_display, y_pred_display, y_proba, labels=class_names)
        train_proba = None
        train_metrics = classification_metrics(
            y_train_display, y_train_pred_display, train_proba, labels=class_names
        )

    preview = x_test_df.copy()
    preview["actual"] = y_true_display
    preview["predicted"] = y_pred_display

    return {
        "task": task,
        "metrics": metrics,
        "train_metrics": train_metrics,
        "y_true": y_true_display,
        "y_pred": y_pred_display,
        "y_proba": y_proba,
        "estimator": estimator,
        "transformer": transformer,
        "encoder": encoder,
        "raw_columns": list(features.columns),
        "feature_names": feature_names,
        "class_names": class_names,
        "x_test": x_test,
        "y_test_model": y_test,
        "loss_history": loss_history,
        "preview": preview,
        "predict_only": False,
        "setup": {
            "model_id": model_id,
            "model_name": spec["name"],
            "prepare": prepare,
            "regularization": use_regularization,
            "n_train": int(len(x_train_df)),
            "n_test": int(len(x_test_df)),
            "params": params,
        },
    }


def predict_tabular(features: pd.DataFrame, fitted: dict[str, Any]) -> dict[str, Any]:
    expected = list(fitted["raw_columns"])
    missing = [col for col in expected if col not in features.columns]
    if missing:
        raise ValueError("Predict-only table is missing columns used to fit the model: " + ", ".join(missing))
    frame = features[expected].copy()
    x = transform_tabular_features(
        frame,
        fitted.get("transformer"),
        bool(fitted["prepare"]),
        expected if not fitted["prepare"] else fitted["feature_names"],
    )
    estimator = fitted["estimator"]
    y_pred = estimator.predict(x)
    encoder = fitted.get("encoder")
    if encoder is not None:
        y_pred = encoder.inverse_transform(np.asarray(y_pred).astype(int))
    preview = frame.copy()
    preview["predicted"] = y_pred
    spec = MODEL_BY_ID[fitted["model_id"]]
    return {
        "task": fitted["task"],
        "metrics": {},
        "train_metrics": {},
        "y_true": None,
        "y_pred": y_pred,
        "y_proba": None,
        "estimator": estimator,
        "feature_names": fitted["feature_names"],
        "class_names": fitted.get("class_names"),
        "preview": preview,
        "predict_only": True,
        "setup": {
            "model_id": fitted["model_id"],
            "model_name": spec["name"],
            "prepare": fitted["prepare"],
            "regularization": fitted["regularization"],
            "n_train": fitted["n_train"],
            "n_test": 0,
            "params": fitted.get("params") or {},
        },
    }
