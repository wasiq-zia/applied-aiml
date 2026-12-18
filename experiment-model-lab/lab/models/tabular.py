"""Scikit-learn estimators used by the lab."""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def parse_hidden_layers(text: str) -> tuple[int, ...]:
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        raise ValueError("Enter hidden layer sizes such as 64,32.")
    sizes = []
    for part in parts:
        value = int(part)
        if value < 2 or value > 256:
            raise ValueError("Each hidden layer must be between 2 and 256 units.")
        sizes.append(value)
    return tuple(sizes)


def build_tabular_estimator(
    model_id: str,
    task: str,
    params: dict[str, Any],
    use_regularization: bool,
    random_state: int,
):
    if model_id == "linear_regression":
        return LinearRegression()
    if model_id == "ridge":
        alpha = float(params.get("alpha", 1.0)) if use_regularization else 0.0
        if alpha <= 0:
            return LinearRegression()
        return Ridge(alpha=alpha, random_state=random_state)
    if model_id == "lasso":
        if not use_regularization:
            return LinearRegression()
        return Lasso(
            alpha=float(params.get("alpha", 0.1)),
            max_iter=int(params.get("max_iter", 4000)),
            random_state=random_state,
        )
    if model_id == "polynomial":
        degree = int(params.get("degree", 2))
        penalty = str(params.get("penalty", "ridge")) if use_regularization else "none"
        alpha = float(params.get("alpha", 1.0))
        if penalty == "ridge":
            estimator = Ridge(alpha=alpha, random_state=random_state)
        elif penalty == "lasso":
            estimator = Lasso(alpha=alpha, max_iter=6000, random_state=random_state)
        else:
            estimator = LinearRegression()
        return Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("model", estimator),
            ]
        )
    if model_id == "logistic_regression":
        c_value = float(params.get("c_value", 1.0)) if use_regularization else 1e6
        return LogisticRegression(
            C=c_value,
            max_iter=int(params.get("max_iter", 1000)),
            random_state=random_state,
        )
    if model_id == "decision_tree":
        max_depth = int(params.get("max_depth", 6)) if use_regularization else None
        return DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=int(params.get("min_samples_leaf", 4)),
            random_state=random_state,
        )
    if model_id == "knn":
        return KNeighborsClassifier(n_neighbors=int(params.get("n_neighbors", 5)))
    if model_id == "naive_bayes":
        return GaussianNB()
    if model_id == "svm":
        c_value = float(params.get("c_value", 1.0)) if use_regularization else 1e3
        kernel = str(params.get("kernel", "rbf"))
        base = SVC(C=c_value, kernel=kernel, random_state=random_state)
        return CalibratedClassifierCV(base, cv=3)
    if model_id == "mlp_regressor":
        alpha = float(params.get("alpha", 0.0001)) if use_regularization else 0.0
        return MLPRegressor(
            hidden_layer_sizes=parse_hidden_layers(params.get("hidden_layers", "64,32")),
            learning_rate_init=float(params.get("learning_rate", 0.001)),
            max_iter=int(params.get("max_iter", 250)),
            alpha=alpha,
            random_state=random_state,
        )
    if model_id == "mlp_classifier":
        alpha = float(params.get("alpha", 0.0001)) if use_regularization else 0.0
        return MLPClassifier(
            hidden_layer_sizes=parse_hidden_layers(params.get("hidden_layers", "64,32")),
            learning_rate_init=float(params.get("learning_rate", 0.001)),
            max_iter=int(params.get("max_iter", 250)),
            alpha=alpha,
            random_state=random_state,
        )
    raise ValueError(f"Unknown tabular model: {model_id} ({task})")
