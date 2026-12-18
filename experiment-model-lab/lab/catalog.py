"""Model catalog: names, guidance, and parameter schemas."""

from __future__ import annotations

from typing import Any


def _param(
    key: str,
    label: str,
    kind: str,
    default: Any,
    help_text: str,
    *,
    min_value: Any = None,
    max_value: Any = None,
    step: Any = None,
    options: list[Any] | None = None,
    advanced: bool = False,
    needs_regularization: bool = False,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "kind": kind,
        "default": default,
        "help": help_text,
        "min": min_value,
        "max": max_value,
        "step": step,
        "options": options,
        "advanced": advanced,
        "needs_regularization": needs_regularization,
    }


SPLIT_PARAMS = [
    _param("test_size", "Test fraction", "float", 0.2, "Share of rows held out for scoring.", min_value=0.1, max_value=0.4, step=0.05),
    _param("random_state", "Random seed", "int", 42, "Keeps the train/test split repeatable.", min_value=0, max_value=9999, advanced=True),
]


MODELS: list[dict[str, Any]] = [
    {
        "id": "linear_regression",
        "name": "Linear Regression",
        "group": "Predict a number",
        "task": "regression",
        "input_kind": "tabular",
        "supports_regularization": False,
        "summary": "Fits a straight-line relationship between the inputs and a numeric target.",
        "when_to_use": "Use as a first baseline when the target should rise or fall smoothly with the inputs.",
        "watch_out": "It cannot capture strong curves unless you add polynomial features.",
        "params": SPLIT_PARAMS,
    },
    {
        "id": "ridge",
        "name": "Ridge Regression",
        "group": "Predict a number",
        "task": "regression",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "Linear regression that shrinks large coefficients so the fit stays stable.",
        "when_to_use": "Use when several input columns move together or the raw fit looks jumpy.",
        "watch_out": "Very large alpha can underfit and flatten useful effects.",
        "params": SPLIT_PARAMS
        + [
            _param("alpha", "Regularization strength (alpha)", "float", 1.0, "Higher values shrink coefficients more.", min_value=0.0001, max_value=100.0, needs_regularization=True),
        ],
    },
    {
        "id": "lasso",
        "name": "Lasso Regression",
        "group": "Predict a number",
        "task": "regression",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "Linear regression that can shrink weak coefficients all the way to zero.",
        "when_to_use": "Use when you want a simpler model that ignores less useful inputs.",
        "watch_out": "If alpha is too high, the model may drop useful columns.",
        "params": SPLIT_PARAMS
        + [
            _param("alpha", "Regularization strength (alpha)", "float", 0.1, "Higher values force more coefficients to zero.", min_value=0.0001, max_value=10.0, needs_regularization=True),
            _param("max_iter", "Maximum iterations", "int", 4000, "Raise this if the solver warns that it did not finish.", min_value=500, max_value=20000, advanced=True),
        ],
    },
    {
        "id": "polynomial",
        "name": "Polynomial Regression",
        "group": "Predict a number",
        "task": "regression",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "Builds curved features, then fits a linear model on those expanded inputs.",
        "when_to_use": "Use when a straight line is too stiff for the pattern in the data.",
        "watch_out": "High degree plus many columns can overfit quickly. Pair it with Ridge or Lasso.",
        "params": SPLIT_PARAMS
        + [
            _param("degree", "Polynomial degree", "int", 2, "Degree 2 adds squares and pairwise products.", min_value=2, max_value=3),
            _param("penalty", "Penalty", "select", "ridge", "Ridge shrinks coefficients. Lasso can zero some of them.", options=["ridge", "lasso", "none"], needs_regularization=True),
            _param("alpha", "Regularization strength (alpha)", "float", 1.0, "Used when Ridge or Lasso is selected.", min_value=0.0001, max_value=100.0, needs_regularization=True),
        ],
    },
    {
        "id": "logistic_regression",
        "name": "Logistic Regression",
        "group": "Predict a category",
        "task": "classification",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "Estimates the probability of each class with a linear decision boundary.",
        "when_to_use": "Use as a strong, readable baseline for yes/no or multi-class tables.",
        "watch_out": "It struggles when classes are separated by a curved boundary.",
        "params": SPLIT_PARAMS
        + [
            _param("c_value", "Inverse regularization (C)", "float", 1.0, "Smaller C means stronger regularization.", min_value=0.01, max_value=20.0, needs_regularization=True),
            _param("max_iter", "Maximum iterations", "int", 1000, "Increase if the solver does not converge.", min_value=200, max_value=5000, advanced=True),
        ],
    },
    {
        "id": "decision_tree",
        "name": "Decision Tree",
        "group": "Predict a category",
        "task": "classification",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "Splits the data with a series of if-then rules.",
        "when_to_use": "Use when you want a model whose decisions can be drawn as a tree.",
        "watch_out": "Deep trees memorize training rows. Limit depth to keep the rules general.",
        "params": SPLIT_PARAMS
        + [
            _param("max_depth", "Maximum depth", "int", 6, "Shallower trees generalize better.", min_value=1, max_value=20, needs_regularization=True),
            _param("min_samples_leaf", "Minimum rows per leaf", "int", 4, "Larger leaves make smoother decisions.", min_value=1, max_value=30, advanced=True),
        ],
    },
    {
        "id": "knn",
        "name": "K-Nearest Neighbors",
        "group": "Predict a category",
        "task": "classification",
        "input_kind": "tabular",
        "supports_regularization": False,
        "summary": "Labels a row by looking at the most similar rows in the training set.",
        "when_to_use": "Use on small or medium tables after scaling the inputs.",
        "watch_out": "Without scaling, columns with large numbers dominate the distance.",
        "params": SPLIT_PARAMS
        + [
            _param("n_neighbors", "Number of neighbors (k)", "int", 5, "Larger k makes smoother, more conservative predictions.", min_value=1, max_value=25),
        ],
    },
    {
        "id": "naive_bayes",
        "name": "Naive Bayes",
        "group": "Predict a category",
        "task": "classification",
        "input_kind": "tabular",
        "supports_regularization": False,
        "summary": "Combines per-column evidence under a simple independence assumption.",
        "when_to_use": "Use as a fast baseline on numeric tables.",
        "watch_out": "The independence assumption is often only roughly true.",
        "params": SPLIT_PARAMS,
    },
    {
        "id": "svm",
        "name": "Support Vector Machine",
        "group": "Predict a category",
        "task": "classification",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "Finds a wide margin between classes. Probabilities are calibrated for ROC curves.",
        "when_to_use": "Use on medium numeric tables after scaling.",
        "watch_out": "Training is slower than logistic regression on large uploads.",
        "params": SPLIT_PARAMS
        + [
            _param("c_value", "Margin softness (C)", "float", 1.0, "Smaller C allows more margin mistakes and stronger regularization.", min_value=0.01, max_value=20.0, needs_regularization=True),
            _param("kernel", "Kernel", "select", "rbf", "RBF can draw curved boundaries. Linear is faster and simpler.", options=["rbf", "linear"], advanced=True),
        ],
    },
    {
        "id": "mlp_regressor",
        "name": "Neural Net Regressor",
        "group": "Neural nets",
        "task": "regression",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "A small multilayer network that learns a numeric mapping from the inputs.",
        "when_to_use": "Use when linear models miss curved or interacting patterns.",
        "watch_out": "Prepare and scale the data. Watch the loss curve to see whether learning settled.",
        "params": SPLIT_PARAMS
        + [
            _param("hidden_layers", "Hidden layer sizes", "text", "64,32", "Comma-separated widths, for example 64,32."),
            _param("learning_rate", "Learning rate", "float", 0.001, "Step size used while fitting.", min_value=0.0001, max_value=0.05, advanced=True),
            _param("max_iter", "Training epochs", "int", 400, "More epochs can help, but take longer.", min_value=50, max_value=800),
            _param("alpha", "Weight decay (alpha)", "float", 0.0001, "Higher values regularize the network weights.", min_value=0.0, max_value=1.0, needs_regularization=True),
        ],
    },
    {
        "id": "mlp_classifier",
        "name": "Neural Net Classifier",
        "group": "Neural nets",
        "task": "classification",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "A small multilayer network that predicts class probabilities.",
        "when_to_use": "Use when a linear classifier is too rigid for the table.",
        "watch_out": "Scale the inputs. Compare train and test scores to spot memorization.",
        "params": SPLIT_PARAMS
        + [
            _param("hidden_layers", "Hidden layer sizes", "text", "64,32", "Comma-separated widths, for example 64,32."),
            _param("learning_rate", "Learning rate", "float", 0.001, "Step size used while fitting.", min_value=0.0001, max_value=0.05, advanced=True),
            _param("max_iter", "Training epochs", "int", 250, "More epochs can help, but take longer.", min_value=50, max_value=600),
            _param("alpha", "Weight decay (alpha)", "float", 0.0001, "Higher values regularize the network weights.", min_value=0.0, max_value=1.0, needs_regularization=True),
        ],
    },
    {
        "id": "numpy_mlp",
        "name": "Transparent Neural Net",
        "group": "Neural nets",
        "task": "auto",
        "input_kind": "tabular",
        "supports_regularization": True,
        "summary": "A compact from-scratch network that records the loss after every epoch.",
        "when_to_use": "Use when you want to watch the training loss fall and inspect a simple architecture.",
        "watch_out": "It is educational and small. Prefer the scikit-learn neural nets for larger tables.",
        "params": SPLIT_PARAMS
        + [
            _param("hidden_layers", "Hidden layer sizes", "text", "32,16", "Comma-separated widths for the hidden layers."),
            _param("learning_rate", "Learning rate", "float", 0.05, "Larger values learn faster but can become unstable.", min_value=0.001, max_value=0.2),
            _param("max_iter", "Training epochs", "int", 200, "Number of full passes over the training rows.", min_value=40, max_value=500),
            _param("alpha", "Weight decay", "float", 0.0005, "Shrinks weights when regularization is on.", min_value=0.0, max_value=0.1, needs_regularization=True),
        ],
    },
    {
        "id": "rnn",
        "name": "RNN Classifier",
        "group": "Sequence models",
        "task": "sequence",
        "input_kind": "sequence",
        "supports_regularization": True,
        "summary": "Reads a window step by step and predicts a class from the final hidden state.",
        "when_to_use": "Use as a simple sequence baseline on short windows.",
        "watch_out": "Plain RNNs can forget early steps in longer windows. Compare with LSTM or GRU.",
        "params": SPLIT_PARAMS
        + [
            _param("hidden_size", "Hidden size", "int", 32, "Width of the recurrent state.", min_value=8, max_value=64),
            _param("num_layers", "Recurrent layers", "int", 1, "Keep this at 1 unless you have a clear reason to stack layers.", min_value=1, max_value=2, advanced=True),
            _param("epochs", "Training epochs", "int", 8, "Capped so a run stays interactive.", min_value=3, max_value=12),
            _param("learning_rate", "Learning rate", "float", 0.001, "Adam step size.", min_value=0.0001, max_value=0.01, advanced=True),
            _param("batch_size", "Batch size", "int", 32, "Windows processed together.", min_value=8, max_value=64, advanced=True),
            _param("dropout", "Dropout", "float", 0.2, "Randomly drops units while training when regularization is on.", min_value=0.0, max_value=0.5, needs_regularization=True),
        ],
    },
    {
        "id": "lstm",
        "name": "LSTM Classifier",
        "group": "Sequence models",
        "task": "sequence",
        "input_kind": "sequence",
        "supports_regularization": True,
        "summary": "A gated recurrent model that keeps a longer memory of the window.",
        "when_to_use": "Use when the class depends on patterns spread across the window.",
        "watch_out": "It has more weights than a plain RNN, so keep epochs and hidden size modest.",
        "params": SPLIT_PARAMS
        + [
            _param("hidden_size", "Hidden size", "int", 32, "Width of the recurrent state.", min_value=8, max_value=64),
            _param("num_layers", "Recurrent layers", "int", 1, "Keep this at 1 unless you have a clear reason to stack layers.", min_value=1, max_value=2, advanced=True),
            _param("epochs", "Training epochs", "int", 8, "Capped so a run stays interactive.", min_value=3, max_value=12),
            _param("learning_rate", "Learning rate", "float", 0.001, "Adam step size.", min_value=0.0001, max_value=0.01, advanced=True),
            _param("batch_size", "Batch size", "int", 32, "Windows processed together.", min_value=8, max_value=64, advanced=True),
            _param("dropout", "Dropout", "float", 0.2, "Randomly drops units while training when regularization is on.", min_value=0.0, max_value=0.5, needs_regularization=True),
        ],
    },
    {
        "id": "gru",
        "name": "GRU Classifier",
        "group": "Sequence models",
        "task": "sequence",
        "input_kind": "sequence",
        "supports_regularization": True,
        "summary": "A lighter gated recurrent model, often close to LSTM quality with fewer weights.",
        "when_to_use": "Use as a strong default for short labeled windows.",
        "watch_out": "Like other sequence models, it needs windows with a consistent length and channel count.",
        "params": SPLIT_PARAMS
        + [
            _param("hidden_size", "Hidden size", "int", 32, "Width of the recurrent state.", min_value=8, max_value=64),
            _param("num_layers", "Recurrent layers", "int", 1, "Keep this at 1 unless you have a clear reason to stack layers.", min_value=1, max_value=2, advanced=True),
            _param("epochs", "Training epochs", "int", 8, "Capped so a run stays interactive.", min_value=3, max_value=12),
            _param("learning_rate", "Learning rate", "float", 0.001, "Adam step size.", min_value=0.0001, max_value=0.01, advanced=True),
            _param("batch_size", "Batch size", "int", 32, "Windows processed together.", min_value=8, max_value=64, advanced=True),
            _param("dropout", "Dropout", "float", 0.2, "Randomly drops units while training when regularization is on.", min_value=0.0, max_value=0.5, needs_regularization=True),
        ],
    },
]


MODEL_BY_ID = {item["id"]: item for item in MODELS}
MODEL_GROUPS = ["Predict a number", "Predict a category", "Neural nets", "Sequence models"]


def models_in_group(group: str) -> list[dict[str, Any]]:
    return [item for item in MODELS if item["group"] == group]


def default_params(model_id: str) -> dict[str, Any]:
    spec = MODEL_BY_ID[model_id]
    return {item["key"]: item["default"] for item in spec["params"]}
