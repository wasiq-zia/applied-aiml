"""Small from-scratch neural net with a recorded loss history."""

from __future__ import annotations

import numpy as np


class NumpyMLP:
    def __init__(
        self,
        hidden_layers: tuple[int, ...],
        task: str,
        n_outputs: int,
        learning_rate: float = 0.05,
        epochs: int = 200,
        weight_decay: float = 0.0,
        random_state: int = 42,
    ) -> None:
        self.hidden_layers = hidden_layers
        self.task = task
        self.n_outputs = n_outputs
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.random_state = random_state
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.loss_history: list[float] = []
        self.classes_: np.ndarray | None = None

    def _init_params(self, n_features: int) -> None:
        rng = np.random.default_rng(self.random_state)
        dims = [n_features, *self.hidden_layers, self.n_outputs]
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [x]
        preacts = []
        current = x
        last = len(self.weights) - 1
        for idx, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = current @ weight + bias
            preacts.append(z)
            if idx == last:
                if self.task == "regression":
                    current = z
                elif self.n_outputs == 1:
                    current = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
                else:
                    shifted = z - z.max(axis=1, keepdims=True)
                    exp = np.exp(shifted)
                    current = exp / exp.sum(axis=1, keepdims=True)
            else:
                current = np.maximum(z, 0.0)
            activations.append(current)
        return activations, preacts

    def _loss_and_grad(self, activations, preacts, y):
        output = activations[-1]
        n = len(y)
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)
        if self.task == "regression":
            error = output - y
            loss = float(np.mean(error**2))
            delta = (2.0 / n) * error
        elif self.n_outputs == 1:
            clipped = np.clip(output, 1e-7, 1 - 1e-7)
            loss = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))
            delta = (output - y) / n
        else:
            clipped = np.clip(output, 1e-7, 1.0)
            loss = float(-np.mean(np.log(clipped[np.arange(n), y.astype(int)])))
            delta = output.copy()
            delta[np.arange(n), y.astype(int)] -= 1.0
            delta /= n

        for idx in range(len(self.weights) - 1, -1, -1):
            grads_w[idx] = activations[idx].T @ delta + self.weight_decay * self.weights[idx]
            grads_b[idx] = delta.sum(axis=0)
            if idx > 0:
                delta = (delta @ self.weights[idx].T) * (preacts[idx - 1] > 0)
        return loss, grads_w, grads_b

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyMLP":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        if self.task == "classification":
            self.classes_ = np.unique(y)
            if self.n_outputs == 1:
                y_train = (y == self.classes_[-1]).astype(float).reshape(-1, 1)
            else:
                mapping = {label: idx for idx, label in enumerate(self.classes_)}
                y_train = np.array([mapping[v] for v in y])
        else:
            y_train = np.asarray(y, dtype=float).reshape(-1, 1)
        self._init_params(x.shape[1])
        self.loss_history = []
        for _ in range(self.epochs):
            activations, preacts = self._forward(x)
            loss, grads_w, grads_b = self._loss_and_grad(activations, preacts, y_train)
            self.loss_history.append(loss)
            for idx in range(len(self.weights)):
                self.weights[idx] -= self.learning_rate * grads_w[idx]
                self.biases[idx] -= self.learning_rate * grads_b[idx]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        activations, _ = self._forward(np.asarray(x, dtype=float))
        output = activations[-1]
        if self.task == "regression":
            return output.ravel()
        if self.n_outputs == 1:
            labels = (output.ravel() >= 0.5).astype(int)
            return np.array([self.classes_[0] if v == 0 else self.classes_[-1] for v in labels])
        idx = output.argmax(axis=1)
        return self.classes_[idx]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        activations, _ = self._forward(np.asarray(x, dtype=float))
        output = activations[-1]
        if self.n_outputs == 1:
            pos = output.ravel()
            return np.column_stack([1 - pos, pos])
        return output
