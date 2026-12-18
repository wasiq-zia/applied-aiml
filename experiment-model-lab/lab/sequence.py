"""Train and score RNN / LSTM / GRU classifiers."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.model_selection import train_test_split

from lab.catalog import MODEL_BY_ID
from lab.metrics import sequence_metrics
from lab.models.recurrent import build_recurrent_net
from lab.preprocess import apply_sequence_stats, scale_sequence_windows


def run_sequence_experiment(
    pack: dict[str, Any],
    model_id: str,
    params: dict[str, Any],
    prepare: bool,
    use_regularization: bool,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    spec = MODEL_BY_ID[model_id]
    x = np.asarray(pack["X"], dtype=np.float32)
    y = np.asarray(pack["y"])
    class_names = pack.get("class_names") or [str(v) for v in sorted(set(y.tolist()))]
    if y.dtype.kind not in {"i", "u"}:
        mapping = {name: idx for idx, name in enumerate(class_names)}
        y = np.array([mapping[str(v)] for v in y], dtype=int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=float(params.get("test_size", 0.2)),
        random_state=int(params.get("random_state", 42)),
        stratify=y,
    )
    val_size = 0.2 if len(x_train) >= 20 else 0.0
    if val_size:
        x_fit, x_val, y_fit, y_val = train_test_split(
            x_train,
            y_train,
            test_size=val_size,
            random_state=int(params.get("random_state", 42)),
            stratify=y_train,
        )
    else:
        x_fit, y_fit = x_train, y_train
        x_val, y_val = None, None
    x_fit, x_test, stats = scale_sequence_windows(x_fit, x_test, prepare)
    if x_val is not None:
        x_val = apply_sequence_stats(x_val, stats)
    x_fit_for_train_score = x_fit

    device = torch.device("cpu")
    n_classes = int(len(np.unique(y)))
    dropout = float(params.get("dropout", 0.2)) if use_regularization else 0.0
    model = build_recurrent_net(
        nn,
        backbone=model_id,
        input_size=x.shape[2],
        hidden_size=int(params.get("hidden_size", 32)),
        n_classes=n_classes,
        num_layers=int(params.get("num_layers", 1)),
        dropout=dropout,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(x_fit), torch.tensor(y_fit, dtype=torch.long)),
        batch_size=int(params.get("batch_size", 32)),
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params.get("learning_rate", 0.001)))
    loss_fn = nn.CrossEntropyLoss()
    epochs = min(int(params.get("epochs", 8)), 12)
    history = {"train": [], "val": []}
    model.train()
    for epoch in range(epochs):
        total = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(xb)
            n_seen += len(xb)
        history["train"].append(total / max(n_seen, 1))
        if x_val is not None:
            model.eval()
            with torch.no_grad():
                val_logits = model(torch.tensor(x_val, dtype=torch.float32, device=device))
                val_loss = loss_fn(val_logits, torch.tensor(y_val, dtype=torch.long, device=device))
                history["val"].append(float(val_loss.item()))
            model.train()
        if progress:
            progress((epoch + 1) / epochs, f"Epoch {epoch + 1} of {epochs}")

    def _predict(windows: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(windows, dtype=torch.float32, device=device))
            return logits.argmax(dim=1).cpu().numpy()

    y_pred = _predict(x_test)
    y_train_pred = _predict(x_fit_for_train_score)
    metrics = sequence_metrics(y_test, y_pred)
    train_metrics = sequence_metrics(y_fit, y_train_pred)

    example_idx = 0
    example = {
        "window": x_test[example_idx],
        "true": class_names[int(y_test[example_idx])] if int(y_test[example_idx]) < len(class_names) else str(y_test[example_idx]),
        "pred": class_names[int(y_pred[example_idx])] if int(y_pred[example_idx]) < len(class_names) else str(y_pred[example_idx]),
        "channel_names": pack.get("channel_names") or [f"channel_{i+1}" for i in range(x.shape[2])],
    }

    y_true_display = [class_names[int(v)] if int(v) < len(class_names) else str(v) for v in y_test]
    y_pred_display = [class_names[int(v)] if int(v) < len(class_names) else str(v) for v in y_pred]

    return {
        "task": "sequence",
        "metrics": metrics,
        "train_metrics": train_metrics,
        "y_true": y_true_display,
        "y_pred": y_pred_display,
        "class_names": class_names,
        "loss_history": history,
        "example": example,
        "scaler": stats,
        "model": model,
        "seq_len": int(x.shape[1]),
        "n_channels": int(x.shape[2]),
        "predict_only": False,
        "setup": {
            "model_id": model_id,
            "model_name": spec["name"],
            "prepare": prepare,
            "regularization": use_regularization,
            "n_train": int(len(x_train)),
            "n_test": int(len(x_test)),
            "params": params,
        },
    }


def predict_sequence(pack: dict[str, Any], fitted: dict[str, Any]) -> dict[str, Any]:
    import torch

    x = np.asarray(pack["X"], dtype=np.float32)
    if x.ndim != 3:
        raise ValueError("Sequence data must have shape (n_windows, seq_len, n_channels).")
    if x.shape[1] != fitted["seq_len"] or x.shape[2] != fitted["n_channels"]:
        raise ValueError(
            f"Windows must have length {fitted['seq_len']} and {fitted['n_channels']} channels "
            f"to match the fitted model. Got length {x.shape[1]} and {x.shape[2]} channels."
        )
    windows = apply_sequence_stats(x, fitted.get("scaler"))
    model = fitted["model"]
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(windows, dtype=torch.float32))
        y_pred = logits.argmax(dim=1).cpu().numpy()
    class_names = fitted.get("class_names") or [str(v) for v in range(int(y_pred.max()) + 1)]
    y_pred_display = [class_names[int(v)] if int(v) < len(class_names) else str(v) for v in y_pred]
    spec = MODEL_BY_ID[fitted["model_id"]]
    example = {
        "window": x[0],
        "true": "unlabeled",
        "pred": y_pred_display[0],
        "channel_names": pack.get("channel_names") or [f"channel_{i+1}" for i in range(x.shape[2])],
    }
    return {
        "task": "sequence",
        "metrics": {},
        "train_metrics": {},
        "y_true": None,
        "y_pred": y_pred_display,
        "class_names": class_names,
        "example": example,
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
