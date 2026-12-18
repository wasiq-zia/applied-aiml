"""Sample files, built-in tables, and upload validation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

LAB_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = LAB_ROOT / "samples"


def sample_path(name: str) -> Path:
    return SAMPLES_DIR / name


def load_housing_sample() -> pd.DataFrame:
    return pd.read_csv(sample_path("housing_prices.csv"))


def load_customer_sample() -> pd.DataFrame:
    return pd.read_csv(sample_path("customer_response.csv"))


def load_builtin_table(name: str) -> tuple[pd.DataFrame, str]:
    if name == "diabetes":
        pack = load_diabetes(as_frame=True)
        frame = pack.frame.copy()
        frame = frame.rename(columns={"target": "progression"})
        return frame, "progression"
    if name == "breast_cancer":
        pack = load_breast_cancer(as_frame=True)
        frame = pack.frame.copy()
        frame["diagnosis"] = frame["target"].map({0: "malignant", 1: "benign"})
        frame = frame.drop(columns=["target"])
        return frame, "diagnosis"
    if name == "wine":
        pack = load_wine(as_frame=True)
        frame = pack.frame.copy()
        frame["cultivar"] = frame["target"].map({0: "cultivar_a", 1: "cultivar_b", 2: "cultivar_c"})
        frame = frame.drop(columns=["target"])
        return frame, "cultivar"
    raise ValueError(f"Unknown built-in table: {name}")


BUILTIN_TABLES = {
    "diabetes": {
        "label": "Built-in: diabetes progression",
        "task": "regression",
        "target": "progression",
    },
    "breast_cancer": {
        "label": "Built-in: tumor measurements",
        "task": "classification",
        "target": "diagnosis",
    },
    "wine": {
        "label": "Built-in: wine chemistry",
        "task": "classification",
        "target": "cultivar",
    },
}


def read_tabular_csv(source) -> pd.DataFrame:
    frame = pd.read_csv(source)
    if frame.empty:
        raise ValueError("The CSV has no rows.")
    if frame.shape[1] < 2:
        raise ValueError("The CSV needs at least one input column and one target column.")
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame


def infer_target_column(frame: pd.DataFrame) -> str:
    return str(frame.columns[-1])


def split_features_target(
    frame: pd.DataFrame,
    feature_cols: list[str],
    target_col: str | None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    missing = [col for col in feature_cols if col not in frame.columns]
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(missing))
    if not feature_cols:
        raise ValueError("Select at least one input column.")
    features = frame[feature_cols].copy()
    if target_col is None:
        return features, None
    if target_col not in frame.columns:
        raise ValueError(f"Target column '{target_col}' is not in the table.")
    if target_col in feature_cols:
        raise ValueError("The target column cannot also be an input column.")
    target = frame[target_col].copy()
    if target.isna().all():
        raise ValueError("The target column is empty.")
    return features, target


def infer_task_from_target(target: pd.Series) -> str:
    cleaned = target.dropna()
    if pd.api.types.is_numeric_dtype(cleaned) and cleaned.nunique() > 12:
        return "regression"
    return "classification"


def load_sequence_sample() -> dict[str, Any]:
    path = sample_path("sequence_windows.npz")
    pack = np.load(path, allow_pickle=True)
    return {
        "X": np.asarray(pack["X"], dtype=np.float32),
        "y": np.asarray(pack["y"]),
        "class_names": [str(v) for v in pack["class_names"].tolist()],
        "channel_names": [str(v) for v in pack["channel_names"].tolist()],
        "source": "Bundled sequence sample",
    }


def _windows_from_long_csv(frame: pd.DataFrame) -> dict[str, Any]:
    required = {"window_id", "time"}
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError("Sequence CSV is missing columns: " + ", ".join(missing))
    label_col = "label" if "label" in frame.columns else None
    channel_cols = [
        col
        for col in frame.columns
        if col not in {"window_id", "time", "label"}
    ]
    if not channel_cols:
        raise ValueError("Sequence CSV needs at least one channel column.")
    windows = []
    labels = []
    lengths = set()
    for window_id, group in frame.groupby("window_id", sort=True):
        ordered = group.sort_values("time")
        values = ordered[channel_cols].apply(pd.to_numeric, errors="coerce")
        if values.isna().any().any():
            raise ValueError(f"Window {window_id} has missing or non-numeric channel values.")
        lengths.add(len(values))
        windows.append(values.to_numpy(dtype=np.float32))
        if label_col is not None:
            uniq = ordered[label_col].dropna().unique()
            if len(uniq) != 1:
                raise ValueError(f"Window {window_id} must have exactly one label.")
            labels.append(uniq[0])
    if len(lengths) != 1:
        raise ValueError("All windows must have the same length.")
    payload = {
        "X": np.stack(windows, axis=0),
        "channel_names": channel_cols,
        "source": "Uploaded sequence CSV",
    }
    if label_col is not None:
        class_names = sorted({str(v) for v in labels})
        mapping = {name: idx for idx, name in enumerate(class_names)}
        payload["y"] = np.array([mapping[str(v)] for v in labels], dtype=int)
        payload["class_names"] = class_names
    else:
        payload["y"] = None
        payload["class_names"] = []
    return payload


def load_sequence_upload(uploaded) -> dict[str, Any]:
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if name.endswith(".npz"):
        try:
            pack = np.load(BytesIO(raw), allow_pickle=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Could not read the NPZ file. Include an array named X with shape (n_windows, seq_len, n_channels)."
            ) from exc
        if "X" not in pack:
            raise ValueError("NPZ file must contain an array named X.")
        x = np.asarray(pack["X"], dtype=np.float32)
        if x.ndim != 3:
            raise ValueError("X must have shape (n_windows, seq_len, n_channels).")
        y = np.asarray(pack["y"]) if "y" in pack else None
        if y is not None and len(y) != len(x):
            raise ValueError("y must have one label per window.")
        class_names = (
            [str(v) for v in pack["class_names"].tolist()]
            if "class_names" in pack
            else [str(v) for v in sorted(set(y.tolist()))] if y is not None else []
        )
        channel_names = (
            [str(v) for v in pack["channel_names"].tolist()]
            if "channel_names" in pack
            else [f"channel_{i+1}" for i in range(x.shape[2])]
        )
        return {
            "X": x,
            "y": y,
            "class_names": class_names,
            "channel_names": channel_names,
            "source": uploaded.name,
        }
    if name.endswith(".csv"):
        frame = pd.read_csv(BytesIO(raw))
        return _windows_from_long_csv(frame)
    raise ValueError("Upload a .npz file or a long-format .csv of windows.")


def validate_sequence_pack(pack: dict[str, Any], require_labels: bool) -> dict[str, Any]:
    x = np.asarray(pack["X"])
    if x.ndim != 3:
        raise ValueError("Sequence data must have shape (n_windows, seq_len, n_channels).")
    min_windows = 12 if require_labels else 1
    if x.shape[0] < min_windows:
        if require_labels:
            raise ValueError("Need at least 12 windows to train and score a sequence model.")
        raise ValueError("Need at least one window to predict.")
    if not np.isfinite(x).all():
        raise ValueError("Sequence values must be finite numbers.")
    y = pack.get("y")
    if require_labels:
        if y is None:
            raise ValueError("Labels are required to score a sequence model. Include y or a label column.")
        y = np.asarray(y)
        if len(np.unique(y)) < 2:
            raise ValueError("Need at least two classes in the sequence labels.")
        pack["y"] = y
    pack["X"] = x.astype(np.float32)
    return pack
