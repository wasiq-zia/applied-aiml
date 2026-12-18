"""Raw vs prepared tabular transforms, plus sequence scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _numeric_and_categorical(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [col for col in frame.columns if pd.api.types.is_numeric_dtype(frame[col])]
    categorical = [col for col in frame.columns if col not in numeric]
    return numeric, categorical


def prepare_tabular_features(
    frame: pd.DataFrame,
    prepare: bool,
) -> tuple[pd.DataFrame | np.ndarray, Any, list[str]]:
    numeric, categorical = _numeric_and_categorical(frame)
    if not prepare:
        if categorical:
            raise ValueError(
                "These columns contain text: "
                + ", ".join(categorical)
                + ". Turn on Prepare the data, or keep only numeric inputs."
            )
        if not numeric:
            raise ValueError("No numeric input columns are available.")
        raw = frame[numeric].apply(pd.to_numeric, errors="coerce")
        if raw.isna().any().any():
            raise ValueError(
                "Raw mode cannot fill missing values. Turn on Prepare the data, or clean the file."
            )
        return raw.to_numpy(dtype=float), None, numeric

    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("No usable input columns were found.")
    transformer = ColumnTransformer(transformers)
    transformed = transformer.fit_transform(frame)
    names = list(transformer.get_feature_names_out())
    return transformed, transformer, names


def transform_tabular_features(frame: pd.DataFrame, transformer, prepare: bool, raw_columns: list[str]):
    if not prepare:
        raw = frame[raw_columns].apply(pd.to_numeric, errors="coerce")
        if raw.isna().any().any():
            raise ValueError("Prediction rows have missing numeric values.")
        return raw.to_numpy(dtype=float)
    return transformer.transform(frame)


def scale_sequence_windows(x_train: np.ndarray, x_other: np.ndarray, prepare: bool):
    if not prepare:
        return x_train, x_other, None
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    stats = {"mean": mean, "std": std}
    return (x_train - mean) / std, (x_other - mean) / std, stats


def apply_sequence_stats(x: np.ndarray, stats: dict | None) -> np.ndarray:
    if not stats:
        return x
    return (x - stats["mean"]) / stats["std"]
