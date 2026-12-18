"""Matplotlib figures for lab results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import RocCurveDisplay
from sklearn.tree import plot_tree

BLUE = "#0B5CAB"
PALE = "#E8F1FB"


def _style(fig, ax) -> None:
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.tick_params(colors="#1A1A1A")
    for spine in ax.spines.values():
        spine.set_color("#D0D5DD")


def regression_figures(y_true, y_pred) -> dict[str, plt.Figure]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_true - y_pred
    figures = {}

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(y_true, y_pred, alpha=0.7, color=BLUE, edgecolors="none")
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color="#667085", linestyle="--", linewidth=1)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs predicted")
    _style(fig, ax)
    figures["actual_vs_predicted"] = fig

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(y_pred, residual, alpha=0.7, color=BLUE, edgecolors="none")
    ax.axhline(0, color="#667085", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title("Residuals")
    _style(fig, ax)
    figures["residuals"] = fig

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.hist(residual, bins=20, color=BLUE, alpha=0.85)
    ax.set_xlabel("Residual")
    ax.set_ylabel("Count")
    ax.set_title("Residual histogram")
    _style(fig, ax)
    figures["residual_hist"] = fig
    return figures


def coefficient_figure(names, values, title: str):
    order = np.argsort(np.abs(values))[-15:]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.barh(np.array(names)[order], np.array(values)[order], color=BLUE)
    ax.set_title(title)
    _style(fig, ax)
    fig.tight_layout()
    return fig


def confusion_figure(matrix, labels):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    cmap = sns.blend_palette([PALE, BLUE], as_cmap=True)
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=cmap,
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    _style(fig, ax)
    fig.tight_layout()
    return fig


def metric_bar_figure(metrics: dict[str, float]):
    names = [k for k, v in metrics.items() if pd.notna(v)]
    values = [metrics[k] for k in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.bar(names, values, color=BLUE)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Classification scores")
    _style(fig, ax)
    fig.tight_layout()
    return fig


def class_balance_figure(y_true, y_pred, labels):
    true_counts = pd.Series(y_true).value_counts()
    pred_counts = pd.Series(y_pred).value_counts()
    frame = pd.DataFrame(
        {
            "Actual": [int(true_counts.get(lbl, 0)) for lbl in labels],
            "Predicted": [int(pred_counts.get(lbl, 0)) for lbl in labels],
        },
        index=labels,
    )
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    frame.plot(kind="bar", ax=ax, color=[BLUE, "#7AA2D6"])
    ax.set_ylabel("Count")
    ax.set_title("Actual vs predicted class counts")
    _style(fig, ax)
    fig.tight_layout()
    return fig


def roc_figure(estimator, x_test, y_test):
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    RocCurveDisplay.from_estimator(estimator, x_test, y_test, ax=ax, color=BLUE)
    ax.set_title("ROC curve")
    _style(fig, ax)
    fig.tight_layout()
    return fig


def tree_figure(estimator, feature_names, class_names):
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    plot_tree(
        estimator,
        feature_names=feature_names,
        class_names=[str(c) for c in class_names],
        filled=True,
        impurity=False,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Decision tree")
    fig.tight_layout()
    return fig


def loss_figure(history, title="Training loss"):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    if isinstance(history, dict):
        if history.get("train"):
            ax.plot(history["train"], color=BLUE, linewidth=2, label="Train")
        if history.get("val"):
            ax.plot(history["val"], color="#7AA2D6", linewidth=2, label="Validation")
        if history.get("train") or history.get("val"):
            ax.legend()
            title = "Training and validation loss"
    else:
        ax.plot(history, color=BLUE, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    _style(fig, ax)
    fig.tight_layout()
    return fig


def sequence_trace_figure(window, channel_names, true_label, pred_label):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    time = np.arange(window.shape[0])
    for idx, name in enumerate(channel_names):
        ax.plot(time, window[:, idx], label=str(name), linewidth=1.6)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.set_title(f"Example window · true {true_label} · predicted {pred_label}")
    ax.legend(loc="upper right", fontsize=8)
    _style(fig, ax)
    fig.tight_layout()
    return fig


def per_class_accuracy_figure(y_true, y_pred, labels):
    scores = []
    for label in labels:
        mask = np.asarray(y_true) == label
        if mask.sum() == 0:
            scores.append(0.0)
        else:
            scores.append(float((np.asarray(y_pred)[mask] == label).mean()))
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.bar([str(v) for v in labels], scores, color=BLUE)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-class accuracy")
    _style(fig, ax)
    fig.tight_layout()
    return fig


def _blank_axes(figsize=(6.4, 3.6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def _box(ax, x, y, w, h, text, face=PALE):
    ax.add_patch(
        plt.Rectangle((x, y), w, h, facecolor=face, edgecolor=BLUE, linewidth=1.4, joinstyle="round")
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color="#122033")


def teaching_figure(model_id: str):
    rng = np.random.default_rng(7)

    if model_id in {"linear_regression", "ridge"}:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        x = np.linspace(0.4, 9.6, 28)
        y = 0.7 * x + 1.6 + rng.normal(0, 0.55, size=len(x))
        ax.scatter(x, y, color=BLUE, alpha=0.75, s=28)
        if model_id == "ridge":
            ax.plot(x, 0.95 * x + 0.9, color="#98A2B3", linestyle="--", linewidth=1.6, label="Jumpy fit")
            ax.plot(x, 0.62 * x + 1.9, color=BLUE, linewidth=2.2, label="Calmer Ridge fit")
            ax.legend(fontsize=8)
            ax.set_title("Ridge calms a straight-line fit")
        else:
            ax.plot(x, 0.7 * x + 1.6, color="#B54708", linewidth=2.2)
            ax.set_title("A straight line through the examples")
        ax.set_xlabel("One input")
        ax.set_ylabel("Number to predict")
        _style(fig, ax)
        fig.tight_layout()
        return fig

    if model_id == "lasso":
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        names = ["input A", "input B", "input C", "input D"]
        values = [0.82, 0.05, 0.47, 0.0]
        colors = [BLUE, "#D0D5DD", BLUE, "#D0D5DD"]
        ax.bar(names, values, color=colors)
        ax.set_ylim(0, 1)
        ax.set_ylabel("How much the input is used")
        ax.set_title("Lasso can ignore weaker inputs")
        _style(fig, ax)
        fig.tight_layout()
        return fig

    if model_id == "polynomial":
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        x = np.linspace(0.3, 9.7, 40)
        y = 0.12 * (x - 5) ** 2 + 1.4 + rng.normal(0, 0.25, size=len(x))
        ax.scatter(x, y, color=BLUE, alpha=0.7, s=24)
        ax.plot(x, 0.18 * x + 2.0, color="#98A2B3", linestyle="--", linewidth=1.6, label="Straight line")
        ax.plot(x, 0.12 * (x - 5) ** 2 + 1.4, color="#B54708", linewidth=2.2, label="Curve")
        ax.legend(fontsize=8)
        ax.set_title("A curve can follow a bend")
        ax.set_xlabel("One input")
        ax.set_ylabel("Number to predict")
        _style(fig, ax)
        fig.tight_layout()
        return fig

    if model_id == "logistic_regression":
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
        left, right = axes
        left.scatter(rng.normal(2.2, 0.45, 18), rng.normal(2.4, 0.45, 18), color=BLUE, s=28, label="class A")
        left.scatter(rng.normal(4.6, 0.45, 18), rng.normal(4.5, 0.45, 18), color="#B54708", s=28, label="class B")
        left.plot([1.2, 5.6], [5.4, 1.4], color="#122033", linewidth=1.6)
        left.legend(fontsize=8)
        left.set_title("A straight split")
        _style(fig, left)
        xs = np.linspace(-6, 6, 80)
        right.plot(xs, 1 / (1 + np.exp(-xs)), color=BLUE, linewidth=2.2)
        right.set_ylim(-0.05, 1.05)
        right.set_title("Chance of class B")
        right.set_xlabel("Score from the inputs")
        right.set_ylabel("Chance")
        _style(fig, right)
        fig.tight_layout()
        return fig

    if model_id == "decision_tree":
        fig, ax = _blank_axes((6.6, 3.8))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        _box(ax, 3.3, 4.5, 3.4, 1.0, "Is income high?")
        _box(ax, 0.6, 2.4, 3.0, 1.0, "No: class no")
        _box(ax, 6.4, 2.4, 3.0, 1.0, "Yes: visits high?")
        _box(ax, 5.3, 0.4, 2.2, 1.0, "class no", face="#FDECEC")
        _box(ax, 7.8, 0.4, 2.0, 1.0, "class yes", face="#E8F1FB")
        ax.annotate("", xy=(2.1, 3.4), xytext=(4.2, 4.5), arrowprops=dict(arrowstyle="->", color=BLUE))
        ax.annotate("", xy=(7.9, 3.4), xytext=(5.8, 4.5), arrowprops=dict(arrowstyle="->", color=BLUE))
        ax.annotate("", xy=(6.4, 1.4), xytext=(7.4, 2.4), arrowprops=dict(arrowstyle="->", color=BLUE))
        ax.annotate("", xy=(8.8, 1.4), xytext=(8.2, 2.4), arrowprops=dict(arrowstyle="->", color=BLUE))
        ax.set_title("A tree asks simple questions")
        fig.tight_layout()
        return fig

    if model_id == "knn":
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.scatter([1.4, 1.8, 2.1, 2.4], [2.0, 2.6, 1.7, 2.3], color=BLUE, s=50, label="class A")
        ax.scatter([4.6, 5.0, 5.4, 4.9], [4.4, 4.9, 4.2, 3.9], color="#B54708", s=50, label="class B")
        ax.scatter([2.5], [2.5], marker="*", s=180, color="#122033", label="new row")
        circle = plt.Circle((2.5, 2.5), 1.15, fill=False, linestyle="--", edgecolor="#667085")
        ax.add_patch(circle)
        ax.set_xlim(0.5, 6.2)
        ax.set_ylim(1.0, 5.6)
        ax.legend(fontsize=8)
        ax.set_title("The nearest neighbors vote")
        ax.set_xlabel("Input 1")
        ax.set_ylabel("Input 2")
        _style(fig, ax)
        fig.tight_layout()
        return fig

    if model_id == "naive_bayes":
        fig, ax = _blank_axes((6.8, 3.4))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5)
        _box(ax, 0.4, 3.3, 2.2, 1.0, "Clue: age")
        _box(ax, 0.4, 2.0, 2.2, 1.0, "Clue: visits")
        _box(ax, 0.4, 0.7, 2.2, 1.0, "Clue: plan")
        _box(ax, 4.0, 2.0, 2.2, 1.0, "Combine clues")
        _box(ax, 7.4, 2.0, 2.2, 1.0, "Class guess", face="#E8F1FB")
        for y in (3.8, 2.5, 1.2):
            ax.annotate("", xy=(4.0, 2.5), xytext=(2.6, y), arrowprops=dict(arrowstyle="->", color=BLUE))
        ax.annotate("", xy=(7.4, 2.5), xytext=(6.2, 2.5), arrowprops=dict(arrowstyle="->", color=BLUE))
        ax.set_title("Each input is treated as a clue")
        fig.tight_layout()
        return fig

    if model_id == "svm":
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.scatter(rng.normal(2.0, 0.35, 16), rng.normal(2.2, 0.35, 16), color=BLUE, s=32)
        ax.scatter(rng.normal(5.2, 0.35, 16), rng.normal(4.6, 0.35, 16), color="#B54708", s=32)
        ax.plot([1.0, 6.2], [4.8, 1.6], color="#122033", linewidth=1.8)
        ax.plot([1.0, 6.2], [5.4, 2.2], color="#98A2B3", linestyle="--", linewidth=1.2)
        ax.plot([1.0, 6.2], [4.2, 1.0], color="#98A2B3", linestyle="--", linewidth=1.2)
        ax.set_title("Keep the widest gap between groups")
        ax.set_xlabel("Input 1")
        ax.set_ylabel("Input 2")
        _style(fig, ax)
        fig.tight_layout()
        return fig

    if model_id in {"mlp_regressor", "mlp_classifier", "numpy_mlp"}:
        fig, ax = _blank_axes((7.4, 3.5) if model_id != "numpy_mlp" else (7.6, 4.2))
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6 if model_id != "numpy_mlp" else 7.2)
        _box(ax, 0.3, 2.2, 2.0, 1.2, "Inputs")
        _box(ax, 3.2, 2.2, 2.2, 1.2, "Layer 1")
        _box(ax, 6.3, 2.2, 2.2, 1.2, "Layer 2")
        out = "Number" if model_id == "mlp_regressor" else "Class chances"
        if model_id == "numpy_mlp":
            out = "Prediction"
        _box(ax, 9.4, 2.2, 2.2, 1.2, out, face="#E8F1FB")
        for x0, x1 in ((2.3, 3.2), (5.4, 6.3), (8.5, 9.4)):
            ax.annotate("", xy=(x1, 2.8), xytext=(x0, 2.8), arrowprops=dict(arrowstyle="->", color=BLUE))
        if model_id == "numpy_mlp":
            ax.plot([1.0, 3.0, 5.0, 7.0, 9.0], [1.3, 1.0, 0.75, 0.62, 0.55], color="#B54708", linewidth=2)
            ax.text(5.0, 0.25, "Training error falls as the net learns", ha="center", fontsize=8, color="#475467")
        ax.set_title("Information flows through layers")
        fig.tight_layout()
        return fig

    fig, ax = _blank_axes((7.4, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    for i, label in enumerate(["t1", "t2", "t3", "t4"]):
        _box(ax, 0.4 + i * 1.7, 3.5, 1.4, 1.0, label)
        if i:
            ax.annotate(
                "",
                xy=(0.4 + i * 1.7, 4.0),
                xytext=(0.4 + (i - 1) * 1.7 + 1.4, 4.0),
                arrowprops=dict(arrowstyle="->", color=BLUE),
            )
    if model_id in {"lstm", "gru"}:
        memory = "Memory" if model_id == "lstm" else "Compact memory"
        _box(ax, 7.4, 3.5, 2.0, 1.0, memory, face="#E8F1FB")
        ax.annotate("", xy=(7.4, 4.0), xytext=(6.6, 4.0), arrowprops=dict(arrowstyle="->", color=BLUE))
        ax.annotate("", xy=(10.4, 2.2), xytext=(8.4, 3.5), arrowprops=dict(arrowstyle="->", color=BLUE))
    else:
        ax.annotate("", xy=(8.0, 2.2), xytext=(6.6, 3.5), arrowprops=dict(arrowstyle="->", color=BLUE))
    _box(ax, 8.6, 1.1, 2.6, 1.0, "Class label", face="#E8F1FB")
    titles = {
        "rnn": "Read the window, then choose a class",
        "lstm": "Keep a memory while reading the window",
        "gru": "Update a compact memory, then choose a class",
    }
    ax.set_title(titles.get(model_id, "Sequence model"))
    fig.tight_layout()
    return fig
