"""Plain-language readings of a finished run."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "not available"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _plain_number(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 100:
        return f"{number:.1f}"
    return f"{number:.3g}"


def _unwrap_estimator(estimator):
    if estimator is None:
        return None
    if hasattr(estimator, "named_steps"):
        return estimator.named_steps.get("model", estimator)
    if hasattr(estimator, "inner"):
        return _unwrap_estimator(estimator.inner)
    return estimator


def _coefficient_pairs(result: dict) -> list[tuple[str, float]]:
    estimator = result.get("estimator")
    names = list(result.get("feature_names") or [])
    model = estimator
    if estimator is not None and hasattr(estimator, "named_steps"):
        model = estimator.named_steps.get("model")
        if model is not None and hasattr(model, "coef_"):
            names = [f"combined input {i + 1}" for i in range(len(np.ravel(model.coef_)))]
    if model is None or not hasattr(model, "coef_"):
        if estimator is not None and hasattr(estimator, "coef_"):
            model = estimator
        else:
            return []
    coef = np.ravel(model.coef_)
    if names and len(names) != len(coef):
        names = [f"input {i + 1}" for i in range(len(coef))]
    if not names:
        names = [f"input {i + 1}" for i in range(len(coef))]
    return list(zip(names, [float(v) for v in coef]))


def _strongest_input(result: dict) -> str | None:
    pairs = _coefficient_pairs(result)
    if not pairs:
        return None
    name, value = max(pairs, key=lambda item: abs(item[1]))
    direction = "raise" if value > 0 else "lower"
    pretty = name.replace("num__", "").replace("cat__", "").replace("_", " ")
    return f"The input that moved the prediction most was {pretty}. Larger values of that input {direction} the prediction."


def _tree_first_split(result: dict) -> str | None:
    estimator = _unwrap_estimator(result.get("estimator"))
    if estimator is None or estimator.__class__.__name__ != "DecisionTreeClassifier":
        return None
    tree = estimator.tree_
    feature_idx = int(tree.feature[0])
    if feature_idx < 0:
        return None
    names = result.get("feature_names") or []
    raw_name = names[feature_idx] if feature_idx < len(names) else f"input {feature_idx + 1}"
    pretty = str(raw_name).replace("num__", "").replace("cat__", "").replace("_", " ")
    threshold = _plain_number(tree.threshold[0])
    scale_note = " after the inputs were prepared" if result["setup"].get("prepare") else ""
    return (
        f"The first question the tree asked was whether {pretty} is at most {threshold}{scale_note}. "
        "Rows then follow the yes or no branch toward a class."
    )


def _example_from_preview(result: dict) -> str | None:
    preview = result.get("preview")
    if preview is None or preview.empty:
        return None
    row = preview.iloc[0]
    inputs = []
    for col in preview.columns:
        if col in {"actual", "predicted"}:
            continue
        value = _plain_number(row[col]) if pd.api.types.is_number(row[col]) else row[col]
        inputs.append(f"{col} = {value}")
        if len(inputs) >= 4:
            break
    shown = ", ".join(inputs) if inputs else "the selected inputs"
    if "actual" in preview.columns:
        return (
            f"One held-out example used {shown}. "
            f"The true answer was {_plain_number(row['actual']) if pd.api.types.is_number(row['actual']) else row['actual']}, "
            f"and the model predicted {_plain_number(row['predicted']) if pd.api.types.is_number(row['predicted']) else row['predicted']}."
        )
    pred = _plain_number(row["predicted"]) if pd.api.types.is_number(row["predicted"]) else row["predicted"]
    return f"One example used {shown}. The model predicted {pred}."


def _missed_class(result: dict) -> str | None:
    y_true = pd.Series(result.get("y_true"))
    y_pred = pd.Series(result.get("y_pred"))
    if y_true.empty:
        return None
    missed = y_true[y_true != y_pred]
    if missed.empty:
        return "Every held-out example in this run was labeled correctly."
    counts = missed.value_counts()
    return f"The class missed most often was {counts.index[0]} ({int(counts.iloc[0])} held-out cases)."


def build_analysis(result: dict) -> str:
    setup = result["setup"]
    task = result["task"]
    unit = "windows" if task == "sequence" else "rows"
    if result.get("predict_only"):
        n_pred = len(result.get("y_pred") or [])
        return (
            f"The {setup['model_name']} model produced predictions for {n_pred} unlabeled {unit}. "
            "Scores are skipped because no target or label column was provided. "
            "Train the same model on labeled data first, keep the preparation setting the same, "
            "then load the unlabeled file to predict."
        )
    lines = [
        f"The {setup['model_name']} model was fit on {setup['n_train']} training {unit} "
        f"and scored on {setup['n_test']} held-out {unit}.",
        "Data handling: "
        + ("prepared" if setup["prepare"] else "used as loaded")
        + "; regularization: "
        + ("on" if setup["regularization"] else "off")
        + ".",
    ]
    metrics = result.get("metrics") or {}
    train_metrics = result.get("train_metrics") or {}

    if task == "regression":
        lines.append(
            f"On the test {unit}, RMSE was {_fmt(metrics.get('RMSE'))}, "
            f"MAE was {_fmt(metrics.get('MAE'))}, and R² was {_fmt(metrics.get('R2'))}. "
            "Lower RMSE/MAE is better; R² closer to 1 means a tighter fit."
        )
        if train_metrics:
            gap = train_metrics.get("R2", 0) - metrics.get("R2", 0)
            if gap > 0.15:
                lines.append(
                    "The training score is clearly better than the test score, so the model may be memorizing. "
                    "Try stronger regularization, a simpler model, or more data."
                )
            else:
                lines.append("Train and test scores are reasonably close, which is a good sign for this split.")
        residuals = np.asarray(result["y_true"]) - np.asarray(result["y_pred"])
        if abs(float(np.mean(residuals))) > 0.15 * (np.std(result["y_true"]) + 1e-9):
            lines.append("Residuals are not centered near zero, so predictions are biased high or low.")
        else:
            lines.append("Residuals sit near zero on average, so there is no strong overall bias.")
        if not setup["prepare"]:
            lines.append("Next step: turn on Prepare the data if columns have very different numeric ranges.")
        elif setup["model_id"] == "linear_regression":
            lines.append("Next step: try Ridge or Polynomial Regression if the actual-versus-predicted plot still bends.")
    elif task in {"classification", "sequence"}:
        acc = metrics.get("Accuracy")
        f1 = metrics.get("Macro F1", metrics.get("F1"))
        lines.append(
            f"On the test {unit}, accuracy was {_fmt(acc)} and macro F1 was {_fmt(f1)}. "
            "Accuracy can look high when one class dominates, so also read recall and the confusion matrix."
        )
        if train_metrics:
            gap = train_metrics.get("Accuracy", 0) - metrics.get("Accuracy", 0)
            if gap > 0.12:
                lines.append(
                    "Training accuracy is much higher than test accuracy. "
                    "Try stronger regularization, a shallower tree, or fewer epochs."
                )
        y_true = pd.Series(result["y_true"])
        majority = float(y_true.value_counts(normalize=True).iloc[0])
        if majority >= 0.7:
            lines.append(
                f"The largest class is {majority:.0%} of the test {unit}, so accuracy alone is easy to inflate."
            )
        if task == "sequence" and setup["model_id"] == "rnn" and (acc or 0) < 0.7:
            lines.append("Next step: try LSTM or GRU if the plain RNN is missing longer patterns in the window.")
        elif not setup["prepare"]:
            lines.append("Next step: turn on Prepare the data so distance-based models see columns on a similar scale.")
        else:
            lines.append("Next step: inspect the confusion matrix for the class that is missed most often.")
    return " ".join(lines)


def build_data_reading(result: dict) -> str:
    setup = result["setup"]
    task = result["task"]
    unit = "windows" if task == "sequence" else "rows"
    model_name = setup["model_name"]
    inputs = result.get("input_names") or result.get("raw_columns") or result.get("feature_names") or []
    pretty_inputs = ", ".join(str(name) for name in list(inputs)[:6])
    if len(inputs) > 6:
        pretty_inputs += ", and others"
    target = result.get("target_name")

    if result.get("predict_only"):
        n_pred = len(result.get("y_pred") or [])
        example = _example_from_preview(result)
        bits = [
            f"{model_name} used the already fitted pattern to label {n_pred} unlabeled {unit}.",
            "Because these rows had no known answer, the lab skipped scoring and only returned predictions.",
        ]
        if pretty_inputs:
            bits.append(f"It looked at these inputs: {pretty_inputs}.")
        if example:
            bits.append(example)
        if task == "sequence" and result.get("example"):
            bits.append(
                f"The first window was predicted as {result['example']['pred']}. "
                "The trace plot shows the channel values the model read."
            )
        return " ".join(bits)

    bits = [
        f"{model_name} learned from {setup['n_train']} training {unit} and was then checked on "
        f"{setup['n_test']} held-out {unit} that it did not train on."
    ]
    if pretty_inputs:
        bits.append(f"The inputs were {pretty_inputs}.")
    if target:
        bits.append(f"The answer column was {target}.")
    if result.get("class_names"):
        bits.append("The classes in this run were " + ", ".join(str(v) for v in result["class_names"]) + ".")
    if setup["prepare"] and task == "sequence":
        bits.append("Each channel was put on a similar scale before the model read the windows.")
    elif setup["prepare"]:
        bits.append("The data were prepared first, so missing values were filled and inputs were put on a similar scale.")
    else:
        bits.append("The data were used as loaded, with no extra filling or scaling.")
    if setup["regularization"]:
        bits.append("A calming setting was on, so the model was discouraged from chasing every small wiggle.")

    example = _example_from_preview(result)
    if example:
        bits.append(example)
    elif task == "sequence" and result.get("example"):
        example_info = result["example"]
        channels = ", ".join(str(v) for v in example_info.get("channel_names") or [])
        bits.append(
            f"One held-out window had channels {channels}. "
            f"The true class was {example_info['true']}, and the model predicted {example_info['pred']}."
        )

    metrics = result.get("metrics") or {}
    train_metrics = result.get("train_metrics") or {}
    if task == "regression":
        bits.append(
            f"On the held-out rows, predictions were typically about {_fmt(metrics.get('MAE'))} away from the true number. "
            "On the actual-versus-predicted chart, dots near the dashed line are close predictions."
        )
        strongest = _strongest_input(result)
        if strongest:
            bits.append(strongest)
        if train_metrics and (train_metrics.get("R2", 0) - metrics.get("R2", 0) > 0.15):
            bits.append("The model did much better on training rows than on held-out rows, so it may have memorized the training table.")
        else:
            bits.append("Training and held-out scores were reasonably close, which is a good sign that the pattern can travel to new rows.")
    else:
        acc = metrics.get("Accuracy")
        if acc is not None:
            bits.append(
                f"The model labeled about {float(acc):.0%} of the held-out {unit} correctly. "
                "On the confusion chart, large numbers on the diagonal are correct labels."
            )
        missed = _missed_class(result)
        if missed:
            bits.append(missed)
        split = _tree_first_split(result)
        if split:
            bits.append(split)
        strongest = _strongest_input(result)
        if strongest and setup["model_id"] in {"logistic_regression"}:
            bits.append(strongest.replace("the prediction", "the chance of the later class"))
        if train_metrics and (train_metrics.get("Accuracy", 0) - (acc or 0) > 0.12):
            bits.append("Training accuracy was much higher than held-out accuracy, so the model may have memorized the training data.")
        if task == "sequence":
            bits.append("The example-window chart shows the values the model read before choosing a class.")
            if result.get("loss_history"):
                bits.append("The learning curve should fall if the model is picking up the window patterns.")
    return " ".join(bits)
