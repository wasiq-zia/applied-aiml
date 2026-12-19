"""Experiment Model Lab Streamlit app."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

LAB_ROOT = Path(__file__).resolve().parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from lab.analysis import build_analysis, build_data_reading
from lab.catalog import MODEL_GROUPS, default_params, models_in_group
from lab.explain import explanation_for
from lab.data import (
    BUILTIN_TABLES,
    infer_target_column,
    load_builtin_table,
    load_customer_sample,
    load_housing_sample,
    load_sequence_sample,
    load_sequence_upload,
    read_tabular_csv,
    split_features_target,
    validate_sequence_pack,
)
from lab.matrix.core import Matrix
from lab.matrix.ref import analyze_matrix, inverse_by_rref, invertibility_report, solve_system
from lab.metrics import confusion
from lab.plots import (
    class_balance_figure,
    coefficient_figure,
    confusion_figure,
    loss_figure,
    metric_bar_figure,
    per_class_accuracy_figure,
    regression_figures,
    roc_figure,
    sequence_trace_figure,
    teaching_figure,
    tree_figure,
)
from lab.sequence import predict_sequence, run_sequence_experiment
from lab.train import predict_tabular, run_tabular_experiment

st.set_page_config(
    page_title="Experiment Model Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
    .stApp { background: #eef1f4; }
    .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1400px; }
    h1 { letter-spacing: -0.02em; color: #12161c !important; }
    [data-testid="stSidebar"] { background: #f7f8fa; border-right: 1px solid #c5ccd6; }
    [data-testid="stSidebar"] h2 { color: #8f5a28 !important; font-size: 1.05rem !important; }
    .app-subtitle { color: #4a5563; font-size: 1.02rem; margin-top: -0.35rem; }
    .section-label { color: #8f5a28; font-weight: 650; font-size: 0.82rem; letter-spacing: 0.04em; text-transform: uppercase; margin: 0.4rem 0 0.35rem 0; }
    .help-card { background: #f7f8fa; border: 1px solid #c5ccd6; border-radius: 2px; padding: 0.9rem 1rem; }
    .footer-note { color: #7a8494; font-size: 0.85rem; margin-top: 1.6rem; }
</style>
"""


def apply_theme() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)


def parse_matrix_text(text: str) -> list[list[float]]:
    rows = []
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        rows.append([float(p) for p in parts])
    if not rows:
        raise ValueError("Enter at least one matrix row.")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("Each matrix row must have the same number of values.")
    return rows


def matrix_frame(data) -> pd.DataFrame:
    return pd.DataFrame(data)


def parse_vector_text(text: str) -> list[float]:
    values = [float(v) for v in text.replace(",", " ").split()]
    if not values:
        raise ValueError("Enter at least one value for vector b.")
    return values


MATRIX_OPERATIONS = [
    "Add",
    "Subtract",
    "Multiply",
    "Scalar multiply",
    "Element multiply",
    "Negate",
    "Transpose",
    "Shape and type",
    "Symmetric check",
    "Triangular check",
    "Trace",
    "Determinant",
    "Determinant geometry",
    "Inverse",
    "Inverse by RREF",
    "Invertibility report",
    "REF / RREF of A",
    "Rank, pivots, and nullity",
    "Null space",
    "Column independence",
    "REF / RREF of Ax = b",
    "Solve with inverse",
]


def collect_matrix_controls() -> dict:
    with st.sidebar:
        st.header("Matrix setup")
        operation = st.selectbox("Operation", MATRIX_OPERATIONS)
        text_a = st.text_area("Matrix A", value="1 2\n3 4", height=140)
        needs_b = operation in {"Add", "Subtract", "Multiply", "Element multiply"}
        needs_vector = operation in {"REF / RREF of Ax = b", "Solve with inverse"}
        text_b = ""
        scalar = 2.0
        vector_b = "5\n11"
        if needs_b:
            text_b = st.text_area("Matrix B", value="5 6\n7 8", height=140)
        elif operation == "Scalar multiply":
            scalar = st.number_input("Scalar", value=2.0)
        elif needs_vector:
            vector_b = st.text_area("Vector b (one value per line)", value="5\n11", height=140)
        else:
            st.caption("This operation uses matrix A only.")
        compute = st.button("Compute", type="primary")
        st.markdown("---")
        st.caption("Enter one matrix row per line. Use spaces or commas between numbers.")
        with st.expander("How to use"):
            st.markdown(
                "1. Choose an operation.\n"
                "2. Enter Matrix A, and Matrix B or b when the operation needs it.\n"
                "3. Click Compute to see the result on the right."
            )
    return {
        "operation": operation,
        "text_a": text_a,
        "text_b": text_b,
        "scalar": scalar,
        "vector_b": vector_b,
        "compute": compute,
    }


def _column_labels(indices: list[int]) -> str:
    if not indices:
        return "none"
    return ", ".join(f"x{idx + 1}" for idx in indices)


def _show_null_basis(basis: list[list[float]]) -> None:
    if not basis:
        st.write("The null space contains only the zero vector.")
        return
    st.markdown("**Null-space basis**")
    st.dataframe(matrix_frame(basis), width="stretch")
    st.caption("Each row is one independent solution of Ax = 0. Any combination of these rows is also a solution.")


def _show_general_solution(particular: list[float], basis: list[list[float]]) -> None:
    st.markdown("**Particular solution, with free variables set to 0**")
    st.dataframe(pd.DataFrame({"x": particular}), width="stretch")
    if not basis:
        st.caption("There are no free variables, so this is the unique solution.")
        return
    st.markdown("**Homogeneous solutions**")
    _show_null_basis(basis)
    terms = ["x_p"]
    for idx in range(len(basis)):
        terms.append(f"t{idx + 1} n{idx + 1}")
    st.write("General solution: x = " + " + ".join(terms))
    st.caption("Here x_p is the particular solution and each n is a null-space basis vector.")


def render_matrix_workbench() -> None:
    controls = collect_matrix_controls()
    st.markdown('<div class="section-label">Matrix workbench</div>', unsafe_allow_html=True)
    st.write(
        "Enter matrices with one row per line. Use spaces or commas between numbers. "
        "This page covers arithmetic, type checks, rank, null space, inverse, REF, RREF, and Ax = b."
    )
    if not controls["compute"]:
        st.info("Set the operation and matrices in the left pane, then click Compute.")
        return

    try:
        a_rows = parse_matrix_text(controls["text_a"])
        matrix_a = Matrix(a_rows)
        operation = controls["operation"]
        if operation == "Add":
            result = matrix_a.add(Matrix(parse_matrix_text(controls["text_b"])))
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("Each result cell is the sum of the matching cells in A and B.")
        elif operation == "Subtract":
            result = matrix_a.subtract(Matrix(parse_matrix_text(controls["text_b"])))
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("Each result cell is A minus B.")
        elif operation == "Multiply":
            result = matrix_a.multiply(Matrix(parse_matrix_text(controls["text_b"])))
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("This is the ordinary matrix product, not cell-by-cell multiplication.")
        elif operation == "Scalar multiply":
            result = matrix_a.scalar_multiply(float(controls["scalar"]))
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("Every cell of A is multiplied by the scalar.")
        elif operation == "Element multiply":
            result = matrix_a.element_multiply(Matrix(parse_matrix_text(controls["text_b"])))
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("Each result cell is the product of the matching cells.")
        elif operation == "Negate":
            result = matrix_a.negate()
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("Each cell of -A is the opposite of the matching cell in A. A + (-A) is the zero matrix.")
        elif operation == "Transpose":
            result = matrix_a.transpose()
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("Rows become columns.")
        elif operation == "Shape and type":
            rows, cols = matrix_a.shape()
            m1, m2 = st.columns(2)
            m1.metric("Rows", str(rows))
            m2.metric("Columns", str(cols))
            st.write("Type: " + ", ".join(matrix_a.type_labels()))
            if matrix_a.is_square():
                st.dataframe(matrix_frame(Matrix.identity(rows).as_lists()), width="stretch")
                st.caption("The identity of this size leaves A unchanged when multiplied on either side.")
            else:
                st.caption("Determinant and the ordinary inverse apply only when the matrix is square.")
        elif operation == "Symmetric check":
            transposed = matrix_a.transpose()
            st.markdown("**A transpose**")
            st.dataframe(matrix_frame(transposed.as_lists()), width="stretch")
            if not matrix_a.is_square():
                st.warning("A real symmetric matrix must be square.")
            elif matrix_a.is_symmetric():
                st.success("A equals its transpose, so A is symmetric.")
            else:
                st.info("A does not equal its transpose, so A is not symmetric.")
        elif operation == "Triangular check":
            if not matrix_a.is_square():
                raise ValueError("Triangular checks need a square matrix.")
            upper = matrix_a.is_upper_triangular()
            lower = matrix_a.is_lower_triangular()
            if upper and lower:
                st.success("A is diagonal, so it is both upper and lower triangular.")
            elif upper:
                st.success("A is upper triangular. Every cell below the main diagonal is zero.")
            elif lower:
                st.success("A is lower triangular. Every cell above the main diagonal is zero.")
            else:
                st.info("A is neither upper triangular nor lower triangular.")
            det = matrix_a.determinant()
            diag = matrix_a.diagonal_product()
            m1, m2 = st.columns(2)
            m1.metric("Determinant", f"{det:.6g}")
            m2.metric("Diagonal product", f"{diag:.6g}")
            if upper or lower:
                st.caption("For a triangular matrix, the determinant equals the product of the diagonal cells.")
        elif operation == "Trace":
            st.metric("Trace", f"{matrix_a.trace():.6g}")
            st.caption("The trace is the sum of the diagonal cells of a square matrix.")
        elif operation == "Determinant":
            st.metric("Determinant", f"{matrix_a.determinant():.6g}")
            st.caption("A zero determinant means the square matrix cannot be inverted.")
        elif operation == "Determinant geometry":
            geo = matrix_a.determinant_geometry()
            m1, m2 = st.columns(2)
            m1.metric("Determinant", f"{geo['determinant']:.6g}")
            m2.metric(f"{geo['kind'].title()} scale", f"{geo['scale']:.6g}")
            if geo["collapses"]:
                st.caption("The scale is zero, so the columns collapse the area or volume and are linearly dependent.")
            else:
                st.caption(
                    f"The absolute value of the determinant is the {geo['kind']} scaling factor of this matrix."
                )
        elif operation == "Inverse":
            result = matrix_a.inverse()
            st.dataframe(matrix_frame(result.as_lists()), width="stretch")
            st.caption("Multiplying A by this inverse returns the identity matrix.")
        elif operation == "Inverse by RREF":
            packed = inverse_by_rref(a_rows)
            st.markdown("**RREF of [A | I]**")
            st.dataframe(matrix_frame(packed["augmented_rref"]), width="stretch")
            st.markdown("**Inverse from the right-hand block**")
            st.dataframe(matrix_frame(packed["inverse"]), width="stretch")
            st.caption("Row reduction turns [A | I] into [I | A inverse] when A is invertible.")
        elif operation == "Invertibility report":
            report = invertibility_report(a_rows)
            m1, m2, m3 = st.columns(3)
            m1.metric("Determinant", f"{report['determinant']:.6g}")
            m2.metric("Rank", str(report["rank"]))
            m3.metric("Size", str(matrix_a.num_rows))
            st.markdown("**RREF of A**")
            st.dataframe(matrix_frame(report["rref"]), width="stretch")
            st.write("RREF equals identity: " + ("yes" if report["rref_is_identity"] else "no"))
            st.write("Columns independent: " + ("yes" if report["independent"] else "no"))
            if report["invertible"]:
                st.success("A is invertible. Ax = b has a unique solution for every b.")
            else:
                st.warning("A is singular. The inverse does not exist, and Ax = 0 has a non-trivial solution.")
                _show_null_basis(report["null_basis"])
        elif operation == "REF / RREF of A":
            packed = analyze_matrix(a_rows)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**REF of A**")
                st.dataframe(matrix_frame(packed["ref"]), width="stretch")
            with c2:
                st.markdown("**RREF of A**")
                st.dataframe(matrix_frame(packed["rref"]), width="stretch")
            st.caption("REF makes a staircase of pivots. RREF finishes the job so each pivot column is a clean 1.")
        elif operation == "Rank, pivots, and nullity":
            packed = analyze_matrix(a_rows)
            m1, m2, m3 = st.columns(3)
            m1.metric("Rank", str(packed["rank"]))
            m2.metric("Nullity", str(packed["nullity"]))
            m3.metric("Columns", str(matrix_a.num_cols))
            st.write("Pivot columns: " + _column_labels(packed["pivot_columns"]))
            st.write("Free variables: " + _column_labels(packed["free_columns"]))
            st.caption("Rank is the number of pivots. Nullity is the number of free variables. Rank + nullity equals the number of columns.")
        elif operation == "Null space":
            packed = analyze_matrix(a_rows)
            st.metric("Nullity", str(packed["nullity"]))
            _show_null_basis(packed["null_basis"])
            st.caption("The null space always contains the zero vector. Extra directions appear when there are free variables.")
        elif operation == "Column independence":
            packed = analyze_matrix(a_rows)
            if packed["independent"]:
                st.success("The columns are linearly independent. Ax = 0 has only the zero solution.")
            else:
                st.warning("The columns are linearly dependent. Ax = 0 has a non-zero solution.")
                _show_null_basis(packed["null_basis"])
        elif operation == "Solve with inverse":
            if not matrix_a.is_square():
                raise ValueError("Solving with the inverse needs a square matrix.")
            b_vals = parse_vector_text(controls["vector_b"])
            if len(b_vals) != matrix_a.num_rows:
                raise ValueError("Vector b must have one value for each row of A.")
            inverse = matrix_a.inverse()
            solution = inverse.multiply(Matrix([[v] for v in b_vals]))
            st.markdown("**A inverse**")
            st.dataframe(matrix_frame(inverse.as_lists()), width="stretch")
            st.markdown("**x = A inverse b**")
            st.dataframe(pd.DataFrame({"x": [row[0] for row in solution.as_lists()]}), width="stretch")
            st.caption("When A is square and invertible, this produces the unique solution of Ax = b.")
        else:
            packed = solve_system(a_rows, parse_vector_text(controls["vector_b"]))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**REF of [A | b]**")
                st.dataframe(matrix_frame(packed["ref"]), width="stretch")
            with c2:
                st.markdown("**RREF of [A | b]**")
                st.dataframe(matrix_frame(packed["rref"]), width="stretch")
            m1, m2 = st.columns(2)
            m1.metric("Rank of A", str(packed["rank_a"]))
            m2.metric("Rank of [A | b]", str(packed["rank_aug"]))
            if packed["outcome"] == "none":
                st.warning("Rank of A is smaller than rank of [A | b], so the system has no solution.")
            elif packed["outcome"] == "unique":
                st.success("The system has a unique solution.")
                _show_general_solution(packed["particular"], packed["null_basis"])
                if packed["inverse_solution"] is not None:
                    st.markdown("**Same solution from A inverse b**")
                    st.dataframe(pd.DataFrame({"x": packed["inverse_solution"]}), width="stretch")
            else:
                st.info("The system is consistent and has infinitely many solutions.")
                _show_general_solution(packed["particular"], packed["null_basis"])
            st.caption("REF makes a staircase of pivots. RREF finishes the job so each pivot column is a clean 1.")
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))


def render_param_widgets(spec: dict, use_regularization: bool) -> dict:
    values = default_params(spec["id"])
    basic = [p for p in spec["params"] if not p["advanced"]]
    advanced = [p for p in spec["params"] if p["advanced"]]

    def _draw(param):
        if param["needs_regularization"] and not use_regularization:
            return values[param["key"]]
        key = f"{spec['id']}::{param['key']}"
        if param["kind"] == "int":
            return st.number_input(
                param["label"],
                min_value=int(param["min"]),
                max_value=int(param["max"]),
                value=int(param["default"]),
                step=1,
                help=param["help"],
                key=key,
            )
        if param["kind"] == "float":
            default = float(param["default"])
            step = float(param["step"] or (0.0001 if default < 0.01 else 0.01))
            return st.number_input(
                param["label"],
                min_value=float(param["min"]),
                max_value=float(param["max"]),
                value=default,
                step=step,
                format="%.4f" if step < 0.01 else None,
                help=param["help"],
                key=key,
            )
        if param["kind"] == "select":
            options = param["options"]
            return st.selectbox(
                param["label"],
                options=options,
                index=options.index(param["default"]),
                help=param["help"],
                key=key,
            )
        return st.text_input(param["label"], value=str(param["default"]), help=param["help"], key=key)

    for param in basic:
        values[param["key"]] = _draw(param)
    if advanced:
        with st.expander("Advanced parameters"):
            for param in advanced:
                values[param["key"]] = _draw(param)
    return values


def show_pyplot(fig) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def fitted_from_result(result: dict) -> dict:
    setup = result["setup"]
    packed = {
        "kind": "sequence" if result["task"] == "sequence" else "tabular",
        "model_id": setup["model_id"],
        "prepare": setup["prepare"],
        "regularization": setup["regularization"],
        "n_train": setup["n_train"],
        "params": setup.get("params") or {},
        "class_names": result.get("class_names"),
    }
    if result["task"] == "sequence":
        packed.update(
            {
                "model": result.get("model"),
                "scaler": result.get("scaler"),
                "seq_len": result.get("seq_len"),
                "n_channels": result.get("n_channels"),
            }
        )
    else:
        packed.update(
            {
                "estimator": result.get("estimator"),
                "transformer": result.get("transformer"),
                "encoder": result.get("encoder"),
                "raw_columns": result.get("raw_columns"),
                "feature_names": result.get("feature_names"),
                "task": result["task"],
            }
        )
    return packed


def render_results(result: dict) -> None:
    setup = result["setup"]
    st.markdown("---")
    st.markdown('<div class="section-label">Results</div>', unsafe_allow_html=True)
    st.subheader(setup["model_name"])
    unit = "windows" if result["task"] == "sequence" else "rows"
    if result.get("predict_only"):
        st.caption(
            f"Predict-only · Prepared: {'yes' if setup['prepare'] else 'no'} · "
            f"Regularization: {'yes' if setup['regularization'] else 'no'} · "
            f"Fitted on {setup['n_train']} training {unit}"
        )
        if result["task"] == "sequence" and result.get("example"):
            example = result["example"]
            show_pyplot(
                sequence_trace_figure(
                    example["window"],
                    example["channel_names"],
                    example["true"],
                    example["pred"],
                )
            )
            st.caption("This trace is one unlabeled window. The model read these channel values, then chose a class.")
        st.markdown('<div class="section-label">How this run used your data</div>', unsafe_allow_html=True)
        st.write(build_data_reading(result))
        st.markdown('<div class="section-label">Analysis</div>', unsafe_allow_html=True)
        st.write(build_analysis(result))
        pred_frame = result.get("preview")
        if pred_frame is None:
            pred_frame = pd.DataFrame({"predicted": result["y_pred"]})
        st.markdown('<div class="section-label">Predictions</div>', unsafe_allow_html=True)
        st.dataframe(pred_frame.head(30), width="stretch", hide_index=True)
        st.download_button(
            "Download predictions",
            pred_frame.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )
        return

    st.caption(
        f"Prepared: {'yes' if setup['prepare'] else 'no'} · "
        f"Regularization: {'yes' if setup['regularization'] else 'no'} · "
        f"Train {unit}: {setup['n_train']} · Test {unit}: {setup['n_test']}"
    )

    metrics = result["metrics"]
    metric_cols = st.columns(min(4, max(1, len(metrics))))
    for idx, (name, value) in enumerate(metrics.items()):
        shown = "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.4f}"
        metric_cols[idx % len(metric_cols)].metric(name, shown)

    if result["task"] == "regression":
        figs = regression_figures(result["y_true"], result["y_pred"])
        c1, c2 = st.columns(2)
        with c1:
            show_pyplot(figs["actual_vs_predicted"])
            st.caption("Each dot is one held-out row. Dots near the dashed line are close predictions.")
        with c2:
            show_pyplot(figs["residuals"])
            st.caption("This chart shows how far each prediction sat above or below the true number.")
        show_pyplot(figs["residual_hist"])
        st.caption("A pile of bars near zero means most mistakes were small.")
        estimator = result.get("estimator")
        names = result.get("feature_names") or []
        coef = None
        if estimator is not None and hasattr(estimator, "coef_"):
            coef = np.ravel(estimator.coef_)
        elif estimator is not None and hasattr(estimator, "named_steps"):
            model = estimator.named_steps.get("model")
            if model is not None and hasattr(model, "coef_"):
                coef = np.ravel(model.coef_)
                names = [f"term_{i+1}" for i in range(len(coef))]
        if coef is not None and names and len(coef) == len(names):
            show_pyplot(coefficient_figure(names, coef, "Largest coefficients"))
            st.caption("Longer bars are inputs that moved the predicted number more. The sign shows the direction.")
    else:
        labels = result.get("class_names") or sorted(set(list(result["y_true"]) + list(result["y_pred"])))
        matrix = confusion(result["y_true"], result["y_pred"], labels=labels)
        c1, c2 = st.columns(2)
        with c1:
            show_pyplot(confusion_figure(matrix, labels))
            st.caption("Rows are the true class. Columns are the predicted class. Large diagonal numbers are correct.")
        with c2:
            show_pyplot(metric_bar_figure(metrics))
            st.caption("Taller bars are better scores. Accuracy alone can hide a class that is often missed.")
        show_pyplot(class_balance_figure(result["y_true"], result["y_pred"], labels))
        st.caption("Compare how often each class actually appeared with how often the model predicted it.")
        if result["task"] == "classification" and result.get("y_proba") is not None:
            try:
                if len(labels) == 2:
                    show_pyplot(roc_figure(result["estimator"], result["x_test"], result["y_test_model"]))
                    st.caption("A curve that rises quickly toward the top-left corner means the model ranks the two classes well.")
            except Exception:
                pass
        estimator = result.get("estimator")
        if estimator is not None and estimator.__class__.__name__ == "DecisionTreeClassifier":
            show_pyplot(tree_figure(estimator, result["feature_names"], labels))
            st.caption("Read the tree from the top. Each box is a question, and the leaves are predicted classes.")
        if estimator is not None and hasattr(estimator, "coef_") and result.get("feature_names"):
            coef = np.ravel(estimator.coef_)
            if len(coef) == len(result["feature_names"]):
                show_pyplot(coefficient_figure(result["feature_names"], coef, "Largest coefficients"))
                st.caption("Longer bars are inputs that changed the class chance more.")
        if result["task"] == "sequence":
            show_pyplot(per_class_accuracy_figure(result["y_true"], result["y_pred"], labels))
            st.caption("Each bar is the share of that class the model labeled correctly.")
            example = result["example"]
            show_pyplot(
                sequence_trace_figure(
                    example["window"],
                    example["channel_names"],
                    example["true"],
                    example["pred"],
                )
            )
            st.caption("This is one held-out window. Compare the true class with the class the model chose.")

    if result.get("loss_history"):
        show_pyplot(loss_figure(result["loss_history"]))
        st.caption("A falling line means the model was reducing its mistakes while it learned.")

    st.markdown('<div class="section-label">How this run used your data</div>', unsafe_allow_html=True)
    st.write(build_data_reading(result))
    st.markdown('<div class="section-label">Analysis</div>', unsafe_allow_html=True)
    st.write(build_analysis(result))

    if "preview" in result:
        st.markdown('<div class="section-label">Predictions</div>', unsafe_allow_html=True)
        st.dataframe(result["preview"].head(30), width="stretch", hide_index=True)
        csv_bytes = result["preview"].to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions", csv_bytes, file_name="predictions.csv", mime="text/csv")
    else:
        pred_frame = pd.DataFrame({"actual": result["y_true"], "predicted": result["y_pred"]})
        st.dataframe(pred_frame.head(30), width="stretch", hide_index=True)
        st.download_button(
            "Download predictions",
            pred_frame.to_csv(index=False).encode("utf-8"),
            file_name="sequence_predictions.csv",
            mime="text/csv",
        )


def load_tabular_source(task_hint: str):
    source = st.radio(
        "Data source",
        ["Sample file", "Built-in public dataset", "Upload CSV"],
    )
    frame = None
    default_target = None
    label = ""
    if source == "Sample file":
        sample_options = ["Housing prices (regression)", "Customer response (classification)"]
        default_sample = 1 if task_hint == "classification" else 0
        sample_name = st.selectbox("Sample", sample_options, index=default_sample)
        if sample_name.startswith("Housing"):
            frame = load_housing_sample()
            default_target = "price"
            label = "samples/housing_prices.csv"
        else:
            frame = load_customer_sample()
            default_target = "responded"
            label = "samples/customer_response.csv"
    elif source == "Built-in public dataset":
        options = list(BUILTIN_TABLES.keys())
        key = st.selectbox("Dataset", options, format_func=lambda k: BUILTIN_TABLES[k]["label"])
        frame, default_target = load_builtin_table(key)
        label = BUILTIN_TABLES[key]["label"]
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            frame = read_tabular_csv(uploaded)
            default_target = infer_target_column(frame)
            label = uploaded.name
    return frame, default_target, label


def load_sequence_source():
    source = st.radio("Data source", ["Sample windows", "Upload windows"])
    if source == "Sample windows":
        pack = load_sequence_sample()
        st.caption("Using the bundled labeled windows in samples/sequence_windows.npz.")
        return pack
    uploaded = st.file_uploader("Upload .npz or long CSV", type=["npz", "csv"])
    if uploaded is None:
        return None
    return load_sequence_upload(uploaded)


def render_tabular_preview(frame: pd.DataFrame) -> None:
    st.markdown('<div class="section-label">Loaded data</div>', unsafe_allow_html=True)
    st.dataframe(frame.head(12), width="stretch", hide_index=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{len(frame):,}")
    m2.metric("Columns", str(frame.shape[1]))
    m3.metric("Missing cells", str(int(frame.isna().sum().sum())))


def render_sequence_preview(pack: dict) -> None:
    st.markdown('<div class="section-label">Loaded windows</div>', unsafe_allow_html=True)
    x = pack["X"]
    st.write(f"Windows: {x.shape[0]} · length: {x.shape[1]} · channels: {x.shape[2]}")
    if pack.get("y") is not None:
        counts = pd.Series(pack["y"]).value_counts().sort_index()
        st.bar_chart(counts)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for idx, name in enumerate(pack.get("channel_names") or []):
        ax.plot(x[0, :, idx], label=str(name))
    ax.set_title("First window")
    ax.legend(fontsize=8)
    show_pyplot(fig)


def collect_experiment_controls() -> dict:
    state = {
        "spec": None,
        "tabular_frame": None,
        "sequence_pack": None,
        "target_col": None,
        "feature_cols": None,
        "source_label": "",
        "prepare": True,
        "use_regularization": False,
        "params": {},
        "run_clicked": False,
        "load_error": None,
    }
    with st.sidebar:
        st.header("Experiment setup")
        group = st.selectbox("Model family", MODEL_GROUPS)
        names = models_in_group(group)
        selected_name = st.selectbox("Model", [item["name"] for item in names])
        spec = next(item for item in names if item["name"] == selected_name)
        state["spec"] = spec

        st.markdown('<div class="section-label">Load inputs</div>', unsafe_allow_html=True)
        try:
            if spec["input_kind"] == "tabular":
                tabular_frame, default_target, source_label = load_tabular_source(spec["task"])
                state["tabular_frame"] = tabular_frame
                state["source_label"] = source_label
                if tabular_frame is not None:
                    cols = list(tabular_frame.columns)
                    target_choice = st.selectbox(
                        "Target column",
                        ["(no target — predict only)"] + cols,
                        index=(cols.index(default_target) + 1) if default_target in cols else len(cols),
                    )
                    target_col = None if target_choice.startswith("(no target") else target_choice
                    default_features = [c for c in cols if c != target_col]
                    state["target_col"] = target_col
                    state["feature_cols"] = st.multiselect("Input columns", cols, default=default_features)
            else:
                state["sequence_pack"] = load_sequence_source()
        except Exception as exc:  # noqa: BLE001
            state["load_error"] = str(exc)

        st.markdown('<div class="section-label">Data handling</div>', unsafe_allow_html=True)
        state["prepare"] = st.radio(
            "Preparation",
            ["Use data as loaded", "Prepare the data"],
            index=1,
            help="Preparation fills missing values, encodes categories, and scales numeric inputs. Sequence preparation standardizes each channel.",
        ) == "Prepare the data"
        if spec["supports_regularization"]:
            state["use_regularization"] = st.radio(
                "Regularization",
                ["Off", "On"],
                index=1,
                help="Regularization discourages overly complex fits.",
            ) == "On"
        else:
            st.caption("This model does not use a regularization setting.")

        st.markdown('<div class="section-label">Parameters</div>', unsafe_allow_html=True)
        state["params"] = render_param_widgets(spec, state["use_regularization"])
        if spec["input_kind"] == "sequence":
            st.caption("Sequence training is capped at 12 epochs so a run stays interactive.")

        ready = state["tabular_frame"] is not None or state["sequence_pack"] is not None
        state["run_clicked"] = st.button("Run model", type="primary", disabled=not ready)
        st.markdown("---")
        ready_text = "Ready to run" if ready else "Load data to enable Run model"
        st.caption(f"**{spec['name']}**  \n{ready_text}")
        with st.expander("How to use"):
            st.markdown(
                "1. Choose a model family and model.\n"
                "2. Load a sample, a built-in dataset, or your own file.\n"
                "3. Set preparation, regularization, and parameters.\n"
                "4. Click Run model to see scores and charts on the right."
            )
    return state


def run_selected_model(state: dict) -> None:
    spec = state["spec"]
    try:
        if spec["input_kind"] == "tabular":
            features, target = split_features_target(
                state["tabular_frame"], state["feature_cols"], state["target_col"]
            )
            if target is None:
                fitted = st.session_state.get("fitted")
                if not fitted or fitted.get("kind") != "tabular" or fitted.get("model_id") != spec["id"]:
                    raise ValueError(
                        "Predict-only needs a labeled run of this same model first. "
                        "Choose a target column, click Run model, then load a table without a target."
                    )
                if bool(fitted.get("prepare")) != bool(state["prepare"]):
                    raise ValueError("Use the same preparation setting that was used to fit the model.")
                result = predict_tabular(features, fitted)
                result["input_names"] = list(features.columns)
                result["target_name"] = None
            else:
                with st.spinner("Fitting the model…"):
                    result = run_tabular_experiment(
                        features,
                        target,
                        spec["id"],
                        state["params"],
                        state["prepare"],
                        state["use_regularization"],
                    )
                result["input_names"] = list(features.columns)
                result["target_name"] = state["target_col"]
                st.session_state["fitted"] = fitted_from_result(result)
        else:
            sequence_pack = state["sequence_pack"]
            labeled = sequence_pack.get("y") is not None
            pack = validate_sequence_pack(sequence_pack, require_labels=labeled)
            if not labeled:
                fitted = st.session_state.get("fitted")
                if not fitted or fitted.get("kind") != "sequence" or fitted.get("model_id") != spec["id"]:
                    raise ValueError(
                        "Predict-only needs a labeled run of this same sequence model first. "
                        "Load labeled windows, click Run model, then load unlabeled windows of the same shape."
                    )
                if bool(fitted.get("prepare")) != bool(state["prepare"]):
                    raise ValueError("Use the same preparation setting that was used to fit the model.")
                result = predict_sequence(pack, fitted)
                result["input_names"] = pack.get("channel_names")
                result["target_name"] = None
            else:
                bar = st.progress(0.0, text="Training sequence model…")

                def _progress(frac, text):
                    bar.progress(frac, text=text)

                result = run_sequence_experiment(
                    pack,
                    spec["id"],
                    state["params"],
                    state["prepare"],
                    state["use_regularization"],
                    progress=_progress,
                )
                result["input_names"] = pack.get("channel_names")
                result["target_name"] = "label"
                bar.empty()
                st.session_state["fitted"] = fitted_from_result(result)
        st.session_state["last_result"] = result
    except Exception as exc:  # noqa: BLE001
        st.session_state["last_result"] = None
        st.error(str(exc))


def render_experiments() -> None:
    state = collect_experiment_controls()
    spec = state["spec"]
    explanation = explanation_for(spec["id"])
    st.markdown('<div class="section-label">How this model thinks</div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="help-card">', unsafe_allow_html=True)
        st.write(explanation["thinks"])
        st.caption(explanation["picture"])
        st.caption(f"Good first try: {explanation['first_try']}")
        st.caption(f"Common mistake: {explanation['mistake']}")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        show_pyplot(teaching_figure(spec["id"]))

    if state["load_error"]:
        st.error(state["load_error"])
        return

    if spec["input_kind"] == "tabular" and state["tabular_frame"] is not None:
        render_tabular_preview(state["tabular_frame"])
    elif spec["input_kind"] == "sequence" and state["sequence_pack"] is not None:
        render_sequence_preview(state["sequence_pack"])
    else:
        st.info("Load a sample, a built-in dataset, or your own file from the left pane.")

    sequence_unlabeled = (
        spec["input_kind"] == "sequence"
        and state["sequence_pack"] is not None
        and state["sequence_pack"].get("y") is None
    )
    tabular_unlabeled = (
        spec["input_kind"] == "tabular"
        and state["tabular_frame"] is not None
        and state["target_col"] is None
    )
    if tabular_unlabeled or sequence_unlabeled:
        st.info("No target or label was provided, so this run will predict only and skip scores.")

    if state["run_clicked"]:
        run_selected_model(state)

    result = st.session_state.get("last_result")
    if result and result["setup"]["model_id"] == spec["id"]:
        render_results(result)


def main() -> None:
    apply_theme()
    with st.sidebar:
        st.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
        workspace = st.radio(
            "Workspace",
            ["Model experiments", "Matrix workbench"],
            label_visibility="collapsed",
        )
    st.title("Experiment Model Lab")
    st.markdown(
        '<p class="app-subtitle">Load data, choose a model, and inspect scores, charts, and a short reading of the result.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    if workspace == "Matrix workbench":
        render_matrix_workbench()
    else:
        render_experiments()
    st.markdown(
        '<p class="footer-note">Each run fits the selected algorithm on the loaded data. Sample files are included for a first pass.</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
