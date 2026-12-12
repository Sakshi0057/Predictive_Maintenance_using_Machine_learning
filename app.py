"""Streamlit Web Application: Predictive Maintenance – Machine Health Monitoring System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.evaluate import build_shap_explainer
from src.predict import (
    DEFAULT_EVALUATION_PATH,
    DEFAULT_MODEL_PATH,
    PREDICTION_DISCLAIMER,
    explain_single_prediction,
    load_model,
    load_tuned_threshold,
    predict_batch,
    predict_single,
)
from src.preprocessing import (
    ALLOWED_MACHINE_TYPES,
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    FEATURE_VALIDATION_BOUNDS,
    PROJECT_ROOT,
    load_dataset,
    split_features_target,
)

EDA_SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_summary.json"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
SHAP_SUMMARY_PATH = PROJECT_ROOT / "reports" / "shap_values_summary.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

DEFAULT_SAMPLE = {
    "Type": "M",
    "Air temperature [K]": 298.5,
    "Process temperature [K]": 308.8,
    "Rotational speed [rpm]": 1520.0,
    "Torque [Nm]": 40.5,
    "Tool wear [min]": 60.0,
}

NORMAL_SAMPLE = {
    "Type": "M",
    "Air temperature [K]": 298.2,
    "Process temperature [K]": 308.7,
    "Rotational speed [rpm]": 1550.0,
    "Torque [Nm]": 38.0,
    "Tool wear [min]": 25.0,
}

HIGH_RISK_SAMPLE = {
    "Type": "L",
    "Air temperature [K]": 303.5,
    "Process temperature [K]": 311.2,
    "Rotational speed [rpm]": 1290.0,
    "Torque [Nm]": 64.5,
    "Tool wear [min]": 215.0,
}

_INPUT_WIDGET_KEYS = {
    "Type": "inp_type",
    "Air temperature [K]": "inp_air_temp",
    "Process temperature [K]": "inp_process_temp",
    "Rotational speed [rpm]": "inp_rot_speed",
    "Torque [Nm]": "inp_torque",
    "Tool wear [min]": "inp_tool_wear",
}

st.set_page_config(
    page_title="Predictive Maintenance – Machine Health Monitoring System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_model() -> Any:
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_data
def get_cached_json(path_str: str) -> Dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_cached_comparison() -> pd.DataFrame:
    if not MODEL_COMPARISON_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(MODEL_COMPARISON_PATH)


@st.cache_data
def get_cached_background_sample() -> pd.DataFrame:
    df = load_dataset(DEFAULT_DATA_PATH)
    X, _ = split_features_target(df)
    return X.sample(n=min(150, len(X)), random_state=42)


@st.cache_resource
def get_cached_shap_explainer(_model: Any) -> tuple[Any, list[str]]:
    """Build and cache the SHAP explainer once so per-prediction explanations run quickly."""
    bg_sample = get_cached_background_sample()
    return build_shap_explainer(_model, bg_sample)


def _apply_sample_preset(sample: Dict[str, Any]) -> None:
    """Populate Streamlit widget keys so preset buttons update form fields immediately."""
    for feature_name, widget_key in _INPUT_WIDGET_KEYS.items():
        st.session_state[widget_key] = sample[feature_name]


def render_shap_bar_chart(contributions: list[dict], title: str) -> None:
    """Render a horizontal bar chart of local SHAP feature contributions."""
    contrib_df = pd.DataFrame(contributions)
    contrib_df = contrib_df.sort_values("shap_value", key=lambda s: s.abs(), ascending=True)

    colors = ["#D64045" if val > 0 else "#2E86AB" for val in contrib_df["shap_value"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(contrib_df["feature"], contrib_df["shap_value"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_title(title)
    ax.set_xlabel("SHAP Contribution (+ increases failure risk, - decreases failure risk)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_image_if_exists(filename: str, caption: str) -> None:
    img_path = FIGURES_DIR / filename
    if img_path.exists():
        st.image(str(img_path), caption=caption, width="stretch")
    else:
        st.info(f"Visualization `{filename}` not found. Run `python -m src.eda` and `python -m src.train` to generate it.")


def render_home_dashboard(eda_summary: Dict[str, Any], eval_metrics: Dict[str, Any]) -> None:
    st.title("⚙️ Predictive Maintenance – Machine Health Monitoring System")
    st.markdown(
        """
        This application demonstrates an end-to-end **Supervised Machine Learning Classification** workflow
        built on the **AI4I 2020 Predictive Maintenance Dataset** to estimate whether an industrial machine
        is operating normally or is at elevated risk of failure.
        """
    )

    st.warning(
        "**Prototype Notice:** The AI4I 2020 dataset is synthetic and designed for educational/benchmarking use. "
        "All model predictions are probability estimates—not guarantees—and should not be used as the sole basis "
        "for safety-critical maintenance decisions."
    )

    # Historical dataset statistics
    st.subheader("📊 Historical Dataset Overview (Actual Dataset Labels)")
    if eda_summary:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Records", f"{eda_summary['total_records']:,}")
        c2.metric("Normal Cases (0)", f"{eda_summary['normal_count']:,}")
        c3.metric("Failure Cases (1)", f"{eda_summary['failure_count']:,}")
        c4.metric("Failure Rate", f"{eda_summary['failure_rate'] * 100:.2f}%")
        c5.metric("Imbalance Ratio", f"{eda_summary['imbalance_ratio']}:1")

        st.caption(
            f"Data quality check: {eda_summary['missing_values_total']} missing values, "
            f"{eda_summary['duplicate_rows']} duplicate rows. Target leakage columns "
            "(UDI, Product ID, TWF, HDF, PWF, OSF, RNF) are strictly excluded from model inputs."
        )
    else:
        st.info("EDA summary not found yet. Run `python -m src.eda`.")

    # Selected model summary
    st.subheader("🤖 Selected Production Pipeline")
    if eval_metrics:
        test_m = eval_metrics.get("test_metrics_at_tuned_threshold", {})
        tuned_thr = eval_metrics.get("threshold_tuning", {}).get("tuned_threshold", 0.50)
        splits = eval_metrics.get("dataset_splits", {})

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Selected Model", eval_metrics.get("selected_model", "N/A"))
        m2.metric("Decision Threshold", f"{tuned_thr:.2f}")
        m3.metric("Test Recall (Failure)", f"{test_m.get('recall', 0):.3f}")
        m4.metric("Test Precision (Failure)", f"{test_m.get('precision', 0):.3f}")
        m5.metric("Test PR-AUC", f"{test_m.get('pr_auc', 0):.3f}")

        st.markdown(
            f"**Data Split (Stratified 60/20/20):** {splits.get('train_samples', 0):,} train "
            f"({splits.get('train_failures', 0)} failures) • {splits.get('validation_samples', 0):,} validation "
            f"({splits.get('validation_failures', 0)} failures) • {splits.get('test_samples', 0):,} held-out test "
            f"({splits.get('test_failures', 0)} failures)."
        )
    else:
        st.info("Evaluation report not found yet. Run `python -m src.train`.")

    # EDA Visualizations
    st.subheader("🔍 Exploratory Data Analysis (Historical Dataset Labels)")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Target & Type Breakdown",
            "Feature Distributions",
            "Correlation Heatmap",
            "Sensor Interactions",
        ]
    )
    with tab1:
        show_image_if_exists(
            "eda_target_distribution.png",
            "Historical Dataset Labels: Severe 28.5:1 class imbalance (3.39% failures); Type L shows highest failure rate.",
        )
    with tab2:
        show_image_if_exists(
            "eda_feature_distributions.png",
            "Historical Dataset Labels: Failed machines exhibit higher torque, higher tool wear, and higher air temperature.",
        )
    with tab3:
        show_image_if_exists(
            "eda_correlation_heatmap.png",
            "Historical Dataset Labels: Strong correlation between Air and Process temperature, and inverse relationship between Speed and Torque.",
        )
    with tab4:
        show_image_if_exists(
            "eda_sensor_relationships.png",
            "Historical Dataset Labels: Failures cluster in extreme high-torque/low-speed, high-speed/low-torque, and narrow temperature-gap regions.",
        )


def render_single_prediction(model: Any, tuned_threshold: float) -> None:
    st.title("🔎 Single Machine Prediction")
    st.markdown(
        "Enter current operating parameters for a single machine to estimate failure risk. "
        f"The active decision threshold is **{tuned_threshold:.2f}** (tuned on validation data)."
    )

    # Pre-populate widget session keys once so preset buttons and manual edits stay cleanly synced.
    for feature_name, widget_key in _INPUT_WIDGET_KEYS.items():
        if widget_key not in st.session_state:
            st.session_state[widget_key] = DEFAULT_SAMPLE[feature_name]

    col_btn1, col_btn2, _ = st.columns([1, 1, 3])
    with col_btn1:
        st.button(
            "Load Normal Sample",
            width="stretch",
            on_click=_apply_sample_preset,
            args=(NORMAL_SAMPLE,),
        )
    with col_btn2:
        st.button(
            "Load High-Risk Sample",
            width="stretch",
            on_click=_apply_sample_preset,
            args=(HIGH_RISK_SAMPLE,),
        )

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            machine_type = st.selectbox(
                "Machine Type (Quality Grade)",
                options=ALLOWED_MACHINE_TYPES,
                key=_INPUT_WIDGET_KEYS["Type"],
                help="L = Low, M = Medium, H = High product quality variant.",
            )
            air_temp = st.number_input(
                "Air temperature [K]",
                min_value=float(FEATURE_VALIDATION_BOUNDS["Air temperature [K]"][0]),
                max_value=float(FEATURE_VALIDATION_BOUNDS["Air temperature [K]"][1]),
                step=0.1,
                key=_INPUT_WIDGET_KEYS["Air temperature [K]"],
            )
        with c2:
            process_temp = st.number_input(
                "Process temperature [K]",
                min_value=float(FEATURE_VALIDATION_BOUNDS["Process temperature [K]"][0]),
                max_value=float(FEATURE_VALIDATION_BOUNDS["Process temperature [K]"][1]),
                step=0.1,
                key=_INPUT_WIDGET_KEYS["Process temperature [K]"],
            )
            rotational_speed = st.number_input(
                "Rotational speed [rpm]",
                min_value=float(FEATURE_VALIDATION_BOUNDS["Rotational speed [rpm]"][0]),
                max_value=float(FEATURE_VALIDATION_BOUNDS["Rotational speed [rpm]"][1]),
                step=10.0,
                key=_INPUT_WIDGET_KEYS["Rotational speed [rpm]"],
            )
        with c3:
            torque = st.number_input(
                "Torque [Nm]",
                min_value=float(FEATURE_VALIDATION_BOUNDS["Torque [Nm]"][0]),
                max_value=float(FEATURE_VALIDATION_BOUNDS["Torque [Nm]"][1]),
                step=0.5,
                key=_INPUT_WIDGET_KEYS["Torque [Nm]"],
            )
            tool_wear = st.number_input(
                "Tool wear [min]",
                min_value=float(FEATURE_VALIDATION_BOUNDS["Tool wear [min]"][0]),
                max_value=float(FEATURE_VALIDATION_BOUNDS["Tool wear [min]"][1]),
                step=1.0,
                key=_INPUT_WIDGET_KEYS["Tool wear [min]"],
            )

        submitted = st.form_submit_button("Predict Machine Health", type="primary", width="stretch")

    if submitted:
        payload = {
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }

        try:
            result = predict_single(payload, model=model, threshold=tuned_threshold)
        except ValueError as err:
            st.error(f"Validation error: {err}")
            return

        st.divider()
        r1, r2, r3 = st.columns(3)
        prob = result["failure_probability"]
        prob_str = f"{prob * 100:.2f}%" if prob is not None else "N/A"

        r1.metric("Predicted Class", result["prediction_label"])
        r2.metric("Estimated Failure Probability", prob_str)
        r3.metric("Risk Category", result["risk_category"])

        if result["predicted_class"] == 1:
            st.error(f"**Suggested Next Action:** {result['suggested_action']}")
        elif result["risk_category"] == "Moderate Risk":
            st.warning(f"**Suggested Next Action:** {result['suggested_action']}")
        else:
            st.success(f"**Suggested Next Action:** {result['suggested_action']}")

        st.info(
            f"**Disclaimer:** {result['disclaimer']} "
            f"(Risk categories use the documented decision threshold `{tuned_threshold:.2f}`: "
            f"Low < {max(0.15, tuned_threshold * 0.5):.2f}, "
            f"Moderate < {tuned_threshold:.2f}, "
            f"High < {min(0.85, tuned_threshold + (1.0 - tuned_threshold) * 0.5):.2f}, "
            f"Critical >= {min(0.85, tuned_threshold + (1.0 - tuned_threshold) * 0.5):.2f}.)"
        )

        # Individual SHAP Explanation
        with st.expander("Explain This Prediction (Local SHAP Feature Contributions)", expanded=True):
            try:
                explainer_bundle = get_cached_shap_explainer(model)
                shap_info = explain_single_prediction(
                    payload,
                    model=model,
                    explainer_bundle=explainer_bundle,
                )
                render_shap_bar_chart(
                    shap_info["contributions"],
                    "Feature Contributions to This Machine's Failure Probability",
                )
                st.caption(
                    f"Baseline expected probability across sample: {shap_info['base_value']:.4f}. "
                    "SHAP values show how each input pushed the model's estimate higher (red) or lower (blue); "
                    "this explains model behavior and does not prove physical causation."
                )
            except Exception as exc:
                st.warning(f"Could not compute live SHAP explanation: {exc}")


def render_bulk_prediction(model: Any, tuned_threshold: float) -> None:
    st.title("📁 Bulk CSV Prediction")
    st.markdown(
        "Upload a CSV file containing machine operating readings to generate batch predictions and download results. "
        f"Required columns: `{', '.join(FEATURE_COLUMNS)}`."
    )

    # Sample template download
    sample_template = pd.DataFrame(
        [
            {"Type": "M", "Air temperature [K]": 298.2, "Process temperature [K]": 308.7, "Rotational speed [rpm]": 1550, "Torque [Nm]": 38.0, "Tool wear [min]": 25},
            {"Type": "L", "Air temperature [K]": 303.5, "Process temperature [K]": 311.2, "Rotational speed [rpm]": 1290, "Torque [Nm]": 64.5, "Tool wear [min]": 215},
            {"Type": "H", "Air temperature [K]": 299.1, "Process temperature [K]": 309.4, "Rotational speed [rpm]": 1480, "Torque [Nm]": 42.0, "Tool wear [min]": 95},
        ]
    )
    st.download_button(
        label="Download Sample Input CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_machine_readings.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload CSV file for batch prediction", type=["csv"])
    if uploaded_file is None:
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Unable to read uploaded CSV file: {exc}")
        return

    try:
        results_df = predict_batch(raw_df, model=model, threshold=tuned_threshold)
    except ValueError as err:
        st.error(f"Input validation failed: {err}")
        return

    st.success(f"Successfully analyzed {len(results_df):,} machine records.")
    st.info(f"**Note:** {PREDICTION_DISCLAIMER}")

    # Batch prediction summary (clearly labeled as Model Predictions)
    st.subheader("📈 Batch Summary (Model Predictions)")
    total_records = len(results_df)
    predicted_failures = int((results_df["Predicted_Class"] == 1).sum())
    predicted_normal = total_records - predicted_failures
    predicted_rate = (predicted_failures / total_records) * 100.0 if total_records > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records Analyzed", f"{total_records:,}")
    k2.metric("Predicted Normal", f"{predicted_normal:,}")
    k3.metric("Predicted Failures", f"{predicted_failures:,}")
    k4.metric("Predicted Failure Rate", f"{predicted_rate:.2f}%")

    c_left, c_right = st.columns(2)
    with c_left:
        risk_counts = (
            results_df["Risk_Category"]
            .value_counts()
            .reindex(["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"], fill_value=0)
        )
        fig, ax = plt.subplots(figsize=(6, 3.8))
        risk_counts.plot(kind="bar", color=["#2E86AB", "#F6AE2D", "#F26419", "#D64045"], ax=ax)
        ax.set_title("Model Predictions: Risk Category Breakdown")
        ax.set_xlabel("")
        ax.set_ylabel("Machine Count")
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c_right:
        if results_df["Failure_Probability"].notna().any():
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.hist(results_df["Failure_Probability"].dropna(), bins=20, color="#4C72B0", edgecolor="white")
            ax.axvline(tuned_threshold, color="#D64045", linestyle="--", linewidth=2, label=f"Threshold = {tuned_threshold:.2f}")
            ax.set_title("Model Predictions: Failure Probability Distribution")
            ax.set_xlabel("Predicted Failure Probability")
            ax.set_ylabel("Count")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("📋 Prediction Results Table")
    st.dataframe(results_df, width="stretch")

    st.download_button(
        label="Download Batch Prediction Results (CSV)",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="predictive_maintenance_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_performance_dashboard(eval_metrics: Dict[str, Any], comparison_df: pd.DataFrame) -> None:
    st.title("📊 Model Performance Dashboard")
    st.markdown(
        "All metrics below are computed from actual validation and held-out test runs—no simulated or placeholder numbers."
    )

    if not eval_metrics or comparison_df.empty:
        st.warning("Evaluation artifacts are missing. Run `python -m src.train` first.")
        return

    st.subheader("1. Validation Model Comparison (Baseline vs. Class-Weighted vs. SMOTE)")
    st.markdown(
        "Notice why **Accuracy alone is misleading**: the Dummy Most-Frequent baseline achieves **96.6% accuracy** "
        "simply by predicting Normal for every machine, but catches **0% of actual failures (Recall = 0.0)**."
    )

    display_df = comparison_df.copy()
    numeric_cols = ["accuracy", "precision", "recall", "f1_score", "f2_score", "roc_auc", "pr_auc"]
    for col in numeric_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].round(4)
    st.dataframe(display_df, width="stretch")

    show_image_if_exists(
        "model_comparison_bar.png",
        "Validation PR-AUC, F1-Score, Recall, and Precision across all 9 evaluated pipelines.",
    )

    st.subheader("2. Validation Threshold Tuning & Untouched Test Set Results")
    tuned_thr = eval_metrics["threshold_tuning"]["tuned_threshold"]
    test_tuned = eval_metrics["test_metrics_at_tuned_threshold"]
    test_default = eval_metrics["test_metrics_at_default_threshold"]

    st.markdown(
        f"**Selected Model:** `{eval_metrics['selected_model']}`  \n"
        f"**Threshold Tuning Strategy:** {eval_metrics['threshold_tuning']['tuning_strategy']} -> "
        f"**Tuned Threshold = `{tuned_thr:.2f}`**"
    )

    t1, t2, t3, t4, t5, t6 = st.columns(6)
    t1.metric("Test Accuracy", f"{test_tuned['accuracy']:.4f}")
    t2.metric("Test Precision", f"{test_tuned['precision']:.4f}")
    t3.metric("Test Recall", f"{test_tuned['recall']:.4f}")
    t4.metric("Test F1-Score", f"{test_tuned['f1_score']:.4f}")
    t5.metric("Test ROC-AUC", f"{test_tuned['roc_auc']:.4f}")
    t6.metric("Test PR-AUC", f"{test_tuned['pr_auc']:.4f}")

    st.caption(
        f"At default threshold 0.50 on test set: Recall = {test_default['recall']:.4f}, "
        f"Precision = {test_default['precision']:.4f}, F1 = {test_default['f1_score']:.4f}. "
        f"At tuned threshold {tuned_thr:.2f}: Recall = {test_tuned['recall']:.4f}, "
        f"Precision = {test_tuned['precision']:.4f}, F1 = {test_tuned['f1_score']:.4f} "
        f"(TP={test_tuned['tp']}, FP={test_tuned['fp']}, FN={test_tuned['fn']}, TN={test_tuned['tn']})."
    )

    c_left, c_right = st.columns(2)
    with c_left:
        show_image_if_exists(
            "threshold_tuning_curve.png",
            "Validation Precision, Recall, F1, and F2 curves across decision thresholds.",
        )
    with c_right:
        show_image_if_exists(
            "best_model_confusion_matrix.png",
            f"Test Set Confusion Matrix at tuned threshold {tuned_thr:.2f}.",
        )

    show_image_if_exists(
        "best_model_roc_pr_curves.png",
        "Test Set ROC Curve and Precision-Recall Curve with tuned operating point marked.",
    )


def render_explainability_dashboard(shap_summary: Dict[str, Any]) -> None:
    st.title("🧠 Explainability Dashboard (SHAP)")
    st.markdown(
        "SHAP (SHapley Additive exPlanations) quantifies how much each sensor reading contributed to pushing "
        "a machine's predicted failure probability higher or lower relative to the baseline."
    )
    st.info(
        "**Important Note:** Feature importance and SHAP attributions explain how the trained model makes predictions; "
        "they indicate statistical associations learned from data and do not by themselves prove physical causation."
    )

    if not shap_summary:
        st.warning("SHAP summary not found. Run `python -m src.train` first.")
        return

    st.caption(f"Explainer used: `{shap_summary.get('explainer_type', 'N/A')}`")

    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists(
            "shap_global_importance.png",
            "Global feature importance ranked by mean absolute SHAP value.",
        )
    with col2:
        show_image_if_exists(
            "shap_summary_beeswarm.png",
            "SHAP summary beeswarm: red = high feature value, blue = low feature value.",
        )

    st.subheader("Global Feature Ranking")
    imp_df = pd.DataFrame(shap_summary.get("global_importance", []))
    if not imp_df.empty:
        st.dataframe(imp_df, width="stretch")

    st.subheader("Individual Test-Set Prediction Explanations")
    local_examples = shap_summary.get("local_examples", {})
    ex1, ex2 = st.columns(2)

    with ex1:
        fail_ex = local_examples.get("high_risk_failure_case")
        if fail_ex:
            st.markdown(
                f"**Actual Failure Example** — Predicted Failure Probability: "
                f"**{fail_ex['predicted_probability'] * 100:.2f}%**"
            )
            st.json(fail_ex["inputs"])
            render_shap_bar_chart(
                fail_ex["contributions"],
                "SHAP Contributions: High-Risk Failure Case",
            )

    with ex2:
        norm_ex = local_examples.get("low_risk_normal_case")
        if norm_ex:
            st.markdown(
                f"**Normal Operation Example** — Predicted Failure Probability: "
                f"**{norm_ex['predicted_probability'] * 100:.2f}%**"
            )
            st.json(norm_ex["inputs"])
            render_shap_bar_chart(
                norm_ex["contributions"],
                "SHAP Contributions: Low-Risk Normal Case",
            )


def main() -> None:
    eda_summary = get_cached_json(str(EDA_SUMMARY_PATH))
    eval_metrics = get_cached_json(str(DEFAULT_EVALUATION_PATH))
    shap_summary = get_cached_json(str(SHAP_SUMMARY_PATH))
    comparison_df = get_cached_comparison()
    tuned_threshold = load_tuned_threshold(DEFAULT_EVALUATION_PATH)

    try:
        model = get_cached_model()
        model_loaded = True
    except FileNotFoundError as exc:
        model = None
        model_loaded = False
        st.sidebar.error(str(exc))

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Select View",
        options=[
            "Home Dashboard",
            "Single Machine Prediction",
            "Bulk CSV Prediction",
            "Model Performance Dashboard",
            "Explainability Dashboard",
        ],
    )

    st.sidebar.divider()
    if eval_metrics:
        st.sidebar.markdown(f"**Active Model:**  \n{eval_metrics.get('selected_model', 'N/A')}")
        st.sidebar.markdown(f"**Decision Threshold:** `{tuned_threshold:.2f}`")
    st.sidebar.caption("AI4I 2020 Synthetic Dataset Prototype")

    if page == "Home Dashboard":
        render_home_dashboard(eda_summary, eval_metrics)
    elif page == "Single Machine Prediction":
        if model_loaded:
            render_single_prediction(model, tuned_threshold)
        else:
            st.error("Model pipeline could not be loaded.")
    elif page == "Bulk CSV Prediction":
        if model_loaded:
            render_bulk_prediction(model, tuned_threshold)
        else:
            st.error("Model pipeline could not be loaded.")
    elif page == "Model Performance Dashboard":
        render_performance_dashboard(eval_metrics, comparison_df)
    elif page == "Explainability Dashboard":
        render_explainability_dashboard(shap_summary)


if __name__ == "__main__":
    main()
