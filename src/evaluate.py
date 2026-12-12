"""Model evaluation, validation threshold tuning, visualization, and SHAP explainability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.preprocessing import PROJECT_ROOT

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification metrics with failure class = 1."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, y_pred, beta=2, pos_label=1, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = 0.0
        metrics["pr_auc"] = 0.0

    return metrics


def get_positive_probabilities(pipeline: Any, X: pd.DataFrame) -> np.ndarray | None:
    """Safely extract class-1 predicted probabilities from a fitted pipeline."""
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1]
    return None


def tune_threshold_on_validation(
    y_val: np.ndarray | pd.Series,
    y_val_prob: np.ndarray,
    min_precision: float = 0.50,
) -> Tuple[float, pd.DataFrame]:
    """Tune classification threshold strictly on validation probabilities.

    Selects the threshold maximizing F2-score (which weighs failure recall 2x
    higher than precision) subject to achieving at least `min_precision`.
    Falls back to maximum F1-score if no threshold meets `min_precision`.
    """
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    rows = []
    for thr in thresholds:
        preds = (y_val_prob >= thr).astype(int)
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_val, preds, pos_label=1, zero_division=0)),
                "recall": float(recall_score(y_val, preds, pos_label=1, zero_division=0)),
                "f1_score": float(f1_score(y_val, preds, pos_label=1, zero_division=0)),
                "f2_score": float(fbeta_score(y_val, preds, beta=2, pos_label=1, zero_division=0)),
            }
        )

    sweep_df = pd.DataFrame(rows)
    eligible = sweep_df[sweep_df["precision"] >= min_precision]

    if not eligible.empty:
        best_row = eligible.sort_values(
            by=["f2_score", "f1_score", "recall"], ascending=False
        ).iloc[0]
    else:
        best_row = sweep_df.sort_values(
            by=["f1_score", "recall"], ascending=False
        ).iloc[0]

    return float(best_row["threshold"]), sweep_df


def plot_model_comparison(comparison_df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Plot validation PR-AUC, F1-score, Recall, and Precision across candidate models."""
    import seaborn as sns

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_path = output_path or (FIGURES_DIR / "model_comparison_bar.png")

    plot_df = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=["pr_auc", "f1_score", "recall", "precision"],
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "pr_auc": "PR-AUC",
        "f1_score": "F1-Score",
        "recall": "Recall (Failure)",
        "precision": "Precision (Failure)",
    }
    plot_df["Metric"] = plot_df["Metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    sns.barplot(data=plot_df, y="model_name", x="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_title("Validation Performance Comparison Across Candidate Models")
    ax.set_xlabel("Score (0.0 to 1.0)")
    ax.set_ylabel("")
    ax.set_xlim(0, 1.05)
    ax.legend(title="Evaluation Metric", loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_threshold_tuning(
    sweep_df: pd.DataFrame,
    chosen_threshold: float,
    output_path: Path | None = None,
) -> Path:
    """Plot Precision, Recall, F1, and F2 across thresholds on the validation set."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_path = output_path or (FIGURES_DIR / "threshold_tuning_curve.png")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", linewidth=2)
    ax.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall (Failure)", linewidth=2)
    ax.plot(sweep_df["threshold"], sweep_df["f1_score"], label="F1-Score", linewidth=2)
    ax.plot(sweep_df["threshold"], sweep_df["f2_score"], label="F2-Score", linewidth=2, linestyle="--")
    ax.axvline(
        chosen_threshold,
        color="#D64045",
        linestyle=":",
        linewidth=2,
        label=f"Chosen Threshold = {chosen_threshold:.2f}",
    )
    ax.set_title("Validation Threshold Tuning: Precision vs. Recall Trade-off")
    ax.set_xlabel("Decision Threshold (Failure Probability)")
    ax.set_ylabel("Metric Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_confusion_matrix_figure(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    threshold: float,
    output_path: Path | None = None,
) -> Path:
    """Save a formatted confusion matrix heatmap for test evaluation."""
    import seaborn as sns

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_path = output_path or (FIGURES_DIR / "best_model_confusion_matrix.png")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Normal (0)", "Predicted Failure (1)"],
        yticklabels=["Actual Normal (0)", "Actual Failure (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Test Confusion Matrix: {model_name}\n(Threshold = {threshold:.2f})")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_roc_and_pr_curves(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    model_name: str,
    threshold: float,
    output_path: Path | None = None,
) -> Tuple[Path, Dict[str, list[float]]]:
    """Plot ROC and Precision-Recall curves on test data and return curve coordinates."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_path = output_path or (FIGURES_DIR / "best_model_roc_pr_curves.png")

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    y_pred_thr = (y_prob >= threshold).astype(int)
    op_prec = precision_score(y_true, y_pred_thr, pos_label=1, zero_division=0)
    op_rec = recall_score(y_true, y_pred_thr, pos_label=1, zero_division=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    axes[0].plot(fpr, tpr, color="#2E86AB", linewidth=2.2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Classifier")
    axes[0].set_title(f"Test ROC Curve — {model_name}")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rec_curve, prec_curve, color="#D64045", linewidth=2.2, label=f"PR Curve (AP = {pr_auc:.4f})")
    axes[1].scatter([op_rec], [op_prec], color="black", s=70, zorder=5, label=f"Tuned Threshold ({threshold:.2f})")
    baseline_rate = float(np.mean(y_true))
    axes[1].axhline(baseline_rate, color="gray", linestyle="--", label=f"Baseline Positive Rate ({baseline_rate:.3f})")
    axes[1].set_title(f"Test Precision-Recall Curve — {model_name}")
    axes[1].set_xlabel("Recall (Failure Class)")
    axes[1].set_ylabel("Precision (Failure Class)")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    curve_data = {
        "fpr": [round(float(x), 5) for x in fpr],
        "tpr": [round(float(x), 5) for x in tpr],
        "pr_precision": [round(float(x), 5) for x in prec_curve],
        "pr_recall": [round(float(x), 5) for x in rec_curve],
    }
    return save_path, curve_data


def _extract_class1_shap_values(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across model types and shap versions to shape (n_samples, n_features)."""
    import shap

    if isinstance(raw_shap, shap.Explanation):
        vals = raw_shap.values
    else:
        vals = raw_shap

    if isinstance(vals, list):
        # Binary classifier returning [class0_array, class1_array]
        arr = np.asarray(vals[1] if len(vals) > 1 else vals[0], dtype=float)
    else:
        arr = np.asarray(vals, dtype=float)

    if arr.ndim == 3:
        # Shape (n_samples, n_features, n_classes)
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

    return arr


def _extract_base_value(explainer: Any) -> float:
    """Extract scalar expected value for class 1 safely."""
    ev = getattr(explainer, "expected_value", 0.0)
    arr = np.asarray(ev, dtype=float).ravel()
    if arr.size >= 2:
        return float(arr[1])
    if arr.size == 1:
        return float(arr[0])
    return 0.0


def build_shap_explainer(pipeline: Any, X_background: pd.DataFrame) -> Tuple[Any, list[str]]:
    """Build a compatible SHAP explainer for the fitted pipeline's classifier."""
    import shap

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    X_bg_transformed = preprocessor.transform(X_background)
    if hasattr(X_bg_transformed, "toarray"):
        X_bg_transformed = X_bg_transformed.toarray()

    cls_name = classifier.__class__.__name__
    if cls_name in {"XGBClassifier", "RandomForestClassifier", "DecisionTreeClassifier"}:
        try:
            explainer = shap.TreeExplainer(classifier)
            return explainer, feature_names
        except (ValueError, TypeError, RuntimeError):
            # XGBoost 3.x saves base_score as bracketed text, which some SHAP TreeExplainer
            # releases cannot parse directly; fall back cleanly to model-agnostic PermutationExplainer.
            pass
    elif cls_name == "LogisticRegression":
        try:
            explainer = shap.LinearExplainer(classifier, X_bg_transformed)
            return explainer, feature_names
        except (ValueError, TypeError, RuntimeError):
            pass

    if hasattr(classifier, "predict_proba"):
        predict_fn = lambda data: classifier.predict_proba(data)[:, 1]
    else:
        predict_fn = classifier.predict

    explainer = shap.PermutationExplainer(predict_fn, X_bg_transformed)
    return explainer, feature_names


def compute_shap_for_samples(
    pipeline: Any,
    explainer: Any,
    feature_names: list[str],
    X_samples: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute class-1 SHAP values and transformed feature matrix for given input rows."""
    import shap

    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = preprocessor.transform(X_samples)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    if hasattr(explainer, "shap_values") and not isinstance(explainer, shap.PermutationExplainer):
        raw_shap = explainer.shap_values(X_trans)
        shap_vals = _extract_class1_shap_values(raw_shap)
        base_val = _extract_base_value(explainer)
    else:
        explanation = explainer(X_trans)
        shap_vals = _extract_class1_shap_values(explanation)
        bv = np.asarray(explanation.base_values, dtype=float).ravel()
        base_val = float(np.mean(bv)) if bv.size > 0 else 0.0

    return shap_vals, X_trans, base_val


def format_shap_contributions(
    feature_names: list[str],
    shap_values_row: np.ndarray,
    decimals: int | None = None,
) -> list[dict[str, Any]]:
    """Sort per-feature SHAP contributions by absolute impact (largest driver first)."""
    items = sorted(
        zip(feature_names, shap_values_row),
        key=lambda pair: abs(float(pair[1])),
        reverse=True,
    )
    return [
        {
            "feature": feat,
            "shap_value": round(float(val), decimals) if decimals is not None else float(val),
        }
        for feat, val in items
    ]


def generate_shap_artifacts(
    pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_test_prob: np.ndarray,
    output_summary_path: Path = PROJECT_ROOT / "reports" / "shap_values_summary.json",
) -> Dict[str, Any]:
    """Generate global and sample-level SHAP explanations and save figures & JSON summary."""
    import seaborn as sns
    import shap

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bg_sample = X_train.sample(n=min(100, len(X_train)), random_state=42)
    explain_sample = X_test.sample(n=min(200, len(X_test)), random_state=42)

    explainer, feature_names = build_shap_explainer(pipeline, bg_sample)
    shap_vals, X_trans, base_val = compute_shap_for_samples(
        pipeline, explainer, feature_names, explain_sample
    )

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False)

    # Global bar chart
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.barplot(
        data=importance_df,
        y="feature",
        x="mean_abs_shap",
        hue="feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("Global SHAP Feature Importance (Mean |SHAP Value|)")
    ax.set_xlabel("Mean |SHAP value| (Impact on Failure Log-Odds / Probability)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Beeswarm summary plot
    plt.figure(figsize=(9.5, 5.5))
    shap.summary_plot(
        shap_vals,
        features=X_trans,
        feature_names=feature_names,
        show=False,
    )
    plt.title("SHAP Summary Plot: Feature Impact Direction and Magnitude")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Individual explanations: pick 1 actual failure with high predicted prob & 1 normal case
    y_test_arr = np.asarray(y_test)
    fail_indices = np.where(y_test_arr == 1)[0]
    norm_indices = np.where(y_test_arr == 0)[0]

    local_examples = {}
    if len(fail_indices) > 0:
        best_fail_idx = int(fail_indices[np.argmax(y_test_prob[fail_indices])])
        fail_row = X_test.iloc[[best_fail_idx]]
        f_shap, _, f_base = compute_shap_for_samples(pipeline, explainer, feature_names, fail_row)
        local_examples["high_risk_failure_case"] = {
            "inputs": fail_row.iloc[0].to_dict(),
            "actual_label": 1,
            "predicted_probability": round(float(y_test_prob[best_fail_idx]), 4),
            "base_value": round(f_base, 4),
            "contributions": format_shap_contributions(feature_names, f_shap[0], decimals=4),
        }

    if len(norm_indices) > 0:
        best_norm_idx = int(norm_indices[np.argmin(y_test_prob[norm_indices])])
        norm_row = X_test.iloc[[best_norm_idx]]
        n_shap, _, n_base = compute_shap_for_samples(pipeline, explainer, feature_names, norm_row)
        local_examples["low_risk_normal_case"] = {
            "inputs": norm_row.iloc[0].to_dict(),
            "actual_label": 0,
            "predicted_probability": round(float(y_test_prob[best_norm_idx]), 4),
            "base_value": round(n_base, 4),
            "contributions": format_shap_contributions(feature_names, n_shap[0], decimals=4),
        }

    summary = {
        "explainer_type": explainer.__class__.__name__,
        "base_value": round(base_val, 4),
        "global_importance": [
            {"feature": row["feature"], "mean_abs_shap": round(float(row["mean_abs_shap"]), 5)}
            for _, row in importance_df.iterrows()
        ],
        "local_examples": local_examples,
    }

    with open(output_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
