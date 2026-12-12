"""Single and batch prediction helpers with input validation and risk categorization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.evaluate import (
    build_shap_explainer,
    compute_shap_for_samples,
    format_shap_contributions,
    get_positive_probabilities,
)
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    load_dataset,
    split_features_target,
    validate_input_dataframe,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "reports" / "evaluation_metrics.json"
PREDICTION_DISCLAIMER = (
    "Estimate only: predictions are derived from historical patterns in synthetic AI4I 2020 data "
    "and do not guarantee that a machine will or will not fail."
)


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the saved preprocessing-plus-model pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. Run 'python -m src.train' first."
        )
    return joblib.load(path)


def load_tuned_threshold(evaluation_path: str | Path = DEFAULT_EVALUATION_PATH, default: float = 0.50) -> float:
    """Load the validation-tuned decision threshold from evaluation_metrics.json."""
    path = Path(evaluation_path)
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return float(data.get("threshold_tuning", {}).get("tuned_threshold", default))
    except (OSError, ValueError, TypeError):
        return default


def classify_risk(probability: float | None, threshold: float) -> Tuple[str, str]:
    """Map predicted failure probability and tuned threshold to a risk tier and next action."""
    if probability is None:
        return "Unknown", "Review prediction label and inspect operating conditions manually."

    moderate_cutoff = round(max(0.15, threshold * 0.50), 4)
    critical_cutoff = round(min(0.85, threshold + (1.0 - threshold) * 0.50), 4)

    if probability < moderate_cutoff:
        return (
            "Low Risk",
            "Continue normal operation under standard scheduled maintenance monitoring.",
        )
    if probability < threshold:
        return (
            "Moderate Risk",
            "Monitor temperature, torque, and tool wear trends; consider inspection at next scheduled stop.",
        )
    if probability < critical_cutoff:
        return (
            "High Risk",
            "Machine flagged above failure threshold. Schedule a preventive maintenance inspection promptly.",
        )
    return (
        "Critical Risk",
        "Very high failure probability. Prioritize immediate inspection of tooling, load/torque, and cooling.",
    )


def predict_single(
    input_data: Dict[str, Any],
    model: Any = None,
    threshold: float | None = None,
) -> Dict[str, Any]:
    """Validate and predict failure status for a single machine reading."""
    df_input = pd.DataFrame([input_data])
    is_valid, errors, cleaned_df = validate_input_dataframe(df_input)
    if not is_valid:
        raise ValueError("Invalid input data: " + "; ".join(errors))

    pipeline = model if model is not None else load_model()
    decision_threshold = float(threshold if threshold is not None else load_tuned_threshold())

    prob_array = get_positive_probabilities(pipeline, cleaned_df)
    if prob_array is not None:
        failure_prob = float(prob_array[0])
        predicted_class = int(failure_prob >= decision_threshold)
    else:
        failure_prob = None
        predicted_class = int(pipeline.predict(cleaned_df)[0])

    risk_category, suggested_action = classify_risk(failure_prob, decision_threshold)

    return {
        "predicted_class": predicted_class,
        "prediction_label": "Machine Failure" if predicted_class == 1 else "Normal Operation",
        "failure_probability": round(failure_prob, 4) if failure_prob is not None else None,
        "decision_threshold": round(decision_threshold, 2),
        "risk_category": risk_category,
        "suggested_action": suggested_action,
        "disclaimer": PREDICTION_DISCLAIMER,
        "validated_inputs": cleaned_df.iloc[0].to_dict(),
    }


def predict_batch(
    df: pd.DataFrame,
    model: Any = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Validate and predict failure status for multiple machine records in a DataFrame."""
    is_valid, errors, cleaned_df = validate_input_dataframe(df)
    if not is_valid:
        raise ValueError("Invalid CSV/batch input: " + "; ".join(errors))

    pipeline = model if model is not None else load_model()
    decision_threshold = float(threshold if threshold is not None else load_tuned_threshold())

    prob_array = get_positive_probabilities(pipeline, cleaned_df)
    if prob_array is not None:
        pred_classes = (prob_array >= decision_threshold).astype(int)
        probs_list = [round(float(p), 4) for p in prob_array]
    else:
        pred_classes = pipeline.predict(cleaned_df).astype(int)
        probs_list = [None] * len(cleaned_df)

    result_df = df.copy().reset_index(drop=True)
    result_df["Predicted_Class"] = pred_classes
    result_df["Prediction_Status"] = [
        "Machine Failure" if c == 1 else "Normal Operation" for c in pred_classes
    ]
    result_df["Failure_Probability"] = probs_list
    result_df["Decision_Threshold"] = round(decision_threshold, 2)

    risks = [classify_risk(p, decision_threshold) for p in probs_list]
    result_df["Risk_Category"] = [r[0] for r in risks]
    result_df["Suggested_Action"] = [r[1] for r in risks]

    return result_df


def explain_single_prediction(
    input_data: Dict[str, Any],
    model: Any = None,
    background_data: pd.DataFrame | None = None,
    explainer_bundle: Tuple[Any, list[str]] | None = None,
) -> Dict[str, Any]:
    """Compute local SHAP feature contributions for a single validated machine reading."""
    df_input = pd.DataFrame([input_data])
    is_valid, errors, cleaned_df = validate_input_dataframe(df_input)
    if not is_valid:
        raise ValueError("Invalid input data for SHAP explanation: " + "; ".join(errors))

    pipeline = model if model is not None else load_model()

    if explainer_bundle is not None:
        # Reuse a pre-built (cached) explainer in interactive UI sessions to avoid rebuilding each click.
        explainer, feature_names = explainer_bundle
    else:
        if background_data is None:
            raw_df = load_dataset(DEFAULT_DATA_PATH)
            X_all, _ = split_features_target(raw_df)
            background_data = X_all.sample(n=min(200, len(X_all)), random_state=42)
        else:
            background_data = background_data[FEATURE_COLUMNS]

        explainer, feature_names = build_shap_explainer(pipeline, background_data)

    shap_vals, _, base_val = compute_shap_for_samples(pipeline, explainer, feature_names, cleaned_df)
    contributions = format_shap_contributions(feature_names, shap_vals[0])

    return {
        "base_value": float(base_val),
        "contributions": contributions,
    }
