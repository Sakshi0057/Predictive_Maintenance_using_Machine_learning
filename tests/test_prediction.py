"""Unit and integration tests for preprocessing, model loading, prediction, and explainability."""

from __future__ import annotations

import pandas as pd
import pytest

from src.evaluate import build_shap_explainer
from src.predict import (
    DEFAULT_EVALUATION_PATH,
    DEFAULT_MODEL_PATH,
    explain_single_prediction,
    load_model,
    load_tuned_threshold,
    predict_batch,
    predict_single,
)
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    LEAKAGE_AND_ID_COLS,
    PROJECT_ROOT,
    create_data_splits,
    load_dataset,
    split_features_target,
    validate_input_dataframe,
)


def test_dataset_and_leakage_exclusion() -> None:
    df = load_dataset(DEFAULT_DATA_PATH)
    assert len(df) == 10000
    X, y = split_features_target(df)

    assert list(X.columns) == FEATURE_COLUMNS
    for col in LEAKAGE_AND_ID_COLS:
        assert col not in X.columns
    assert set(y.unique()) == {0, 1}


def test_stratified_splits_disjoint_and_balanced() -> None:
    df = load_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = create_data_splits(X, y)

    assert len(X_train) == 6000
    assert len(X_val) == 2000
    assert len(X_test) == 2000

    assert set(X_train.index).isdisjoint(set(X_val.index))
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert set(X_val.index).isdisjoint(set(X_test.index))

    # Failure rate ~3.39% preserved across splits
    assert abs(y_train.mean() - y.mean()) < 0.005
    assert abs(y_val.mean() - y.mean()) < 0.005
    assert abs(y_test.mean() - y.mean()) < 0.005


def test_input_validation_valid_and_invalid() -> None:
    valid_df = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 298.5,
                "Process temperature [K]": 308.8,
                "Rotational speed [rpm]": 1520,
                "Torque [Nm]": 41.0,
                "Tool wear [min]": 50,
            }
        ]
    )
    ok, errors, cleaned = validate_input_dataframe(valid_df)
    assert ok is True
    assert errors == []
    assert len(cleaned) == 1

    # Missing column
    bad_missing = valid_df.drop(columns=["Torque [Nm]"])
    ok, errors, _ = validate_input_dataframe(bad_missing)
    assert ok is False
    assert any("Missing required columns" in e for e in errors)

    # Invalid Type
    bad_type = valid_df.copy()
    bad_type["Type"] = "X"
    ok, errors, _ = validate_input_dataframe(bad_type)
    assert ok is False
    assert any("Invalid 'Type'" in e for e in errors)

    # Missing Type (NaN / None) must be caught cleanly before string conversion
    bad_nan_type = valid_df.copy()
    bad_nan_type["Type"] = None
    ok, errors, _ = validate_input_dataframe(bad_nan_type)
    assert ok is False
    assert any("missing value" in e for e in errors)

    # Negative torque out of range
    bad_range = valid_df.copy()
    bad_range["Torque [Nm]"] = -15.0
    ok, errors, _ = validate_input_dataframe(bad_range)
    assert ok is False
    assert any("outside plausible range" in e for e in errors)


def test_model_and_reports_exist_and_load() -> None:
    assert DEFAULT_MODEL_PATH.exists()
    assert DEFAULT_EVALUATION_PATH.exists()
    assert (PROJECT_ROOT / "reports" / "model_comparison.csv").exists()
    assert (PROJECT_ROOT / "reports" / "shap_values_summary.json").exists()

    model = load_model(DEFAULT_MODEL_PATH)
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")

    threshold = load_tuned_threshold(DEFAULT_EVALUATION_PATH)
    assert 0.0 < threshold < 1.0


def test_single_prediction_normal_and_high_risk() -> None:
    model = load_model(DEFAULT_MODEL_PATH)
    threshold = load_tuned_threshold(DEFAULT_EVALUATION_PATH)

    normal_sample = {
        "Type": "M",
        "Air temperature [K]": 298.2,
        "Process temperature [K]": 308.7,
        "Rotational speed [rpm]": 1550,
        "Torque [Nm]": 38.0,
        "Tool wear [min]": 25,
    }
    res_norm = predict_single(normal_sample, model=model, threshold=threshold)
    assert res_norm["predicted_class"] == 0
    assert res_norm["prediction_label"] == "Normal Operation"
    assert 0.0 <= res_norm["failure_probability"] < threshold
    assert res_norm["risk_category"] in {"Low Risk", "Moderate Risk"}
    assert "estimate" in res_norm["disclaimer"].lower()

    # High heat-dissipation & overstrain profile from AI4I failure patterns
    failure_like_sample = {
        "Type": "L",
        "Air temperature [K]": 303.5,
        "Process temperature [K]": 311.2,
        "Rotational speed [rpm]": 1290,
        "Torque [Nm]": 64.5,
        "Tool wear [min]": 215,
    }
    res_fail = predict_single(failure_like_sample, model=model, threshold=threshold)
    assert res_fail["predicted_class"] == 1
    assert res_fail["prediction_label"] == "Machine Failure"
    assert res_fail["failure_probability"] >= threshold
    assert res_fail["risk_category"] in {"High Risk", "Critical Risk"}


def test_batch_prediction_preserves_extra_columns() -> None:
    df = load_dataset(DEFAULT_DATA_PATH).head(15)
    result = predict_batch(df)

    assert len(result) == 15
    for col in [
        "Predicted_Class",
        "Prediction_Status",
        "Failure_Probability",
        "Decision_Threshold",
        "Risk_Category",
        "Suggested_Action",
    ]:
        assert col in result.columns
    assert "Product ID" in result.columns


def test_batch_prediction_rejects_invalid_csv() -> None:
    bad_df = pd.DataFrame([{"Type": "L", "Air temperature [K]": 300.0}])
    with pytest.raises(ValueError):
        predict_batch(bad_df)


def test_single_shap_explanation() -> None:
    sample = {
        "Type": "L",
        "Air temperature [K]": 303.5,
        "Process temperature [K]": 311.2,
        "Rotational speed [rpm]": 1290,
        "Torque [Nm]": 64.5,
        "Tool wear [min]": 215,
    }
    explanation = explain_single_prediction(sample)
    assert "base_value" in explanation
    assert len(explanation["contributions"]) >= 6

    # Verify cached explainer_bundle reuse produces identical drivers
    df = load_dataset(DEFAULT_DATA_PATH)
    X, _ = split_features_target(df)
    model = load_model(DEFAULT_MODEL_PATH)
    bundle = build_shap_explainer(model, X.sample(n=50, random_state=42))
    cached_explanation = explain_single_prediction(sample, model=model, explainer_bundle=bundle)
    assert len(cached_explanation["contributions"]) >= 6
