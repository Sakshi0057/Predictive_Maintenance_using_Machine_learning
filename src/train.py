"""Training, validation model comparison, threshold tuning, and final test evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.evaluate import (
    compute_classification_metrics,
    generate_shap_artifacts,
    get_positive_probabilities,
    plot_confusion_matrix_figure,
    plot_model_comparison,
    plot_roc_and_pr_curves,
    plot_threshold_tuning,
    tune_threshold_on_validation,
)
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    build_preprocessor,
    create_data_splits,
    load_dataset,
    split_features_target,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
EVALUATION_JSON_PATH = REPORTS_DIR / "evaluation_metrics.json"


def _make_pipeline(classifier: object, use_smote: bool = False, random_state: int = 42) -> object:
    """Wrap a fresh preprocessor and classifier (plus optional SMOTE inside fit-only pipeline)."""
    # ImbPipeline ensures SMOTE oversamples ONLY during .fit() and is skipped during .predict().
    if use_smote:
        return ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=random_state)),
                ("classifier", classifier),
            ]
        )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def build_candidate_pipelines(scale_pos_weight: float, random_state: int = 42) -> Dict[str, object]:
    """Create baseline, class-weighted, and SMOTE candidate classification pipelines."""
    xgb_common = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": random_state,
        "n_jobs": -1,
    }
    return {
        "Baseline (Dummy Most Frequent)": _make_pipeline(
            DummyClassifier(strategy="most_frequent")
        ),
        "Logistic Regression (Class-Weighted)": _make_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)
        ),
        "Logistic Regression (SMOTE)": _make_pipeline(
            LogisticRegression(max_iter=1000, random_state=random_state),
            use_smote=True,
            random_state=random_state,
        ),
        "Decision Tree (Class-Weighted)": _make_pipeline(
            DecisionTreeClassifier(
                class_weight="balanced", max_depth=10, min_samples_leaf=5, random_state=random_state
            )
        ),
        "Decision Tree (SMOTE)": _make_pipeline(
            DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=random_state),
            use_smote=True,
            random_state=random_state,
        ),
        "Random Forest (Class-Weighted)": _make_pipeline(
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=random_state, n_jobs=-1
            )
        ),
        "Random Forest (SMOTE)": _make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1),
            use_smote=True,
            random_state=random_state,
        ),
        "XGBoost (Class-Weighted)": _make_pipeline(
            XGBClassifier(scale_pos_weight=scale_pos_weight, **xgb_common)
        ),
        "XGBoost (SMOTE)": _make_pipeline(
            XGBClassifier(**xgb_common),
            use_smote=True,
            random_state=random_state,
        ),
    }


def run_training_pipeline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    random_state: int = 42,
) -> dict:
    """Train all candidate models, select and tune on validation, and evaluate once on test."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data and exclude leakage columns
    df = load_dataset(data_path)
    X, y = split_features_target(df)

    # 2. Stratified 60 / 20 / 20 split BEFORE preprocessing or SMOTE
    X_train, X_val, X_test, y_train, y_val, y_test = create_data_splits(
        X, y, test_size=0.20, val_size_of_trainval=0.25, random_state=random_state
    )

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    # 3. Fit all candidates strictly on X_train, y_train and evaluate on X_val, y_val
    candidates = build_candidate_pipelines(scale_pos_weight=scale_pos_weight, random_state=random_state)
    validation_records = []
    fitted_pipelines = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        val_pred = pipeline.predict(X_val)
        val_prob = get_positive_probabilities(pipeline, X_val)
        val_metrics = compute_classification_metrics(y_val, val_pred, val_prob)
        validation_records.append({"model_name": name, **val_metrics})

    comparison_df = pd.DataFrame(validation_records).sort_values(
        by=["pr_auc", "f1_score", "recall", "roc_auc"],
        ascending=False,
    ).reset_index(drop=True)
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
    plot_model_comparison(comparison_df)

    # 4. Select best model strictly from validation performance (excluding dummy baseline)
    non_baseline_df = comparison_df[~comparison_df["model_name"].str.startswith("Baseline")]
    best_model_name = str(non_baseline_df.iloc[0]["model_name"])
    best_pipeline = fitted_pipelines[best_model_name]

    # 5. Tune decision threshold strictly on validation probabilities
    val_probs_best = get_positive_probabilities(best_pipeline, X_val)
    if val_probs_best is not None:
        tuned_threshold, sweep_df = tune_threshold_on_validation(
            y_val, val_probs_best, min_precision=0.50
        )
        plot_threshold_tuning(sweep_df, tuned_threshold)
        val_pred_tuned = (val_probs_best >= tuned_threshold).astype(int)
        val_metrics_tuned = compute_classification_metrics(y_val, val_pred_tuned, val_probs_best)
    else:
        tuned_threshold = 0.50
        val_metrics_tuned = compute_classification_metrics(y_val, best_pipeline.predict(X_val), None)

    # 6. Evaluate selected model ONCE on the untouched held-out test set
    test_probs_best = get_positive_probabilities(best_pipeline, X_test)
    test_pred_default = best_pipeline.predict(X_test)
    test_metrics_default = compute_classification_metrics(y_test, test_pred_default, test_probs_best)

    if test_probs_best is not None:
        test_pred_tuned = (test_probs_best >= tuned_threshold).astype(int)
        test_metrics_tuned = compute_classification_metrics(y_test, test_pred_tuned, test_probs_best)
        plot_confusion_matrix_figure(y_test, test_pred_tuned, best_model_name, tuned_threshold)
        _, curve_data = plot_roc_and_pr_curves(y_test, test_probs_best, best_model_name, tuned_threshold)
        shap_summary = generate_shap_artifacts(
            best_pipeline, X_train, X_test, y_test, test_probs_best
        )
    else:
        test_metrics_tuned = test_metrics_default
        curve_data = {}
        shap_summary = {}

    # 7. Save the complete preprocessing-plus-model pipeline
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    evaluation_report = {
        "dataset_splits": {
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "validation_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "train_failures": int((y_train == 1).sum()),
            "validation_failures": int((y_val == 1).sum()),
            "test_failures": int((y_test == 1).sum()),
            "train_scale_pos_weight": round(scale_pos_weight, 4),
        },
        "input_features": FEATURE_COLUMNS,
        "selected_model": best_model_name,
        "selection_criterion": "Highest validation PR-AUC, breaking ties by F1-score and Failure Recall",
        "threshold_tuning": {
            "default_threshold": 0.50,
            "tuned_threshold": round(tuned_threshold, 2),
            "tuning_strategy": "Validation-only threshold sweep maximizing F2-score with precision >= 0.50",
            "validation_metrics_at_default": non_baseline_df.iloc[0].to_dict(),
            "validation_metrics_at_tuned_threshold": val_metrics_tuned,
        },
        "test_metrics_at_default_threshold": test_metrics_default,
        "test_metrics_at_tuned_threshold": test_metrics_tuned,
        "test_curves": curve_data,
        "shap_available": bool(shap_summary),
    }

    with open(EVALUATION_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_report, f, indent=2)

    return evaluation_report


if __name__ == "__main__":
    report = run_training_pipeline()
    print(f"Selected Model: {report['selected_model']}")
    print(f"Tuned Threshold: {report['threshold_tuning']['tuned_threshold']}")
    print("Test Metrics (Tuned Threshold):")
    print(json.dumps(report["test_metrics_at_tuned_threshold"], indent=2))
