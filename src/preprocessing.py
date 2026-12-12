"""Data loading, validation, leakage prevention, and preprocessing pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "Machine failure"
FAILURE_MODE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLS = ["UDI", "UID", "Product ID"]
# Drop IDs and post-hoc failure modes (TWF..RNF) so the model cannot cheat from target leakage.
LEAKAGE_AND_ID_COLS = ID_COLS + [TARGET_COL] + FAILURE_MODE_COLS

CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
ALLOWED_MACHINE_TYPES = ["L", "M", "H"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"

FEATURE_VALIDATION_BOUNDS = {
    "Air temperature [K]": (200.0, 450.0),
    "Process temperature [K]": (200.0, 500.0),
    "Rotational speed [rpm]": (0.0, 10000.0),
    "Torque [Nm]": (0.0, 500.0),
    "Tool wear [min]": (0.0, 1000.0),
}


def load_dataset(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the AI4I 2020 dataset from CSV and drop exact duplicate rows if any."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")

    # Drop exact duplicate rows if present while keeping original index clean.
    if df.duplicated().any():
        df = df.drop_duplicates().reset_index(drop=True)

    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features and target while strictly excluding IDs and leakage columns."""
    if TARGET_COL not in df.columns:
        raise ValueError(f"Required target column '{TARGET_COL}' not found in dataset.")

    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required input feature columns: {missing_features}")

    # Explicitly drop ID and failure-mode columns before selecting model features.
    cols_to_drop = [col for col in LEAKAGE_AND_ID_COLS if col in df.columns]
    cleaned_df = df.drop(columns=cols_to_drop)

    X = cleaned_df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def create_data_splits(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    val_size_of_trainval: float = 0.25,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create stratified train / validation / test splits (default 60% / 20% / 20%).

    Stratification preserves the rare failure class ratio across all splits.
    Splitting happens prior to any preprocessing fitting or SMOTE resampling.
    """
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size_of_trainval,
        stratify=y_train_val,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> ColumnTransformer:
    """Create a reusable ColumnTransformer for numerical scaling and categorical encoding.

    Numeric columns are median-imputed and standardized (helps linear models like
    Logistic Regression and keeps scales uniform). Machine 'Type' uses fixed categories
    ['L', 'M', 'H'] so training and Streamlit inference always share the exact same columns.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[ALLOWED_MACHINE_TYPES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def validate_input_dataframe(df: pd.DataFrame) -> Tuple[bool, list[str], pd.DataFrame]:
    """Validate single or batch prediction input DataFrames.

    Returns (is_valid, error_messages, prepared_features_df).
    """
    errors: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame):
        return False, ["Input must be a valid pandas DataFrame."], pd.DataFrame()

    if df.empty:
        return False, ["Input data contains zero rows."], pd.DataFrame()

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return False, errors, pd.DataFrame()

    cleaned = df[FEATURE_COLUMNS].copy()

    # Validate machine Type (check missing values before converting to uppercase text)
    missing_types = int(cleaned["Type"].isna().sum())
    if missing_types > 0:
        errors.append(f"Column 'Type' contains {missing_types} missing value(s).")
    else:
        cleaned["Type"] = cleaned["Type"].astype(str).str.strip().str.upper()
        invalid_types = sorted(set(cleaned["Type"]) - set(ALLOWED_MACHINE_TYPES))
        if invalid_types:
            errors.append(
                f"Invalid 'Type' values found: {invalid_types}. Allowed values are {ALLOWED_MACHINE_TYPES}."
            )

    # Validate numeric features
    for col in NUMERIC_FEATURES:
        coerced = pd.to_numeric(cleaned[col], errors="coerce")
        nan_count = int(coerced.isna().sum())
        if nan_count > 0:
            errors.append(f"Column '{col}' contains {nan_count} missing or non-numeric value(s).")
            continue

        if not np.isfinite(coerced.to_numpy()).all():
            errors.append(f"Column '{col}' contains infinite values.")
            continue

        low, high = FEATURE_VALIDATION_BOUNDS[col]
        out_of_bounds = int(((coerced < low) | (coerced > high)).sum())
        if out_of_bounds > 0:
            errors.append(
                f"Column '{col}' has {out_of_bounds} value(s) outside plausible range [{low}, {high}]."
            )

        cleaned[col] = coerced.astype(float)

    return len(errors) == 0, errors, cleaned
