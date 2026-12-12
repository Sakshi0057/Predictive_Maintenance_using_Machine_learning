"""Exploratory Data Analysis script for the AI4I 2020 Predictive Maintenance dataset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    FAILURE_MODE_COLS,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    TARGET_COL,
    load_dataset,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_summary.json"


def run_eda(data_path: str | Path = DEFAULT_DATA_PATH) -> dict:
    """Compute EDA statistics and generate visualization figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = load_dataset(data_path)

    # 1. Summary statistics
    class_counts = df[TARGET_COL].value_counts().to_dict()
    total_rows = int(len(df))
    failure_count = int(class_counts.get(1, 0))
    normal_count = int(class_counts.get(0, 0))
    failure_rate = float(failure_count / total_rows)

    type_summary = (
        df.groupby("Type")[TARGET_COL]
        .agg(total="count", failures="sum", failure_rate="mean")
        .reset_index()
        .to_dict(orient="records")
    )

    summary = {
        "total_records": total_rows,
        "total_columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "normal_count": normal_count,
        "failure_count": failure_count,
        "failure_rate": round(failure_rate, 6),
        "imbalance_ratio": round(normal_count / max(failure_count, 1), 2),
        "type_breakdown": type_summary,
        "failure_modes_counts": {col: int(df[col].sum()) for col in FAILURE_MODE_COLS},
        "numeric_summary": df[NUMERIC_FEATURES].describe().round(3).to_dict(),
        "mean_by_target": {
            "normal_0": df[df[TARGET_COL] == 0][NUMERIC_FEATURES].mean().round(3).to_dict(),
            "failure_1": df[df[TARGET_COL] == 1][NUMERIC_FEATURES].mean().round(3).to_dict(),
        },
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 2. Plot 1: Target distribution & failure rate by Machine Type
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    counts_df = df[TARGET_COL].value_counts().sort_index().reset_index()
    counts_df.columns = [TARGET_COL, "Count"]
    counts_df["Label"] = counts_df[TARGET_COL].map({0: "Normal (0)", 1: "Failure (1)"})
    sns.barplot(
        data=counts_df,
        x="Label",
        y="Count",
        hue="Label",
        palette=["#2E86AB", "#D64045"],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Target Class Distribution (Class Imbalance)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Number of Records")
    for idx, row in counts_df.iterrows():
        pct = 100.0 * row["Count"] / total_rows
        axes[0].text(idx, row["Count"] + 150, f"{row['Count']} ({pct:.2f}%)", ha="center", fontweight="bold")

    type_df = df.groupby("Type")[TARGET_COL].mean().mul(100).reindex(["L", "M", "H"]).reset_index()
    sns.barplot(
        data=type_df,
        x="Type",
        y=TARGET_COL,
        hue="Type",
        palette=["#4C72B0", "#55A868", "#8172B3"],
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Failure Rate (%) by Machine Quality Type")
    axes[1].set_xlabel("Machine Type (L=Low, M=Medium, H=High)")
    axes[1].set_ylabel("Failure Rate (%)")
    for idx, row in type_df.iterrows():
        axes[1].text(idx, row[TARGET_COL] + 0.08, f"{row[TARGET_COL]:.2f}%", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Plot 2: Feature distributions split by Machine failure
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    for i, col in enumerate(NUMERIC_FEATURES):
        sns.histplot(
            data=df,
            x=col,
            hue=TARGET_COL,
            stat="density",
            common_norm=False,
            bins=30,
            palette={0: "#2E86AB", 1: "#D64045"},
            alpha=0.55,
            ax=axes_flat[i],
        )
        axes_flat[i].set_title(f"{col} Distribution by Class")
        axes_flat[i].legend(title="Machine failure", labels=["Failure (1)", "Normal (0)"])

    # Hide 6th subplot or show Tool wear boxplot
    sns.boxplot(
        data=df,
        x=TARGET_COL,
        y="Tool wear [min]",
        hue=TARGET_COL,
        palette={0: "#2E86AB", 1: "#D64045"},
        legend=False,
        ax=axes_flat[5],
    )
    axes_flat[5].set_title("Tool Wear [min] by Failure Status")
    axes_flat[5].set_xticks([0, 1])
    axes_flat[5].set_xticklabels(["Normal (0)", "Failure (1)"])
    axes_flat[5].set_xlabel("")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Plot 3: Correlation heatmap (numeric features + target)
    corr_cols = NUMERIC_FEATURES + [TARGET_COL]
    corr_matrix = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap: Sensor Readings and Machine Failure")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Plot 4: Sensor relationships with machine failures
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    normal_df = df[df[TARGET_COL] == 0]
    fail_df = df[df[TARGET_COL] == 1]

    axes[0].scatter(
        normal_df["Rotational speed [rpm]"],
        normal_df["Torque [Nm]"],
        c="#2E86AB",
        alpha=0.25,
        s=15,
        label="Normal (0)",
    )
    axes[0].scatter(
        fail_df["Rotational speed [rpm]"],
        fail_df["Torque [Nm]"],
        c="#D64045",
        alpha=0.85,
        s=28,
        edgecolors="black",
        linewidths=0.3,
        label="Failure (1)",
    )
    axes[0].set_title("Torque vs. Rotational Speed by Machine Failure")
    axes[0].set_xlabel("Rotational speed [rpm]")
    axes[0].set_ylabel("Torque [Nm]")
    axes[0].legend()

    axes[1].scatter(
        normal_df["Air temperature [K]"],
        normal_df["Process temperature [K]"],
        c="#2E86AB",
        alpha=0.25,
        s=15,
        label="Normal (0)",
    )
    axes[1].scatter(
        fail_df["Air temperature [K]"],
        fail_df["Process temperature [K]"],
        c="#D64045",
        alpha=0.85,
        s=28,
        edgecolors="black",
        linewidths=0.3,
        label="Failure (1)",
    )
    axes[1].set_title("Process vs. Air Temperature by Machine Failure")
    axes[1].set_xlabel("Air temperature [K]")
    axes[1].set_ylabel("Process temperature [K]")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_sensor_relationships.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
