"""Data loading, exploratory checks, preprocessing, and train/test splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "wine_quality.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CATEGORICAL_FEATURES: list[str] = ["type"]
NUMERICAL_FEATURES: list[str] = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
RAW_TARGET_COLUMN = "quality"
BINARY_TARGET_COLUMN = "target"


@dataclass
class DatasetSplit:
    """Container holding raw-space train/test splits and training statistics."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    quality_train: pd.Series
    quality_test: pd.Series
    feature_bounds: dict[str, tuple[float, float]]
    type_feature_stds: dict[str, dict[str, float]]
    global_feature_stds: dict[str, float]
    scaler: StandardScaler


def load_raw_wine_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw wine quality CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def compute_eda_summary(
    df: pd.DataFrame,
    quality_threshold: int = 6,
) -> dict[str, Any]:
    """Compute core exploratory data statistics on the raw dataset."""
    missing_per_col = {
        col: int(count) for col, count in df.isna().sum().items() if count > 0
    }
    df_no_na = df.dropna().reset_index(drop=True)
    exact_duplicates = int(df_no_na.duplicated().sum())
    feature_duplicates = int(df_no_na.duplicated(subset=FEATURE_COLUMNS).sum())
    so2_violations = int(
        (df_no_na["free sulfur dioxide"] > df_no_na["total sulfur dioxide"]).sum()
    )

    df_dedup = df_no_na.drop_duplicates().reset_index(drop=True)
    binary_target = (df_dedup[RAW_TARGET_COLUMN] >= quality_threshold).astype(int)

    return {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "rows_with_missing": int(df.isna().any(axis=1).sum()),
        "missing_per_column": missing_per_col,
        "rows_after_dropna": int(len(df_no_na)),
        "exact_duplicates": exact_duplicates,
        "feature_duplicates": feature_duplicates,
        "rows_after_dedup": int(len(df_dedup)),
        "free_gt_total_so2_violations": so2_violations,
        "type_counts_after_dedup": {
            str(k): int(v) for k, v in df_dedup["type"].value_counts().items()
        },
        "positive_rate_after_dedup": float(binary_target.mean()),
        "quality_distribution_after_dedup": {
            int(k): int(v)
            for k, v in df_dedup[RAW_TARGET_COLUMN].value_counts().sort_index().items()
        },
    }


def clean_wine_data(
    df: pd.DataFrame,
    quality_threshold: int = 6,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Drop missing values, optionally deduplicate rows, and binarize quality."""
    cleaned = df.dropna().copy()
    if drop_duplicates:
        cleaned = cleaned.drop_duplicates()

    cleaned = cleaned.reset_index(drop=True)
    cleaned[BINARY_TARGET_COLUMN] = (
        cleaned[RAW_TARGET_COLUMN] >= quality_threshold
    ).astype(int)
    return cleaned


def compute_training_statistics(
    X_train: pd.DataFrame,
) -> tuple[
    dict[str, tuple[float, float]],
    dict[str, dict[str, float]],
    dict[str, float],
    StandardScaler,
]:
    """Compute feature bounds, per-type standard deviations, and scaler on training data."""
    feature_bounds = {
        col: (float(X_train[col].min()), float(X_train[col].max()))
        for col in NUMERICAL_FEATURES
    }
    global_feature_stds = {
        col: float(X_train[col].std(ddof=0)) for col in NUMERICAL_FEATURES
    }
    type_feature_stds: dict[str, dict[str, float]] = {}
    for wine_type, group in X_train.groupby("type"):
        type_feature_stds[str(wine_type)] = {
            col: float(group[col].std(ddof=0)) for col in NUMERICAL_FEATURES
        }

    scaler = StandardScaler()
    scaler.fit(X_train[NUMERICAL_FEATURES])
    return feature_bounds, type_feature_stds, global_feature_stds, scaler


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplit:
    """Split cleaned wine dataset into stratified train and test sets."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[BINARY_TARGET_COLUMN].copy()
    quality = df[RAW_TARGET_COLUMN].copy()

    # Stratify jointly on binary target and wine type so red/white proportions match.
    stratify_key = df["type"].astype(str) + "_" + y.astype(str)
    X_train, X_test, y_train, y_test, q_train, q_test = train_test_split(
        X,
        y,
        quality,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_key,
    )

    feature_bounds, type_stds, global_stds, scaler = compute_training_statistics(
        X_train
    )
    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        quality_train=q_train,
        quality_test=q_test,
        feature_bounds=feature_bounds,
        type_feature_stds=type_stds,
        global_feature_stds=global_stds,
        scaler=scaler,
    )


def _assemble_split_frame(
    X: pd.DataFrame,
    y: pd.Series,
    quality: pd.Series,
) -> pd.DataFrame:
    """Combine features, quality score, and binary target into one DataFrame."""
    frame = X.copy()
    frame[RAW_TARGET_COLUMN] = quality
    frame[BINARY_TARGET_COLUMN] = y
    return frame


def save_processed_splits(
    split: DatasetSplit,
    eda_summary: dict[str, Any] | None = None,
    output_dir: Path | str = PROCESSED_DIR,
) -> None:
    """Save train/test splits and preprocessing metadata under data/processed."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df = _assemble_split_frame(split.X_train, split.y_train, split.quality_train)
    test_df = _assemble_split_frame(split.X_test, split.y_test, split.quality_test)

    train_df.to_csv(out_path / "train.csv", index=True, index_label="sample_id")
    test_df.to_csv(out_path / "test.csv", index=True, index_label="sample_id")

    metadata = {
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "feature_bounds": split.feature_bounds,
        "type_feature_stds": split.type_feature_stds,
        "global_feature_stds": split.global_feature_stds,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
    }
    if eda_summary is not None:
        metadata["eda_summary"] = eda_summary

    with open(out_path / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def load_processed_splits(processed_dir: Path | str = PROCESSED_DIR) -> DatasetSplit:
    """Load saved train/test CSV splits and recompute training statistics."""
    in_path = Path(processed_dir)
    train_df = pd.read_csv(in_path / "train.csv", index_col="sample_id")
    test_df = pd.read_csv(in_path / "test.csv", index_col="sample_id")

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_train = train_df[BINARY_TARGET_COLUMN].copy()
    y_test = test_df[BINARY_TARGET_COLUMN].copy()
    q_train = train_df[RAW_TARGET_COLUMN].copy()
    q_test = test_df[RAW_TARGET_COLUMN].copy()

    feature_bounds, type_stds, global_stds, scaler = compute_training_statistics(
        X_train
    )
    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        quality_train=q_train,
        quality_test=q_test,
        feature_bounds=feature_bounds,
        type_feature_stds=type_stds,
        global_feature_stds=global_stds,
        scaler=scaler,
    )
