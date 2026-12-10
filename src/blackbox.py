"""Black-box classifier training, evaluation, and test instance selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def build_blackbox_pipeline(
    random_state: int = 42,
    n_estimators: int = 300,
    min_samples_leaf: int = 2,
) -> Pipeline:
    """Create a preprocessing and Random Forest classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_blackbox_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    n_estimators: int = 300,
    min_samples_leaf: int = 2,
) -> Pipeline:
    """Fit the black-box Random Forest pipeline on the training set."""
    model = build_blackbox_pipeline(
        random_state=random_state,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_blackbox_classifier(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix counts on the test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "test_size": int(len(y_test)),
    }


def get_global_feature_importances(model: Pipeline) -> pd.Series:
    """Return global Random Forest feature importances indexed by feature name."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())
    importances = pd.Series(classifier.feature_importances_, index=feature_names)
    return importances.sort_values(ascending=False)


def _pick_closest_candidate(
    candidates: pd.DataFrame,
    target_prob: float,
    used_indices: set[Any],
) -> Any | None:
    """Return the unused index from candidates whose predicted probability is closest to target_prob."""
    available = candidates.loc[~candidates.index.isin(used_indices)]
    if available.empty:
        return None
    distances = (available["prob_pos"] - target_prob).abs()
    return distances.idxmin()


def select_test_instances(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    quality_test: pd.Series | None = None,
    n_instances: int = 8,
) -> pd.DataFrame:
    """Select diverse test instances covering confident, borderline, and misclassified cases."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    pool = pd.DataFrame(
        {
            "sample_id": X_test.index,
            "type": X_test["type"].values,
            "y_true": y_test.values,
            "y_pred": preds,
            "prob_pos": probs,
        },
        index=X_test.index,
    )
    if quality_test is not None:
        pool["quality"] = quality_test.loc[X_test.index].values

    selection_specs = [
        ("confident_pos_white", (pool["type"] == "white") & (pool["y_true"] == 1) & (pool["y_pred"] == 1), 0.92),
        ("confident_pos_red", (pool["type"] == "red") & (pool["y_true"] == 1) & (pool["y_pred"] == 1), 0.92),
        ("confident_neg_white", (pool["type"] == "white") & (pool["y_true"] == 0) & (pool["y_pred"] == 0), 0.08),
        ("confident_neg_red", (pool["type"] == "red") & (pool["y_true"] == 0) & (pool["y_pred"] == 0), 0.08),
        ("borderline_white", (pool["type"] == "white"), 0.50),
        ("borderline_red", (pool["type"] == "red"), 0.50),
        ("misclassified_fp", (pool["y_pred"] == 1) & (pool["y_true"] == 0), 0.68),
        ("misclassified_fn", (pool["y_pred"] == 0) & (pool["y_true"] == 1), 0.32),
    ]

    selected_rows: list[dict[str, Any]] = []
    used_indices: set[Any] = set()
    for regime, mask, target_prob in selection_specs:
        if len(selected_rows) >= n_instances:
            break
        subset = pool.loc[mask]
        chosen_idx = _pick_closest_candidate(subset, target_prob, used_indices)
        if chosen_idx is None:
            chosen_idx = _pick_closest_candidate(pool, target_prob, used_indices)
        if chosen_idx is None:
            continue
        used_indices.add(chosen_idx)
        row = pool.loc[chosen_idx].to_dict()
        row["regime"] = regime
        selected_rows.append(row)

    result = pd.DataFrame(selected_rows).set_index("sample_id")
    result["prob_pos"] = result["prob_pos"].astype(float)
    result["y_true"] = result["y_true"].astype(int)
    result["y_pred"] = result["y_pred"].astype(int)
    if "quality" in result.columns:
        result["quality"] = result["quality"].astype(int)
    return result


def save_blackbox_artifacts(
    model: Pipeline,
    metrics: dict[str, Any],
    selected_instances: pd.DataFrame,
    output_dir: Path | str,
) -> None:
    """Persist the trained black-box model, evaluation metrics, and selected instances."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path / "blackbox_rf.joblib")
    with open(out_path / "blackbox_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    selected_instances.to_csv(out_path / "selected_instances.csv", index=True)
