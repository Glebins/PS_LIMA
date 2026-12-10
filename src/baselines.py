"""Baseline local explanation methods (Tabular LIME and Local Decision Tree) for comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeClassifier

from src.data import DatasetSplit, NUMERICAL_FEATURES
from src.perturbation import LocalNeighborhood


@dataclass
class TabularLimeExplanation:
    """Classical LIME sparse weighted Ridge explanation on standardized features."""

    selected_features: list[str]
    feature_weights: dict[str, float]
    intercept: float
    surrogate_pred_x: int
    surrogate_prob_x: float
    agrees_at_x: bool
    local_fidelity: float
    weighted_fidelity: float
    weighted_r2: float
    n_features_used: int


@dataclass
class LocalTreeExplanation:
    """Weighted local Decision Tree surrogate explanation."""

    surrogate_pred_x: int
    agrees_at_x: bool
    local_fidelity: float
    weighted_fidelity: float
    tree_depth: int
    n_leaves: int
    n_features_used: int
    used_features: list[str]
    decision_path_rules: list[str]


def explain_with_tabular_lime(
    neighborhood: LocalNeighborhood,
    split: DatasetSplit,
    num_features: int = 4,
    alpha: float = 1.0,
) -> TabularLimeExplanation:
    """Fit a classical sparse weighted Ridge surrogate (Ribeiro et al. LIME) on N(x)."""
    X_nbr_scaled = split.scaler.transform(neighborhood.samples[NUMERICAL_FEATURES])
    x_df = pd.DataFrame([neighborhood.instance[NUMERICAL_FEATURES].to_dict()])
    x_scaled = split.scaler.transform(x_df)[0]

    y_probs = neighborhood.pseudo_probs
    y_labels = neighborhood.pseudo_labels
    weights = neighborhood.weights

    # Step 1: Fit full Ridge surrogate to rank top-k features by weighted coefficient magnitude.
    full_ridge = Ridge(alpha=alpha, random_state=42)
    full_ridge.fit(X_nbr_scaled, y_probs, sample_weight=weights)
    top_idx = np.argsort(np.abs(full_ridge.coef_))[::-1][:num_features]
    top_idx = np.sort(top_idx)

    selected_features = [NUMERICAL_FEATURES[int(i)] for i in top_idx]
    X_sub = X_nbr_scaled[:, top_idx]
    x_sub = x_scaled[top_idx].reshape(1, -1)

    # Step 2: Refit sparse Ridge surrogate on only the top-k features.
    sparse_ridge = Ridge(alpha=alpha, random_state=42)
    sparse_ridge.fit(X_sub, y_probs, sample_weight=weights)

    pred_probs = sparse_ridge.predict(X_sub)
    pred_labels = (pred_probs >= 0.5).astype(int)
    agreement = (pred_labels == y_labels).astype(float)

    local_fidelity = float(np.mean(agreement))
    weight_sum = float(np.sum(weights))
    weighted_fidelity = (
        float(np.sum(weights * agreement) / weight_sum)
        if weight_sum > 0
        else local_fidelity
    )
    weighted_r2 = (
        float(r2_score(y_probs, pred_probs, sample_weight=weights))
        if float(np.std(y_probs)) > 1e-12
        else 1.0
    )

    prob_x = float(sparse_ridge.predict(x_sub)[0])
    pred_x = int(prob_x >= 0.5)
    weight_map = {
        feat: float(coef)
        for feat, coef in sorted(
            zip(selected_features, sparse_ridge.coef_),
            key=lambda pair: abs(pair[1]),
            reverse=True,
        )
    }

    return TabularLimeExplanation(
        selected_features=selected_features,
        feature_weights=weight_map,
        intercept=float(sparse_ridge.intercept_),
        surrogate_pred_x=pred_x,
        surrogate_prob_x=prob_x,
        agrees_at_x=(pred_x == neighborhood.target_class),
        local_fidelity=local_fidelity,
        weighted_fidelity=weighted_fidelity,
        weighted_r2=weighted_r2,
        n_features_used=len(selected_features),
    )


def _extract_tree_path_rules(
    tree_model: DecisionTreeClassifier,
    x_row: np.ndarray,
    feature_names: list[str],
) -> tuple[list[str], list[str]]:
    """Extract the readable decision rules along the path taken by instance x."""
    tree = tree_model.tree_
    node_indicator = tree_model.decision_path(x_row.reshape(1, -1))
    node_ids = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    rules: list[str] = []
    used_on_path: list[str] = []
    for node_id in node_ids[:-1]:
        feat_idx = int(tree.feature[node_id])
        threshold = float(tree.threshold[node_id])
        feat_name = feature_names[feat_idx]
        if feat_name not in used_on_path:
            used_on_path.append(feat_name)
        if float(x_row[feat_idx]) <= threshold:
            rules.append(f"{feat_name} <= {threshold:.3f}")
        else:
            rules.append(f"{feat_name} > {threshold:.3f}")

    if not rules:
        rules.append("constant root prediction")
    return rules, used_on_path


def explain_with_local_tree(
    neighborhood: LocalNeighborhood,
    max_depth: int = 3,
    min_samples_leaf: int = 15,
    random_state: int = 42,
) -> LocalTreeExplanation:
    """Fit a weighted local Decision Tree surrogate on raw neighborhood samples."""
    X_nbr = neighborhood.samples[NUMERICAL_FEATURES].to_numpy(dtype=float)
    y_labels = neighborhood.pseudo_labels
    weights = neighborhood.weights
    x_row = neighborhood.instance[NUMERICAL_FEATURES].to_numpy(dtype=float)

    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    tree.fit(X_nbr, y_labels, sample_weight=weights)

    pred_labels = tree.predict(X_nbr)
    agreement = (pred_labels == y_labels).astype(float)
    local_fidelity = float(np.mean(agreement))
    weight_sum = float(np.sum(weights))
    weighted_fidelity = (
        float(np.sum(weights * agreement) / weight_sum)
        if weight_sum > 0
        else local_fidelity
    )

    pred_x = int(tree.predict(x_row.reshape(1, -1))[0])
    rules, _ = _extract_tree_path_rules(tree, x_row, NUMERICAL_FEATURES)
    used_idx = sorted(
        {int(fid) for fid in tree.tree_.feature if fid >= 0}
    )
    used_features = [NUMERICAL_FEATURES[i] for i in used_idx]

    return LocalTreeExplanation(
        surrogate_pred_x=pred_x,
        agrees_at_x=(pred_x == neighborhood.target_class),
        local_fidelity=local_fidelity,
        weighted_fidelity=weighted_fidelity,
        tree_depth=int(tree.get_depth()),
        n_leaves=int(tree.get_n_leaves()),
        n_features_used=len(used_features),
        used_features=used_features,
        decision_path_rules=rules,
    )


def format_baseline_comparison_row(
    sample_id: Any,
    regime: str,
    ps_metrics: dict[str, Any],
    ps_agrees_x: bool,
    lime_exp: TabularLimeExplanation,
    tree_exp: LocalTreeExplanation,
    ps_alpha_metrics: dict[str, Any] | None = None,
    ps_alpha_agrees_x: bool | None = None,
) -> dict[str, Any]:
    """Assemble one summary comparison row across PS-LIME, Tabular LIME, and Local Tree."""
    row = {
        "sample_id": sample_id,
        "regime": regime,
        "ps_fidelity": ps_metrics["local_fidelity"],
        "ps_weighted_fidelity": ps_metrics["weighted_fidelity"],
        "ps_features": ps_metrics["n_features_used"],
        "ps_n_concepts": ps_metrics["n_selected_concepts"],
        "ps_covers_x": ps_agrees_x,
        "lime_fidelity": lime_exp.local_fidelity,
        "lime_weighted_fidelity": lime_exp.weighted_fidelity,
        "lime_features": lime_exp.n_features_used,
        "lime_r2": lime_exp.weighted_r2,
        "lime_agrees_x": lime_exp.agrees_at_x,
        "tree_fidelity": tree_exp.local_fidelity,
        "tree_weighted_fidelity": tree_exp.weighted_fidelity,
        "tree_features": tree_exp.n_features_used,
        "tree_leaves": tree_exp.n_leaves,
        "tree_agrees_x": tree_exp.agrees_at_x,
    }
    if ps_alpha_metrics is not None:
        row["ps_alpha80_fidelity"] = ps_alpha_metrics["local_fidelity"]
        row["ps_alpha80_weighted_fidelity"] = ps_alpha_metrics["weighted_fidelity"]
        row["ps_alpha80_n_concepts"] = ps_alpha_metrics["n_selected_concepts"]
        row["ps_alpha80_covers_x"] = bool(ps_alpha_agrees_x)
    return row
