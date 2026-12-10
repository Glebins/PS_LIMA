"""Comparative experiments for the PS-LIME Good Solution milestone."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.baselines import (
    explain_with_local_tree,
    explain_with_tabular_lime,
    format_baseline_comparison_row,
)
from src.data import DatasetSplit, NUMERICAL_FEATURES
from src.explanations import LocalExplanation, explain_instance
from src.perturbation import LocalNeighborhood, generate_local_neighborhood


def run_neighborhood_strategy_comparison(
    selected_df: pd.DataFrame,
    model: Pipeline,
    split: DatasetSplit,
    global_importances: pd.Series | None = None,
    strategies: tuple[str, ...] = (
        "gaussian_type",
        "gaussian_global",
        "local_quantile",
        "nn_interpolation",
    ),
    n_samples: int = 250,
    noise_scale: float = 0.50,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare local neighborhood generation strategies across all selected test instances."""
    rows: list[dict[str, Any]] = []
    for strategy in strategies:
        for sid, meta in selected_df.iterrows():
            exp = explain_instance(
                instance=split.X_test.loc[sid],
                model=model,
                split=split,
                sample_id=sid,
                regime=str(meta["regime"]),
                true_label=int(meta["y_true"]),
                true_quality=int(meta["quality"]),
                global_importances=global_importances,
                n_samples=n_samples,
                noise_scale=noise_scale,
                perturbation_strategy=strategy,
                random_state=random_state,
            )
            m = exp.metrics
            rows.append(
                {
                    "strategy": strategy,
                    "sample_id": sid,
                    "regime": str(meta["regime"]),
                    "type": str(meta["type"]),
                    "selection_mode": exp.selection_mode,
                    "covers_x": m["covers_explained_instance"],
                    "local_fidelity": m["local_fidelity"],
                    "weighted_fidelity": m["weighted_fidelity"],
                    "covered_fidelity": m["covered_fidelity"],
                    "coverage": m["coverage"],
                    "target_coverage": m["target_class_coverage"],
                    "mean_purity": m["mean_selected_purity"],
                    "mean_stability": m["mean_stability_score"],
                    "same_class_rate": m["target_class_nbr_rate"],
                    "so2_clamped": exp.neighborhood.so2_clamped_count,
                    "mean_weight": float(np.mean(exp.neighborhood.weights)),
                    "lattice_concepts": m["lattice_total_concepts"],
                }
            )
    return pd.DataFrame(rows)


def run_kernel_weighting_ablation(
    selected_df: pd.DataFrame,
    model: Pipeline,
    split: DatasetSplit,
    global_importances: pd.Series | None = None,
    n_samples: int = 250,
    noise_scale: float = 0.50,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare unweighted neighborhoods against narrow and default LIME proximity kernels."""
    n_num = len(NUMERICAL_FEATURES)
    configs: list[tuple[str, bool, float | None]] = [
        ("unweighted", False, None),
        ("sigma_default_0.75sqrt_d", True, 0.75 * float(np.sqrt(n_num))),
        ("sigma_tight_0.40sqrt_d", True, 0.40 * float(np.sqrt(n_num))),
    ]

    rows: list[dict[str, Any]] = []
    for label, use_weights, kernel_width in configs:
        for sid, meta in selected_df.iterrows():
            exp = explain_instance(
                instance=split.X_test.loc[sid],
                model=model,
                split=split,
                sample_id=sid,
                regime=str(meta["regime"]),
                true_label=int(meta["y_true"]),
                true_quality=int(meta["quality"]),
                global_importances=global_importances,
                n_samples=n_samples,
                noise_scale=noise_scale,
                kernel_width=kernel_width,
                use_weights=use_weights,
                random_state=random_state,
            )
            m = exp.metrics
            rows.append(
                {
                    "kernel_setting": label,
                    "sample_id": sid,
                    "regime": str(meta["regime"]),
                    "selection_mode": exp.selection_mode,
                    "covers_x": m["covers_explained_instance"],
                    "local_fidelity": m["local_fidelity"],
                    "weighted_fidelity": m["weighted_fidelity"],
                    "coverage": m["coverage"],
                    "mean_purity": m["mean_selected_purity"],
                    "mean_stability": m["mean_stability_score"],
                    "n_concepts": m["n_selected_concepts"],
                    "mean_weight": float(np.mean(exp.neighborhood.weights)),
                }
            )
    return pd.DataFrame(rows)


def run_pure_vs_alpha_weak_comparison(
    selected_df: pd.DataFrame,
    model: Pipeline,
    split: DatasetSplit,
    global_importances: pd.Series | None = None,
    alpha_values: tuple[float, ...] = (0.90, 0.80, 0.70),
    n_samples: int = 250,
    noise_scale: float = 0.50,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare strict pure concept selection against alpha-weak concept thresholds."""
    # Pre-generate one deterministic neighborhood per instance for fair comparison.
    neighborhoods: dict[Any, LocalNeighborhood] = {
        sid: generate_local_neighborhood(
            instance=split.X_test.loc[sid],
            model=model,
            split=split,
            n_samples=n_samples,
            noise_scale=noise_scale,
            random_state=random_state,
        )
        for sid in selected_df.index
    }

    settings: list[tuple[str, str, float]] = [("strict_pure", "strict_pure", 1.0)] + [
        (f"alpha_{alpha:.2f}", "alpha_weak", alpha) for alpha in alpha_values
    ]

    rows: list[dict[str, Any]] = []
    for setting_name, purity_mode, alpha in settings:
        for sid, meta in selected_df.iterrows():
            exp = explain_instance(
                instance=split.X_test.loc[sid],
                model=model,
                split=split,
                sample_id=sid,
                regime=str(meta["regime"]),
                true_label=int(meta["y_true"]),
                true_quality=int(meta["quality"]),
                global_importances=global_importances,
                alpha=alpha,
                purity_mode=purity_mode,
                random_state=random_state,
                neighborhood=neighborhoods[sid],
            )
            m = exp.metrics
            rows.append(
                {
                    "concept_regime": setting_name,
                    "alpha": alpha,
                    "sample_id": sid,
                    "regime": str(meta["regime"]),
                    "resolved_mode": exp.selection_mode,
                    "covers_x": m["covers_explained_instance"],
                    "local_fidelity": m["local_fidelity"],
                    "weighted_fidelity": m["weighted_fidelity"],
                    "covered_fidelity": m["covered_fidelity"],
                    "coverage": m["coverage"],
                    "target_coverage": m["target_class_coverage"],
                    "n_concepts": m["n_selected_concepts"],
                    "avg_intent_size": m["avg_intent_size"],
                    "mean_purity": m["mean_selected_purity"],
                    "mean_stability": m["mean_stability_score"],
                }
            )
    return pd.DataFrame(rows)


def run_baseline_comparison(
    explanations: list[LocalExplanation],
    split: DatasetSplit,
    model: Pipeline | None = None,
    global_importances: pd.Series | None = None,
    lime_num_features: int = 4,
    tree_max_depth: int = 3,
    tree_min_samples_leaf: int = 15,
) -> tuple[pd.DataFrame, dict[Any, dict[str, Any]]]:
    """Compare PS-LIME against Classical Tabular LIME and Local Decision Tree on identical neighborhoods."""
    rows: list[dict[str, Any]] = []
    details: dict[Any, dict[str, Any]] = {}

    for exp in explanations:
        ps_alpha_metrics = None
        ps_alpha_agrees_x = None
        if model is not None:
            exp_alpha = explain_instance(
                instance=exp.instance,
                model=model,
                split=split,
                sample_id=exp.sample_id,
                regime=exp.regime,
                true_label=exp.true_label,
                true_quality=exp.true_quality,
                global_importances=global_importances,
                alpha=0.80,
                purity_mode="alpha_weak",
                neighborhood=exp.neighborhood,
            )
            ps_alpha_metrics = exp_alpha.metrics
            ps_alpha_agrees_x = exp_alpha.metrics["covers_explained_instance"]

        lime_exp = explain_with_tabular_lime(
            neighborhood=exp.neighborhood,
            split=split,
            num_features=lime_num_features,
        )
        tree_exp = explain_with_local_tree(
            neighborhood=exp.neighborhood,
            max_depth=tree_max_depth,
            min_samples_leaf=tree_min_samples_leaf,
            random_state=42,
        )
        rows.append(
            format_baseline_comparison_row(
                sample_id=exp.sample_id,
                regime=exp.regime,
                ps_metrics=exp.metrics,
                ps_agrees_x=exp.metrics["covers_explained_instance"],
                lime_exp=lime_exp,
                tree_exp=tree_exp,
                ps_alpha_metrics=ps_alpha_metrics,
                ps_alpha_agrees_x=ps_alpha_agrees_x,
            )
        )
        details[exp.sample_id] = {
            "ps_lime": exp,
            "tabular_lime": lime_exp,
            "local_tree": tree_exp,
        }

    return pd.DataFrame(rows), details
