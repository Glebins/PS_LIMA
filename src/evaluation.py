"""Local explanation evaluation metrics for PS-LIME concept rules."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.concept_scoring import ScoredConcept
from src.lattice import ConceptLattice
from src.perturbation import LocalNeighborhood


def predict_with_explanation(
    selected_concepts: list[ScoredConcept],
    neighborhood: LocalNeighborhood,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict local labels via disjunctive cover over selected class-c concepts."""
    n_samples = len(neighborhood.samples)
    target_class = neighborhood.target_class
    covered_mask = np.zeros(n_samples, dtype=bool)

    for sc in selected_concepts:
        if sc.concept.neighbor_indices.size > 0:
            covered_mask[sc.concept.neighbor_indices] = True

    predictions = np.where(covered_mask, target_class, 1 - target_class)
    return predictions.astype(int), covered_mask


def compute_explanation_metrics(
    selected_concepts: list[ScoredConcept],
    neighborhood: LocalNeighborhood,
    lattice: ConceptLattice,
    fragment_lattice: ConceptLattice,
) -> dict[str, Any]:
    """Compute local fidelity, weighted fidelity, coverage, and compactness metrics."""
    y_expl, covered_mask = predict_with_explanation(selected_concepts, neighborhood)
    y_bb = neighborhood.pseudo_labels
    weights = neighborhood.weights
    target_class = neighborhood.target_class

    agreement = (y_expl == y_bb).astype(float)
    local_fidelity = float(np.mean(agreement))
    weight_sum = float(np.sum(weights))
    weighted_fidelity = (
        float(np.sum(weights * agreement) / weight_sum)
        if weight_sum > 0
        else local_fidelity
    )

    coverage = float(np.mean(covered_mask))
    target_mask = y_bb == target_class
    target_class_coverage = (
        float(np.sum(covered_mask & target_mask) / np.sum(target_mask))
        if np.any(target_mask)
        else 0.0
    )
    covered_fidelity = (
        float(np.mean(agreement[covered_mask])) if np.any(covered_mask) else 0.0
    )

    used_features: set[str] = set()
    ps = lattice.pattern_structure
    for sc in selected_concepts:
        intervals = ps.to_physical_intervals(sc.concept.description, only_active=True)
        used_features.update(intervals.keys())

    avg_intent_size = (
        float(np.mean([sc.n_active_features for sc in selected_concepts]))
        if selected_concepts
        else 0.0
    )
    mean_selected_purity = (
        float(np.mean([sc.purity for sc in selected_concepts]))
        if selected_concepts
        else 0.0
    )
    mean_kuznetsov_stability = (
        float(np.mean([sc.kuznetsov_stability for sc in selected_concepts]))
        if selected_concepts
        else 0.0
    )
    mean_stability_score = (
        float(np.mean([sc.stability_score for sc in selected_concepts]))
        if selected_concepts
        else 0.0
    )
    covers_instance = any(sc.covers_instance for sc in selected_concepts)

    return {
        "local_fidelity": local_fidelity,
        "weighted_fidelity": weighted_fidelity,
        "covered_fidelity": covered_fidelity,
        "coverage": coverage,
        "target_class_coverage": target_class_coverage,
        "mean_selected_purity": mean_selected_purity,
        "mean_kuznetsov_stability": mean_kuznetsov_stability,
        "mean_stability_score": mean_stability_score,
        "covers_explained_instance": bool(covers_instance),
        "n_selected_concepts": int(len(selected_concepts)),
        "avg_intent_size": avg_intent_size,
        "n_features_used": int(len(used_features)),
        "used_features": sorted(used_features),
        "lattice_total_concepts": int(len(lattice.concepts)),
        "fragment_nodes": int(len(fragment_lattice.concepts)),
        "target_class_nbr_rate": float(np.mean(target_mask)),
    }


def summarize_explanations_table(
    explanations: list[Any],
) -> pd.DataFrame:
    """Create a summary DataFrame of explanation quality metrics across test instances."""
    rows: list[dict[str, Any]] = []
    for exp in explanations:
        m = exp.metrics
        rows.append(
            {
                "sample_id": exp.sample_id,
                "type": exp.instance["type"],
                "regime": exp.regime,
                "true_quality": exp.true_quality,
                "y_true": exp.true_label,
                "f_x": exp.blackbox_pred,
                "p_x": exp.blackbox_prob,
                "selection_mode": exp.selection_mode,
                "covers_x": m["covers_explained_instance"],
                "local_fidelity": m["local_fidelity"],
                "weighted_fidelity": m["weighted_fidelity"],
                "covered_fidelity": m["covered_fidelity"],
                "coverage": m["coverage"],
                "target_coverage": m["target_class_coverage"],
                "n_concepts": m["n_selected_concepts"],
                "avg_intent_size": m["avg_intent_size"],
                "mean_purity": m["mean_selected_purity"],
                "mean_kuznetsov_stability": m["mean_kuznetsov_stability"],
                "mean_stability_score": m["mean_stability_score"],
                "lattice_concepts": m["lattice_total_concepts"],
                "fragment_nodes": m["fragment_nodes"],
            }
        )
    return pd.DataFrame(rows)
