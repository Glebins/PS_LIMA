"""Concept quality metrics and ranking for local pattern concepts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.lattice import Concept, ConceptLattice
from src.pattern_structure import IntervalPatternStructure
from src.perturbation import LocalNeighborhood


@dataclass
class ScoredConcept:
    """Concept annotated with support, purity, single-concept fidelity, and stability scores."""

    concept: Concept
    target_class: int
    support: int
    support_ratio: float
    weighted_support: float
    purity: float
    weighted_purity: float
    single_fidelity: float
    weighted_fidelity: float
    kuznetsov_stability: float
    margin_confidence: float
    stability_score: float
    covers_instance: bool
    n_active_features: int
    is_pure: bool
    score: float


def compute_kuznetsov_intensional_stability(
    object_bins: np.ndarray,
    extent_indices: np.ndarray,
    subsample_masks: np.ndarray,
) -> float:
    """Estimate Kuznetsov intensional stability over random subsets S <= A."""
    if extent_indices.size <= 1:
        return 1.0 if extent_indices.size == 1 else 0.0

    ext_bins = object_bins[extent_indices]
    desc_lows = ext_bins.min(axis=0)
    desc_highs = ext_bins.max(axis=0)

    # Slice pre-sampled (n_subsamples, n_objects) mask to the concept's extent.
    sub_mask = subsample_masks[:, extent_indices]
    non_empty = sub_mask.any(axis=1)
    if not np.any(non_empty):
        return 0.0
    sub_mask = sub_mask[non_empty]

    preserved = np.ones(len(sub_mask), dtype=bool)
    for feat_idx in range(ext_bins.shape[1]):
        hit_low = ext_bins[:, feat_idx] == desc_lows[feat_idx]
        hit_high = ext_bins[:, feat_idx] == desc_highs[feat_idx]
        preserved &= np.any(sub_mask & hit_low[None, :], axis=1)
        preserved &= np.any(sub_mask & hit_high[None, :], axis=1)
        if not np.any(preserved):
            return 0.0

    return float(np.mean(preserved))


def score_concept(
    concept: Concept,
    neighborhood: LocalNeighborhood,
    target_class: int | None = None,
    pattern_structure: IntervalPatternStructure | None = None,
    subsample_masks: np.ndarray | None = None,
) -> ScoredConcept:
    """Compute support, purity, single-concept weighted fidelity, and stability metrics."""
    resolved_class = (
        neighborhood.target_class if target_class is None else int(target_class)
    )
    nbr_idx = concept.neighbor_indices
    n_total = len(neighborhood.samples)
    total_weight = float(np.sum(neighborhood.weights))

    if len(nbr_idx) == 0:
        return ScoredConcept(
            concept=concept,
            target_class=resolved_class,
            support=0,
            support_ratio=0.0,
            weighted_support=0.0,
            purity=0.0,
            weighted_purity=0.0,
            single_fidelity=0.0,
            weighted_fidelity=0.0,
            kuznetsov_stability=0.0,
            margin_confidence=0.0,
            stability_score=0.0,
            covers_instance=concept.covers_instance,
            n_active_features=concept.n_active_features,
            is_pure=False,
            score=-1.0,
        )

    nbr_labels = neighborhood.pseudo_labels[nbr_idx]
    nbr_weights = neighborhood.weights[nbr_idx]
    matches = (nbr_labels == resolved_class).astype(float)

    support = int(len(nbr_idx))
    support_ratio = float(support / max(1, n_total))
    concept_weight_sum = float(np.sum(nbr_weights))
    weighted_support = (
        float(concept_weight_sum / total_weight) if total_weight > 0 else 0.0
    )

    purity = float(np.mean(matches))
    weighted_purity = (
        float(np.sum(nbr_weights * matches) / concept_weight_sum)
        if concept_weight_sum > 0
        else purity
    )
    is_pure = purity >= 1.0 - 1e-12

    # Single-concept classifier fidelity: predict resolved_class inside extent, else opposite.
    covered_mask = np.zeros(n_total, dtype=bool)
    covered_mask[nbr_idx] = True
    single_preds = np.where(covered_mask, resolved_class, 1 - resolved_class)
    agreement = (single_preds == neighborhood.pseudo_labels).astype(float)
    single_fidelity = float(np.mean(agreement))
    weighted_fidelity = (
        float(np.sum(neighborhood.weights * agreement) / total_weight)
        if total_weight > 0
        else single_fidelity
    )

    # Margin-to-boundary confidence in [0, 1] inside the concept's covered neighborhood.
    nbr_margins = 2.0 * np.abs(neighborhood.pseudo_probs[nbr_idx] - 0.5)
    margin_confidence = (
        float(np.sum(nbr_weights * nbr_margins) / concept_weight_sum)
        if concept_weight_sum > 0
        else float(np.mean(nbr_margins))
    )

    if pattern_structure is not None and subsample_masks is not None:
        kuznetsov_stability = compute_kuznetsov_intensional_stability(
            object_bins=pattern_structure.object_bins,
            extent_indices=concept.extent_indices,
            subsample_masks=subsample_masks,
        )
    else:
        kuznetsov_stability = 1.0 - float(np.exp(-0.25 * support))

    stability_score = 0.5 * kuznetsov_stability + 0.5 * margin_confidence

    instance_bonus = 0.15 if concept.covers_instance else 0.0
    complexity_penalty = 0.02 * concept.n_active_features
    score = (
        weighted_purity * float(np.sqrt(max(0.0, weighted_support)))
        + instance_bonus
        - complexity_penalty
    )

    return ScoredConcept(
        concept=concept,
        target_class=resolved_class,
        support=support,
        support_ratio=support_ratio,
        weighted_support=weighted_support,
        purity=purity,
        weighted_purity=weighted_purity,
        single_fidelity=single_fidelity,
        weighted_fidelity=weighted_fidelity,
        kuznetsov_stability=kuznetsov_stability,
        margin_confidence=margin_confidence,
        stability_score=float(stability_score),
        covers_instance=concept.covers_instance,
        n_active_features=concept.n_active_features,
        is_pure=is_pure,
        score=float(score),
    )


def score_lattice_concepts(
    lattice: ConceptLattice,
    neighborhood: LocalNeighborhood,
    target_class: int | None = None,
    n_stability_subsamples: int = 80,
    random_state: int = 42,
) -> list[ScoredConcept]:
    """Score every concept in a local concept lattice against neighborhood pseudo-labels."""
    ps = lattice.pattern_structure
    rng = np.random.default_rng(random_state)
    subsample_masks = rng.random((n_stability_subsamples, len(ps.object_bins))) < 0.5

    return [
        score_concept(
            concept=concept,
            neighborhood=neighborhood,
            target_class=target_class,
            pattern_structure=ps,
            subsample_masks=subsample_masks,
        )
        for concept in lattice.concepts
    ]


def concept_scores_to_dataframe(
    scored_concepts: list[ScoredConcept],
) -> pd.DataFrame:
    """Convert scored concepts into a tidy DataFrame for inspection."""
    rows = [
        {
            "concept_id": sc.concept.concept_id,
            "support": sc.support,
            "support_ratio": sc.support_ratio,
            "weighted_support": sc.weighted_support,
            "purity": sc.purity,
            "weighted_purity": sc.weighted_purity,
            "single_fidelity": sc.single_fidelity,
            "weighted_fidelity": sc.weighted_fidelity,
            "kuznetsov_stability": sc.kuznetsov_stability,
            "margin_confidence": sc.margin_confidence,
            "stability_score": sc.stability_score,
            "covers_instance": sc.covers_instance,
            "n_active_features": sc.n_active_features,
            "is_pure": sc.is_pure,
            "score": sc.score,
            "rule": " AND ".join(sc.concept.readable_clauses),
        }
        for sc in scored_concepts
    ]
    return pd.DataFrame(rows)
