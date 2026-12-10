"""End-to-end local explanation generation, concept selection, and lattice visualization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.concept_scoring import ScoredConcept, score_lattice_concepts
from src.data import DatasetSplit
from src.evaluation import compute_explanation_metrics
from src.lattice import (
    ConceptLattice,
    build_concept_lattice,
    extract_lattice_fragment,
    find_path_to_top,
)
from src.pattern_structure import IntervalPatternStructure, build_interval_pattern_structure
from src.perturbation import LocalNeighborhood, generate_local_neighborhood


@dataclass
class NeighborConceptInfo:
    """Summary of a direct upper (more general) or lower (more specific) lattice neighbor."""

    concept_id: int
    direction: str
    support: int
    purity: float
    weighted_purity: float
    covers_instance: bool
    readable_clauses: list[str]


@dataclass
class LocalExplanation:
    """Complete PS-LIME local explanation object for one test instance."""

    sample_id: Any
    regime: str
    instance: pd.Series
    true_label: int | None
    true_quality: int | None
    blackbox_pred: int
    blackbox_prob: float
    selection_mode: str
    neighborhood: LocalNeighborhood
    pattern_structure: IntervalPatternStructure
    lattice: ConceptLattice
    scored_concepts: list[ScoredConcept]
    selected_concepts: list[ScoredConcept]
    neighbors_by_selected: dict[int, list[NeighborConceptInfo]]
    fragment_lattice: ConceptLattice
    orig_to_frag_id: dict[int, int]
    metrics: dict[str, Any]


def _greedy_weighted_cover(
    candidates: list[ScoredConcept],
    neighborhood: LocalNeighborhood,
    max_concepts: int = 3,
    min_marginal_samples: int = 5,
) -> list[ScoredConcept]:
    """Select up to max_concepts non-redundant concepts via greedy weighted target coverage."""
    if not candidates:
        return []

    target_mask = neighborhood.pseudo_labels == neighborhood.target_class
    uncovered_target = target_mask.copy()
    weights = neighborhood.weights
    selected: list[ScoredConcept] = []
    remaining = list(candidates)

    for step in range(max_concepts):
        best_idx = -1
        best_gain = -1e9
        best_new_count = 0

        for idx, sc in enumerate(remaining):
            nbr_idx = sc.concept.neighbor_indices
            if len(nbr_idx) == 0:
                continue
            newly_covered_mask = np.zeros(len(target_mask), dtype=bool)
            newly_covered_mask[nbr_idx] = True
            newly_covered_target = newly_covered_mask & uncovered_target
            new_count = int(np.sum(newly_covered_target))
            new_weight = float(np.sum(weights[newly_covered_target]))

            if step == 0:
                gain = sc.score
            else:
                if new_count < min_marginal_samples:
                    continue
                gain = (
                    new_weight * sc.weighted_purity
                    + (0.05 if sc.covers_instance else 0.0)
                    - 0.01 * sc.n_active_features
                )

            if gain > best_gain:
                best_gain = gain
                best_idx = idx
                best_new_count = new_count

        if best_idx < 0 or (step > 0 and best_new_count < min_marginal_samples):
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        uncovered_target[chosen.concept.neighbor_indices] = False
        if not np.any(uncovered_target):
            break

    return selected


def select_explanation_concepts(
    scored_concepts: list[ScoredConcept],
    neighborhood: LocalNeighborhood,
    alpha: float = 0.80,
    max_concepts: int = 3,
    min_marginal_samples: int = 5,
    purity_mode: str = "auto",
) -> tuple[list[ScoredConcept], str]:
    """Select pure or alpha-weak local concepts supporting f(x)."""
    # Exclude top concept (0 active features) unless no constrained concept qualifies.
    constrained = [sc for sc in scored_concepts if sc.n_active_features > 0]
    if not constrained:
        constrained = list(scored_concepts)

    pure_pool = [sc for sc in constrained if sc.is_pure]
    pure_covering_x = [sc for sc in pure_pool if sc.covers_instance]

    target_count = max(1, int(np.sum(neighborhood.pseudo_labels == neighborhood.target_class)))
    pure_union = np.zeros(len(neighborhood.samples), dtype=bool)
    for sc in pure_pool:
        pure_union[sc.concept.neighbor_indices] = True
    pure_target_cov = (
        float(
            np.sum(pure_union & (neighborhood.pseudo_labels == neighborhood.target_class))
        )
        / target_count
    )

    if purity_mode == "strict_pure":
        if not pure_pool:
            return [], "no_pure_concept"
        pool = sorted(pure_pool, key=lambda sc: sc.score, reverse=True)
        selected = _greedy_weighted_cover(
            pool,
            neighborhood=neighborhood,
            max_concepts=max_concepts,
            min_marginal_samples=min_marginal_samples,
        )
        return selected, "strict_pure"

    if purity_mode == "auto" and (
        pure_covering_x or (pure_pool and pure_target_cov >= 0.25)
    ):
        pool = sorted(pure_pool, key=lambda sc: sc.score, reverse=True)
        selected = _greedy_weighted_cover(
            pool,
            neighborhood=neighborhood,
            max_concepts=max_concepts,
            min_marginal_samples=min_marginal_samples,
        )
        return selected, "strict_pure"

    alpha_pool = [sc for sc in constrained if sc.purity >= alpha]
    if alpha_pool:
        pool = sorted(alpha_pool, key=lambda sc: sc.score, reverse=True)
        selected = _greedy_weighted_cover(
            pool,
            neighborhood=neighborhood,
            max_concepts=max_concepts,
            min_marginal_samples=min_marginal_samples,
        )
        return selected, "alpha_weak"

    fallback_pool = [
        sc for sc in constrained if sc.purity > 0.50 and sc.weighted_purity > 0.50
    ]
    if not fallback_pool:
        fallback_pool = list(constrained)
    pool = sorted(fallback_pool, key=lambda sc: (sc.purity, sc.score), reverse=True)
    selected = _greedy_weighted_cover(
        pool,
        neighborhood=neighborhood,
        max_concepts=max_concepts,
        min_marginal_samples=min_marginal_samples,
    )
    return selected, "best_available"


def _collect_neighbor_info(
    selected_concepts: list[ScoredConcept],
    lattice: ConceptLattice,
    scored_by_id: dict[int, ScoredConcept],
) -> dict[int, list[NeighborConceptInfo]]:
    """Collect nearest more general (parent) and more specific (child) concepts."""
    neighbors: dict[int, list[NeighborConceptInfo]] = {}
    for sc in selected_concepts:
        cid = sc.concept.concept_id
        info_list: list[NeighborConceptInfo] = []
        for parent_id in sc.concept.parents:
            p_sc = scored_by_id[parent_id]
            info_list.append(
                NeighborConceptInfo(
                    concept_id=parent_id,
                    direction="more_general",
                    support=p_sc.support,
                    purity=p_sc.purity,
                    weighted_purity=p_sc.weighted_purity,
                    covers_instance=p_sc.covers_instance,
                    readable_clauses=p_sc.concept.readable_clauses,
                )
            )
        for child_id in sc.concept.children:
            c_sc = scored_by_id[child_id]
            info_list.append(
                NeighborConceptInfo(
                    concept_id=child_id,
                    direction="more_specific",
                    support=c_sc.support,
                    purity=c_sc.purity,
                    weighted_purity=c_sc.weighted_purity,
                    covers_instance=c_sc.covers_instance,
                    readable_clauses=c_sc.concept.readable_clauses,
                )
            )
        neighbors[cid] = info_list
    return neighbors


def explain_instance(
    instance: pd.Series,
    model: Pipeline,
    split: DatasetSplit,
    sample_id: Any = 0,
    regime: str = "test_instance",
    true_label: int | None = None,
    true_quality: int | None = None,
    global_importances: pd.Series | None = None,
    n_samples: int = 250,
    noise_scale: float = 0.50,
    kernel_width: float | None = None,
    perturbation_strategy: str = "gaussian_type",
    use_weights: bool = True,
    max_features: int = 4,
    n_bins: int = 3,
    min_support: int = 15,
    alpha: float = 0.80,
    purity_mode: str = "auto",
    max_concepts: int = 3,
    max_fragment_nodes: int = 14,
    random_state: int = 42,
    neighborhood: LocalNeighborhood | None = None,
) -> LocalExplanation:
    """Build a complete PS-LIME local explanation for a single instance x."""
    if neighborhood is None:
        neighborhood = generate_local_neighborhood(
            instance=instance,
            model=model,
            split=split,
            n_samples=n_samples,
            noise_scale=noise_scale,
            kernel_width=kernel_width,
            strategy=perturbation_strategy,
            use_weights=use_weights,
            random_state=random_state,
        )
    ps = build_interval_pattern_structure(
        neighborhood=neighborhood,
        global_importances=global_importances,
        max_features=max_features,
        n_bins=n_bins,
    )
    lattice = build_concept_lattice(
        ps=ps,
        min_support=min_support,
        max_active_features=None,
        max_concepts=2500,
    )
    scored_concepts = score_lattice_concepts(
        lattice=lattice,
        neighborhood=neighborhood,
        target_class=neighborhood.target_class,
        random_state=random_state,
    )
    scored_by_id = {sc.concept.concept_id: sc for sc in scored_concepts}

    selected_concepts, selection_mode = select_explanation_concepts(
        scored_concepts=scored_concepts,
        neighborhood=neighborhood,
        alpha=alpha,
        max_concepts=max_concepts,
        purity_mode=purity_mode,
    )
    neighbors_by_selected = _collect_neighbor_info(
        selected_concepts=selected_concepts,
        lattice=lattice,
        scored_by_id=scored_by_id,
    )

    anchor_ids = [sc.concept.concept_id for sc in selected_concepts]
    fragment_lattice, orig_to_frag = extract_lattice_fragment(
        lattice=lattice,
        anchor_ids=anchor_ids,
        max_nodes=max_fragment_nodes,
    )
    metrics = compute_explanation_metrics(
        selected_concepts=selected_concepts,
        neighborhood=neighborhood,
        lattice=lattice,
        fragment_lattice=fragment_lattice,
    )

    return LocalExplanation(
        sample_id=sample_id,
        regime=regime,
        instance=instance.copy(),
        true_label=true_label,
        true_quality=true_quality,
        blackbox_pred=neighborhood.target_class,
        blackbox_prob=neighborhood.target_prob,
        selection_mode=selection_mode,
        neighborhood=neighborhood,
        pattern_structure=ps,
        lattice=lattice,
        scored_concepts=scored_concepts,
        selected_concepts=selected_concepts,
        neighbors_by_selected=neighbors_by_selected,
        fragment_lattice=fragment_lattice,
        orig_to_frag_id=orig_to_frag,
        metrics=metrics,
    )


def _compute_topological_layers(fragment: ConceptLattice) -> list[int]:
    """Assign each fragment concept to a topological Hasse depth layer starting at 0."""
    n_nodes = len(fragment.concepts)
    layers = [0] * n_nodes
    for cid in range(1, n_nodes):
        parents = fragment.concepts[cid].parents
        if parents:
            layers[cid] = max(layers[p] for p in parents) + 1
        else:
            layers[cid] = 1
    return layers


_SHORT_FEATURE_NAMES: dict[str, str] = {
    "fixed acidity": "fixed acid.",
    "volatile acidity": "vol. acidity",
    "citric acid": "citric acid",
    "residual sugar": "resid. sugar",
    "chlorides": "chlorides",
    "free sulfur dioxide": "free SO2",
    "total sulfur dioxide": "total SO2",
    "density": "density",
    "pH": "pH",
    "sulphates": "sulphates",
    "alcohol": "alcohol",
}


def _shorten_clause(clause: str) -> str:
    """Shorten feature names inside diagram boxes for cleaner visual spacing."""
    for full_name, short_name in _SHORT_FEATURE_NAMES.items():
        if clause.startswith(full_name):
            return clause.replace(full_name, short_name, 1)
    return clause


def _compute_node_positions(
    fragment: ConceptLattice,
    layers: list[int],
) -> dict[int, tuple[float, float]]:
    """Compute clean 2D coordinates (x, y) for each node in a Hasse diagram."""
    layer_groups: dict[int, list[int]] = {}
    for cid, layer in enumerate(layers):
        layer_groups.setdefault(layer, []).append(cid)

    max_layer = max(layers) if layers else 0
    positions: dict[int, tuple[float, float]] = {}

    for layer in range(max_layer + 1):
        nodes = layer_groups.get(layer, [])
        if layer > 0:
            # Order nodes by average parent x-position to reduce edge crossings.
            def _parent_barycenter(cid: int) -> float:
                """Compute average horizontal position of parent nodes."""
                parents = fragment.concepts[cid].parents
                if not parents:
                    return 0.0
                return float(np.mean([positions[p][0] for p in parents if p in positions]))

            nodes.sort(key=_parent_barycenter)

        count = len(nodes)
        y_pos = float(max_layer - layer) * 1.55
        span = max(1.0, (count - 1) * 3.1)
        xs = np.linspace(-span / 2.0, span / 2.0, count) if count > 1 else [0.0]
        for x_pos, cid in zip(xs, nodes):
            positions[cid] = (float(x_pos), y_pos)

    return positions


def _format_node_box_text(
    frag_cid: int,
    orig_cid: int,
    sc: ScoredConcept,
    is_selected: bool,
    is_top: bool,
) -> str:
    """Format compact multi-line annotation inside a Hasse diagram concept box."""
    tags: list[str] = []
    if is_top:
        tags.append("TOP")
    if is_selected:
        tags.append("SEL")
    if sc.covers_instance:
        tags.append("*x")
    tag_str = f" [{' '.join(tags)}]" if tags else ""

    header = f"C{orig_cid}{tag_str}"
    stats = f"sup={sc.support} ({sc.support_ratio:.0%}) | pur={sc.purity:.2f}"

    # Show active interval clauses concisely (excluding the constant wine type header).
    interval_clauses = [
        _shorten_clause(clause)
        for clause in sc.concept.readable_clauses
        if not clause.startswith("type =")
    ]
    if not interval_clauses:
        body = "all local samples"
    else:
        shown = interval_clauses[:2]
        if len(interval_clauses) > 2:
            shown.append(f"+{len(interval_clauses) - 2} more")
        body = "\n".join(shown)

    return f"{header}\n{stats}\n{body}"


def visualize_local_lattice(
    explanation: LocalExplanation,
    save_path: Path | str | None = None,
    show: bool = False,
) -> plt.Figure:
    """Render and optionally save a Hasse diagram of the local concept lattice fragment."""
    fragment = explanation.fragment_lattice
    frag_to_orig = {
        frag_id: orig_id for orig_id, frag_id in explanation.orig_to_frag_id.items()
    }
    scored_by_orig = {
        sc.concept.concept_id: sc for sc in explanation.scored_concepts
    }
    selected_orig_ids = {sc.concept.concept_id for sc in explanation.selected_concepts}

    layers = _compute_topological_layers(fragment)
    positions = _compute_node_positions(fragment, layers)

    max_per_layer = max(
        sum(1 for lyr in layers if lyr == layer) for layer in set(layers)
    )
    n_layers = max(layers) + 1 if layers else 1
    fig_width = max(12.0, max_per_layer * 3.8)
    fig_height = max(6.8, n_layers * 2.2)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Draw Hasse covering edges first so boxes sit cleanly on top.
    for concept in fragment.concepts:
        x_c, y_c = positions[concept.concept_id]
        for parent_id in concept.parents:
            x_p, y_p = positions[parent_id]
            ax.plot(
                [x_p, x_c],
                [y_p, y_c],
                color="#555555",
                linewidth=1.3,
                alpha=0.75,
                zorder=1,
            )

    for concept in fragment.concepts:
        fcid = concept.concept_id
        ocid = frag_to_orig[fcid]
        sc = scored_by_orig[ocid]
        is_selected = ocid in selected_orig_ids
        is_top = fcid == fragment.top_id

        if sc.purity >= 0.999:
            facecolor = "#d9f0d3"
            edgecolor = "#1b7837"
        elif sc.purity >= 0.80:
            facecolor = "#e6f5d0"
            edgecolor = "#4d9221"
        elif sc.purity >= 0.50:
            facecolor = "#fff7bc"
            edgecolor = "#d95f0e"
        else:
            facecolor = "#fde0dd"
            edgecolor = "#c51b7d"

        if is_selected:
            edgecolor = "#08519c"
            linewidth = 2.8
        else:
            linewidth = 1.4

        text = _format_node_box_text(
            frag_cid=fcid,
            orig_cid=ocid,
            sc=sc,
            is_selected=is_selected,
            is_top=is_top,
        )
        x_pos, y_pos = positions[fcid]
        ax.text(
            x_pos,
            y_pos,
            text,
            ha="center",
            va="center",
            fontsize=8.3,
            family="monospace",
            zorder=3,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": facecolor,
                "edgecolor": edgecolor,
                "linewidth": linewidth,
            },
        )

    all_xs = [pos[0] for pos in positions.values()]
    all_ys = [pos[1] for pos in positions.values()]
    ax.set_xlim(min(all_xs) - 2.2, max(all_xs) + 2.2)
    ax.set_ylim(min(all_ys) - 0.9, max(all_ys) + 0.9)
    ax.axis("off")

    m = explanation.metrics
    title = (
        f"Local Concept Lattice Fragment — Sample {explanation.sample_id} "
        f"({explanation.regime}, type={explanation.instance['type']})"
    )
    subtitle = (
        f"Black-box f(x)={explanation.blackbox_pred} (p={explanation.blackbox_prob:.3f}) | "
        f"Mode={explanation.selection_mode} | "
        f"Fidelity={m['local_fidelity']:.3f} (weighted={m['weighted_fidelity']:.3f}) | "
        f"Coverage={m['coverage']:.3f}"
    )
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, pad=14)

    legend_handles = [
        mpatches.Patch(facecolor="#d9f0d3", edgecolor="#08519c", linewidth=2.2, label="Selected classifier concept [SEL]"),
        mpatches.Patch(facecolor="#d9f0d3", edgecolor="#1b7837", label="Pure concept (purity = 1.0)"),
        mpatches.Patch(facecolor="#e6f5d0", edgecolor="#4d9221", label="Alpha-weak concept (purity >= 0.80)"),
        mpatches.Patch(facecolor="#fff7bc", edgecolor="#d95f0e", label="Mixed concept (0.50 <= purity < 0.80)"),
        mpatches.Patch(facecolor="#fde0dd", edgecolor="#c51b7d", label="Opposite-dominated (purity < 0.50)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=3,
        frameon=True,
        fontsize=8.2,
    )

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")

    if not show:
        plt.close(fig)
    return fig


def explanation_to_dict(explanation: LocalExplanation) -> dict[str, Any]:
    """Serialize a LocalExplanation into a JSON-friendly dictionary."""
    selected_payload = []
    for sc in explanation.selected_concepts:
        cid = sc.concept.concept_id
        intervals = explanation.pattern_structure.to_physical_intervals(
            sc.concept.description, only_active=True
        )
        neighbors = [
            {
                "concept_id": n.concept_id,
                "direction": n.direction,
                "support": n.support,
                "purity": round(n.purity, 4),
                "weighted_purity": round(n.weighted_purity, 4),
                "covers_instance": n.covers_instance,
                "clauses": n.readable_clauses,
            }
            for n in explanation.neighbors_by_selected.get(cid, [])
        ]
        selected_payload.append(
            {
                "concept_id": cid,
                "support": sc.support,
                "support_ratio": round(sc.support_ratio, 4),
                "weighted_support": round(sc.weighted_support, 4),
                "purity": round(sc.purity, 4),
                "weighted_purity": round(sc.weighted_purity, 4),
                "single_fidelity": round(sc.single_fidelity, 4),
                "weighted_fidelity": round(sc.weighted_fidelity, 4),
                "kuznetsov_stability": round(sc.kuznetsov_stability, 4),
                "margin_confidence": round(sc.margin_confidence, 4),
                "stability_score": round(sc.stability_score, 4),
                "covers_instance": sc.covers_instance,
                "n_active_features": sc.n_active_features,
                "clauses": sc.concept.readable_clauses,
                "intervals": {
                    k: [round(v[0], 4), round(v[1], 4)] for k, v in intervals.items()
                },
                "extent_sample_indices_preview": [
                    int(idx) for idx in sc.concept.neighbor_indices[:15]
                ],
                "neighbors": neighbors,
            }
        )

    return {
        "sample_id": int(explanation.sample_id),
        "regime": explanation.regime,
        "true_quality": explanation.true_quality,
        "true_label": explanation.true_label,
        "blackbox_pred": explanation.blackbox_pred,
        "blackbox_prob": round(explanation.blackbox_prob, 4),
        "selection_mode": explanation.selection_mode,
        "perturbation_strategy": explanation.neighborhood.strategy,
        "proximity_weighted": explanation.neighborhood.weighted,
        "instance_features": {
            k: (str(v) if isinstance(v, str) else round(float(v), 4))
            for k, v in explanation.instance.to_dict().items()
        },
        "projected_features": explanation.pattern_structure.feature_names,
        "so2_clamped_neighbors": explanation.neighborhood.so2_clamped_count,
        "metrics": explanation.metrics,
        "selected_concepts": selected_payload,
    }


def _describe_interval_tightening(
    parent_sc: ScoredConcept,
    child_sc: ScoredConcept,
    ps: IntervalPatternStructure,
) -> list[str]:
    """Describe which feature intervals narrowed when specializing from parent to child."""
    parent_intervals = ps.to_physical_intervals(
        parent_sc.concept.description, only_active=False
    )
    child_intervals = ps.to_physical_intervals(
        child_sc.concept.description, only_active=False
    )
    diffs: list[str] = []
    for feat_name in ps.feature_names:
        p_lo, p_hi = parent_intervals[feat_name]
        c_lo, c_hi = child_intervals[feat_name]
        if c_lo > p_lo + 1e-9 or c_hi < p_hi - 1e-9:
            diffs.append(f"{feat_name}: [{c_lo:.3f}, {c_hi:.3f}]")
    return diffs


def trace_generalization_paths(
    explanation: LocalExplanation,
    max_paths: int = 3,
) -> list[list[dict[str, Any]]]:
    """Trace top-down generalization-to-specialization chains through selected concepts."""
    scored_by_id = {sc.concept.concept_id: sc for sc in explanation.scored_concepts}
    ps = explanation.pattern_structure
    paths: list[list[dict[str, Any]]] = []

    for sel_sc in explanation.selected_concepts[:max_paths]:
        up_chain = find_path_to_top(explanation.lattice, sel_sc.concept.concept_id)
        top_down_ids = list(reversed(up_chain))

        # Append one direct more-specific child if available to show further specialization.
        if sel_sc.concept.children:
            best_child_id = max(
                sel_sc.concept.children,
                key=lambda cid: (scored_by_id[cid].purity, scored_by_id[cid].support),
            )
            top_down_ids.append(best_child_id)

        step_rows: list[dict[str, Any]] = []
        for idx, cid in enumerate(top_down_ids):
            sc = scored_by_id[cid]
            tightened = (
                []
                if idx == 0
                else _describe_interval_tightening(
                    scored_by_id[top_down_ids[idx - 1]], sc, ps
                )
            )
            role = (
                "top"
                if cid == explanation.lattice.top_id
                else (
                    "selected"
                    if cid == sel_sc.concept.concept_id
                    else (
                        "child_spec"
                        if idx == len(top_down_ids) - 1
                        and cid != sel_sc.concept.concept_id
                        else "intermediate"
                    )
                )
            )
            step_rows.append(
                {
                    "concept_id": cid,
                    "role": role,
                    "support": sc.support,
                    "purity": round(sc.purity, 4),
                    "weighted_purity": round(sc.weighted_purity, 4),
                    "stability_score": round(sc.stability_score, 4),
                    "covers_instance": sc.covers_instance,
                    "added_or_tightened": tightened,
                    "clauses": sc.concept.readable_clauses,
                }
            )
        paths.append(step_rows)
    return paths


def format_generalization_paths(
    explanation: LocalExplanation,
    max_paths: int = 3,
) -> str:
    """Format top-down lattice paths for readable inspection of specialization steps."""
    paths = trace_generalization_paths(explanation, max_paths=max_paths)
    lines: list[str] = [
        f"Sample {explanation.sample_id} ({explanation.regime}, type={explanation.instance['type']}, "
        f"f(x)={explanation.blackbox_pred}, p={explanation.blackbox_prob:.3f}):"
    ]
    for path_idx, steps in enumerate(paths, start=1):
        lines.append(f"  Path {path_idx}:")
        for depth, step in enumerate(steps):
            indent = "    " + "  " * depth
            diff_str = (
                "all local samples"
                if not step["added_or_tightened"]
                else "tightened -> " + ", ".join(step["added_or_tightened"])
            )
            lines.append(
                f"{indent}C{step['concept_id']} [{step['role']}] "
                f"sup={step['support']}, pur={step['purity']:.3f}, "
                f"stab={step['stability_score']:.3f}, cov_x={step['covers_instance']} | {diff_str}"
            )
    return "\n".join(lines)


def save_explanation_artifacts(
    explanation: LocalExplanation,
    explanations_dir: Path | str,
    lattices_dir: Path | str,
) -> tuple[Path, Path]:
    """Save JSON explanation summary and Hasse lattice PNG for one instance."""
    exp_dir = Path(explanations_dir)
    lat_dir = Path(lattices_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    lat_dir.mkdir(parents=True, exist_ok=True)

    json_path = exp_dir / f"explanation_sample_{explanation.sample_id}.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(explanation_to_dict(explanation), handle, indent=2)

    fig_path = lat_dir / f"lattice_sample_{explanation.sample_id}.png"
    visualize_local_lattice(explanation, save_path=fig_path, show=False)
    return json_path, fig_path
