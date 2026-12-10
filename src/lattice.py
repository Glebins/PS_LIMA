"""Local concept lattice construction (Close-by-One), Hasse edges, and fragment extraction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.pattern_structure import IntervalPatternStructure, PatternDescription


@dataclass
class Concept:
    """Formal pattern concept (extent, intent) with Hasse neighbor references."""

    concept_id: int
    extent_mask: int
    extent_indices: np.ndarray
    neighbor_indices: np.ndarray
    covers_instance: bool
    description: PatternDescription
    readable_clauses: list[str]
    n_active_features: int
    parents: list[int]
    children: list[int]


@dataclass
class ConceptLattice:
    """Iceberg or fragment pattern concept lattice preserving partial order."""

    concepts: list[Concept]
    pattern_structure: IntervalPatternStructure
    top_id: int
    truncated: bool

    def get_concept(self, concept_id: int) -> Concept:
        """Return the Concept object for concept_id."""
        return self.concepts[concept_id]

    def get_parents(self, concept_id: int) -> list[Concept]:
        """Return direct superconcepts (nearest more general concepts)."""
        return [self.concepts[pid] for pid in self.concepts[concept_id].parents]

    def get_children(self, concept_id: int) -> list[Concept]:
        """Return direct subconcepts (nearest more specific concepts)."""
        return [self.concepts[cid] for cid in self.concepts[concept_id].children]


def _mask_to_indices(mask: int) -> np.ndarray:
    """Convert an integer bitmask to a sorted NumPy array of set bit indices."""
    indices: list[int] = []
    remaining = mask
    while remaining:
        lsb = remaining & -remaining
        indices.append(lsb.bit_length() - 1)
        remaining ^= lsb
    return np.array(indices, dtype=int)


def _close_intent_mask(
    extent_mask: int,
    attr_masks: list[int],
) -> int:
    """Compute the closure B = A' as an attribute bitmask for extent_mask."""
    intent_mask = 0
    for attr_idx, col_mask in enumerate(attr_masks):
        if (extent_mask & col_mask) == extent_mask:
            intent_mask |= 1 << attr_idx
    return intent_mask


def enumerate_closed_concepts(
    ps: IntervalPatternStructure,
    min_support: int = 15,
    max_active_features: int | None = None,
    max_concepts: int = 1500,
) -> tuple[list[tuple[int, PatternDescription]], bool]:
    """Enumerate closed interval pattern concepts using Close-by-One with support pruning."""
    n_objects = len(ps.object_bins)
    full_extent_mask = (1 << n_objects) - 1
    attributes, attr_masks = ps.build_interordinal_attributes()
    n_attrs = len(attributes)

    results: list[tuple[int, PatternDescription]] = []
    truncated = False

    def _cbo_recurse(extent_mask: int, intent_mask: int, next_attr: int) -> None:
        """Recursively enumerate canonical closed concepts in lexicographic CbO order."""
        nonlocal truncated
        if len(results) >= max_concepts:
            truncated = True
            return

        desc = ps.description_from_attribute_mask(intent_mask, attributes)
        if (
            max_active_features is not None
            and ps.count_active_features(desc) > max_active_features
        ):
            return

        results.append((extent_mask, desc))

        for attr_idx in range(next_attr, n_attrs):
            if len(results) >= max_concepts:
                truncated = True
                return
            if intent_mask & (1 << attr_idx):
                continue

            cand_extent = extent_mask & attr_masks[attr_idx]
            if cand_extent.bit_count() < min_support:
                continue

            cand_intent = _close_intent_mask(cand_extent, attr_masks)
            prefix_mask = (1 << attr_idx) - 1
            if ((cand_intent ^ intent_mask) & prefix_mask) != 0:
                continue

            _cbo_recurse(cand_extent, cand_intent, attr_idx + 1)

    top_intent = _close_intent_mask(full_extent_mask, attr_masks)
    if full_extent_mask.bit_count() >= min_support:
        _cbo_recurse(full_extent_mask, top_intent, 0)

    return results, truncated


def compute_hasse_edges(
    extent_masks: list[int],
) -> tuple[list[list[int]], list[list[int]]]:
    """Compute exact Hasse covering parents and children from descending-size extent masks."""
    n_concepts = len(extent_masks)
    parents: list[list[int]] = [[] for _ in range(n_concepts)]
    children: list[list[int]] = [[] for _ in range(n_concepts)]

    # Concepts are sorted by descending extent size, so all strict superconcepts of i have index < i.
    for child_id in range(1, n_concepts):
        child_mask = extent_masks[child_id]
        # Scan candidates from smallest superconcept to largest so minimal covers are seen first.
        direct_parents: list[int] = []
        for cand_id in range(child_id - 1, -1, -1):
            cand_mask = extent_masks[cand_id]
            if (cand_mask & child_mask) != child_mask:
                continue
            is_covered_by_existing = any(
                (cand_mask & extent_masks[p_id]) == extent_masks[p_id]
                for p_id in direct_parents
            )
            if not is_covered_by_existing:
                direct_parents.append(cand_id)

        parents[child_id] = direct_parents
        for p_id in direct_parents:
            children[p_id].append(child_id)

    return parents, children


def build_concept_lattice(
    ps: IntervalPatternStructure,
    min_support: int = 15,
    max_active_features: int | None = None,
    max_concepts: int = 1500,
) -> ConceptLattice:
    """Build the local iceberg pattern concept lattice and its Hasse covering relations."""
    raw_concepts, truncated = enumerate_closed_concepts(
        ps=ps,
        min_support=min_support,
        max_active_features=max_active_features,
        max_concepts=max_concepts,
    )
    if not raw_concepts:
        raise ValueError("No concepts satisfied the minimum support threshold.")

    # Sort descending by extent size (and ascending active features as tie-breaker).
    raw_concepts.sort(
        key=lambda item: (-item[0].bit_count(), ps.count_active_features(item[1]))
    )

    extent_masks = [item[0] for item in raw_concepts]
    parents_list, children_list = compute_hasse_edges(extent_masks)

    concepts: list[Concept] = []
    for cid, (mask, desc) in enumerate(raw_concepts):
        ext_indices = _mask_to_indices(mask)
        covers_instance = bool(mask & (1 << ps.instance_index))
        nbr_indices = ext_indices[ext_indices != ps.instance_index] - 1
        concepts.append(
            Concept(
                concept_id=cid,
                extent_mask=mask,
                extent_indices=ext_indices,
                neighbor_indices=nbr_indices,
                covers_instance=covers_instance,
                description=desc,
                readable_clauses=ps.format_description(desc),
                n_active_features=ps.count_active_features(desc),
                parents=parents_list[cid],
                children=children_list[cid],
            )
        )

    return ConceptLattice(
        concepts=concepts,
        pattern_structure=ps,
        top_id=0,
        truncated=truncated,
    )


def find_path_to_top(
    lattice: ConceptLattice,
    start_id: int,
) -> list[int]:
    """Find a shortest parent-chain path from start_id up to the top concept."""
    queue: deque[list[int]] = deque([[start_id]])
    visited = {start_id}
    while queue:
        path = queue.popleft()
        current = path[-1]
        if current == lattice.top_id:
            return path
        for parent_id in lattice.concepts[current].parents:
            if parent_id not in visited:
                visited.add(parent_id)
                queue.append(path + [parent_id])
    return [start_id]


def extract_lattice_fragment(
    lattice: ConceptLattice,
    anchor_ids: list[int],
    max_nodes: int = 14,
    max_neighbors_per_anchor: int = 2,
) -> tuple[ConceptLattice, dict[int, int]]:
    """Extract a compact order-preserving lattice fragment around anchor_ids."""
    selected_orig: list[int] = []
    seen: set[int] = set()

    def _add_node(orig_id: int) -> None:
        """Add an original concept ID to the fragment if capacity permits."""
        if orig_id not in seen and len(selected_orig) < max_nodes:
            seen.add(orig_id)
            selected_orig.append(orig_id)

    _add_node(lattice.top_id)
    for aid in anchor_ids:
        _add_node(aid)

    # Connect anchor concepts up to top along shortest parent paths first.
    for aid in anchor_ids:
        for path_node in find_path_to_top(lattice, aid):
            _add_node(path_node)

    # Add up to max_neighbors_per_anchor direct parents and children per anchor.
    for aid in anchor_ids:
        for pid in lattice.concepts[aid].parents[:max_neighbors_per_anchor]:
            _add_node(pid)
        for cid in lattice.concepts[aid].children[:max_neighbors_per_anchor]:
            _add_node(cid)

    # Order fragment concepts from largest extent to smallest so top is ID 0.
    selected_orig.sort(
        key=lambda oid: (
            -lattice.concepts[oid].extent_mask.bit_count(),
            lattice.concepts[oid].n_active_features,
            oid,
        )
    )
    orig_to_frag = {oid: fid for fid, oid in enumerate(selected_orig)}

    frag_masks = [lattice.concepts[oid].extent_mask for oid in selected_orig]
    parents_list, children_list = compute_hasse_edges(frag_masks)

    frag_concepts: list[Concept] = []
    for fid, oid in enumerate(selected_orig):
        orig = lattice.concepts[oid]
        frag_concepts.append(
            Concept(
                concept_id=fid,
                extent_mask=orig.extent_mask,
                extent_indices=orig.extent_indices,
                neighbor_indices=orig.neighbor_indices,
                covers_instance=orig.covers_instance,
                description=orig.description,
                readable_clauses=orig.readable_clauses,
                n_active_features=orig.n_active_features,
                parents=parents_list[fid],
                children=children_list[fid],
            )
        )

    fragment = ConceptLattice(
        concepts=frag_concepts,
        pattern_structure=lattice.pattern_structure,
        top_id=0,
        truncated=False,
    )
    return fragment, orig_to_frag
