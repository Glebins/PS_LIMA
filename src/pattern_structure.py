"""Mixed categorical and projected interval pattern structure for local neighborhoods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data import NUMERICAL_FEATURES
from src.perturbation import LocalNeighborhood

IntervalPair = tuple[int, int]
PatternDescription = tuple[IntervalPair, ...]


@dataclass
class IntervalPatternStructure:
    """Projected interval pattern structure over a local neighborhood G_x = {x} U N(x)."""

    feature_names: list[str]
    edges: list[np.ndarray]
    n_bins_per_feature: list[int]
    object_bins: np.ndarray
    fixed_conditions: dict[str, Any]
    instance_index: int
    neighbor_indices: np.ndarray

    def full_description(self) -> PatternDescription:
        """Return the top (unconstrained) pattern description spanning all bins."""
        return tuple((0, n_bins - 1) for n_bins in self.n_bins_per_feature)

    def meet(
        self,
        desc_a: PatternDescription,
        desc_b: PatternDescription,
    ) -> PatternDescription:
        """Compute the pattern meet (componentwise interval hull) of two descriptions."""
        return tuple(
            (min(lo_a, lo_b), max(hi_a, hi_b))
            for (lo_a, hi_a), (lo_b, hi_b) in zip(desc_a, desc_b)
        )

    def subsumes(
        self,
        general_desc: PatternDescription,
        specific_desc: PatternDescription,
    ) -> bool:
        """Return True when general_desc is at least as general as specific_desc."""
        return all(
            lo_g <= lo_s and hi_g >= hi_s
            for (lo_g, hi_g), (lo_s, hi_s) in zip(general_desc, specific_desc)
        )

    def intent(self, object_indices: np.ndarray | list[int]) -> PatternDescription:
        """Compute the tightest interval description A^diamond covering object_indices."""
        indices = np.asarray(object_indices, dtype=int)
        if indices.size == 0:
            raise ValueError("Cannot compute interval meet over an empty extent.")
        selected = self.object_bins[indices]
        lows = selected.min(axis=0)
        highs = selected.max(axis=0)
        return tuple((int(lo), int(hi)) for lo, hi in zip(lows, highs))

    def extent(self, description: PatternDescription) -> np.ndarray:
        """Compute object indices d^diamond whose descriptions match description."""
        mask = np.ones(len(self.object_bins), dtype=bool)
        for col_idx, (lo, hi) in enumerate(description):
            col_vals = self.object_bins[:, col_idx]
            mask &= (col_vals >= lo) & (col_vals <= hi)
        return np.flatnonzero(mask)

    def count_active_features(self, description: PatternDescription) -> int:
        """Count how many projected numerical features are strictly constrained."""
        return sum(
            1
            for (lo, hi), n_bins in zip(description, self.n_bins_per_feature)
            if lo > 0 or hi < n_bins - 1
        )

    def matches_samples(
        self,
        description: PatternDescription,
        samples: pd.DataFrame,
    ) -> np.ndarray:
        """Evaluate whether raw samples fall inside the physical bounds of description."""
        mask = np.ones(len(samples), dtype=bool)
        for col_name, expected_val in self.fixed_conditions.items():
            mask &= samples[col_name].values == expected_val

        for feat_idx, feat_name in enumerate(self.feature_names):
            lo_idx, hi_idx = description[feat_idx]
            n_bins = self.n_bins_per_feature[feat_idx]
            if lo_idx == 0 and hi_idx == n_bins - 1:
                continue
            feat_edges = self.edges[feat_idx]
            lower_bound = feat_edges[lo_idx]
            upper_bound = feat_edges[hi_idx + 1]
            col_vals = samples[feat_name].to_numpy(dtype=float)
            # Only enforce internal quantile cuts so small edge deviations stay crisp.
            if lo_idx > 0:
                mask &= col_vals >= lower_bound
            if hi_idx < n_bins - 1:
                mask &= col_vals <= upper_bound
        return mask

    def to_physical_intervals(
        self,
        description: PatternDescription,
        only_active: bool = True,
    ) -> dict[str, tuple[float, float]]:
        """Map bin-index intervals to physical feature bounds."""
        intervals: dict[str, tuple[float, float]] = {}
        for feat_idx, feat_name in enumerate(self.feature_names):
            lo_idx, hi_idx = description[feat_idx]
            n_bins = self.n_bins_per_feature[feat_idx]
            if only_active and lo_idx == 0 and hi_idx == n_bins - 1:
                continue
            feat_edges = self.edges[feat_idx]
            intervals[feat_name] = (
                float(feat_edges[lo_idx]),
                float(feat_edges[hi_idx + 1]),
            )
        return intervals

    def format_description(
        self,
        description: PatternDescription,
        include_fixed: bool = True,
        precision: int = 3,
    ) -> list[str]:
        """Format active interval constraints and fixed conditions as readable strings."""
        clauses: list[str] = []
        if include_fixed:
            for col_name, expected_val in self.fixed_conditions.items():
                clauses.append(f"{col_name} = {expected_val}")

        intervals = self.to_physical_intervals(description, only_active=True)
        for feat_name, (low_val, high_val) in intervals.items():
            clauses.append(
                f"{feat_name} in [{low_val:.{precision}f}, {high_val:.{precision}f}]"
            )
        if not clauses:
            clauses.append("ALL LOCAL SAMPLES (top)")
        return clauses

    def build_interordinal_attributes(self) -> tuple[list[tuple[int, str, int]], list[int]]:
        """Build interordinal binary attribute definitions and object bitmasks for CbO."""
        attributes: list[tuple[int, str, int]] = []
        attr_masks: list[int] = []
        n_objects = len(self.object_bins)
        object_bits = [1 << idx for idx in range(n_objects)]

        for feat_idx, n_bins in enumerate(self.n_bins_per_feature):
            col_vals = self.object_bins[:, feat_idx]
            for threshold in range(1, n_bins):
                mask = 0
                for obj_idx in range(n_objects):
                    if col_vals[obj_idx] >= threshold:
                        mask |= object_bits[obj_idx]
                attributes.append((feat_idx, ">=", threshold))
                attr_masks.append(mask)

            for threshold in range(0, n_bins - 1):
                mask = 0
                for obj_idx in range(n_objects):
                    if col_vals[obj_idx] <= threshold:
                        mask |= object_bits[obj_idx]
                attributes.append((feat_idx, "<=", threshold))
                attr_masks.append(mask)

        return attributes, attr_masks

    def description_from_attribute_mask(
        self,
        attr_mask: int,
        attributes: list[tuple[int, str, int]],
    ) -> PatternDescription:
        """Decode an interordinal attribute bitmask back into an interval pattern description."""
        lows = [0] * len(self.feature_names)
        highs = [n_bins - 1 for n_bins in self.n_bins_per_feature]

        for attr_idx, (feat_idx, op, threshold) in enumerate(attributes):
            if not (attr_mask & (1 << attr_idx)):
                continue
            if op == ">=":
                lows[feat_idx] = max(lows[feat_idx], threshold)
            else:
                highs[feat_idx] = min(highs[feat_idx], threshold)

        return tuple((lo, hi) for lo, hi in zip(lows, highs))


def _weighted_abs_correlation(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Compute weighted absolute Pearson correlation between x_vals and y_vals."""
    w_sum = float(weights.sum())
    if w_sum <= 0:
        return 0.0
    w_norm = weights / w_sum
    x_mean = float(np.sum(w_norm * x_vals))
    y_mean = float(np.sum(w_norm * y_vals))
    x_centered = x_vals - x_mean
    y_centered = y_vals - y_mean
    x_var = float(np.sum(w_norm * (x_centered ** 2)))
    y_var = float(np.sum(w_norm * (y_centered ** 2)))
    denom = float(np.sqrt(x_var * y_var))
    if denom <= 1e-12:
        return 0.0
    cov = float(np.sum(w_norm * x_centered * y_centered))
    return abs(cov / denom)


def select_local_features(
    neighborhood: LocalNeighborhood,
    global_importances: pd.Series | None = None,
    max_features: int = 4,
) -> list[str]:
    """Select the top locally influential numerical features for pattern projection."""
    scores: list[tuple[float, float, str]] = []
    for feat_name in NUMERICAL_FEATURES:
        col_vals = neighborhood.samples[feat_name].to_numpy(dtype=float)
        if float(np.std(col_vals)) <= 1e-12:
            continue
        local_corr = _weighted_abs_correlation(
            col_vals,
            neighborhood.pseudo_probs,
            neighborhood.weights,
        )
        global_imp = (
            float(global_importances.get(feat_name, 0.0))
            if global_importances is not None
            else 0.0
        )
        scores.append((local_corr, global_imp, feat_name))

    scores.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scores[:max_features]]


def _discretize_feature_quantiles(
    values: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Discretize numerical values into local quantile bins and return bin indices and edges."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) < 2:
        edges = np.array([float(values[0]), float(values[0])], dtype=float)
        return np.zeros(len(values), dtype=int), edges

    n_intervals = len(edges) - 1
    bin_indices = np.searchsorted(edges, values, side="right") - 1
    bin_indices = np.clip(bin_indices, 0, n_intervals - 1)
    return bin_indices.astype(int), edges.astype(float)


def build_interval_pattern_structure(
    neighborhood: LocalNeighborhood,
    global_importances: pd.Series | None = None,
    max_features: int = 4,
    n_bins: int = 4,
) -> IntervalPatternStructure:
    """Build a projected interval pattern structure on G_x = {x} U N(x)."""
    selected_features = select_local_features(
        neighborhood=neighborhood,
        global_importances=global_importances,
        max_features=max_features,
    )
    if not selected_features:
        raise ValueError("No non-constant numerical features available in neighborhood.")

    instance_df = pd.DataFrame([neighborhood.instance.to_dict()])
    all_objects = pd.concat([instance_df, neighborhood.samples], ignore_index=True)

    edges_list: list[np.ndarray] = []
    bins_columns: list[np.ndarray] = []
    n_bins_per_feature: list[int] = []

    for feat_name in selected_features:
        vals = all_objects[feat_name].to_numpy(dtype=float)
        bin_indices, edges = _discretize_feature_quantiles(vals, n_bins=n_bins)
        edges_list.append(edges)
        bins_columns.append(bin_indices)
        n_bins_per_feature.append(max(1, len(edges) - 1))

    object_bins = np.column_stack(bins_columns)
    neighbor_indices = np.arange(1, len(all_objects), dtype=int)

    return IntervalPatternStructure(
        feature_names=selected_features,
        edges=edges_list,
        n_bins_per_feature=n_bins_per_feature,
        object_bins=object_bins,
        fixed_conditions={"type": str(neighborhood.instance["type"])},
        instance_index=0,
        neighbor_indices=neighbor_indices,
    )
