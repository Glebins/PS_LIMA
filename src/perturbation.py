"""Domain-aware local neighborhood generation strategies and black-box pseudo-labeling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import DatasetSplit, FEATURE_COLUMNS, NUMERICAL_FEATURES

SUPPORTED_PERTURBATION_STRATEGIES: tuple[str, ...] = (
    "gaussian_type",
    "gaussian_global",
    "local_quantile",
    "nn_interpolation",
)


@dataclass
class LocalNeighborhood:
    """Container for a local neighborhood around one explained test instance."""

    instance: pd.Series
    samples: pd.DataFrame
    pseudo_labels: np.ndarray
    pseudo_probs: np.ndarray
    weights: np.ndarray
    distances: np.ndarray
    target_class: int
    target_prob: float
    noise_scale: float
    kernel_width: float
    so2_clamped_count: int
    strategy: str = "gaussian_type"
    weighted: bool = True


def compute_proximity_weights(
    distances: np.ndarray,
    kernel_width: float,
) -> np.ndarray:
    """Compute exponential LIME proximity weights pi_x(z) = exp(-d^2 / sigma^2)."""
    if kernel_width <= 0:
        raise ValueError("kernel_width must be positive.")
    return np.exp(-(distances ** 2) / (kernel_width ** 2))


def _resolve_scaled_noise_stds(
    wine_type: str,
    split: DatasetSplit,
    use_type_conditional_std: bool,
) -> np.ndarray:
    """Compute per-feature noise standard deviations in standardized feature space."""
    global_scales = np.asarray(split.scaler.scale_, dtype=float)
    if not use_type_conditional_std or wine_type not in split.type_feature_stds:
        return np.ones_like(global_scales)

    type_stds = np.array(
        [split.type_feature_stds[wine_type][col] for col in NUMERICAL_FEATURES],
        dtype=float,
    )
    return np.where(global_scales > 0, type_stds / global_scales, 1.0)


def _clip_to_training_bounds(
    values: np.ndarray,
    feature_bounds: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Clip perturbed numerical values to the min/max bounds of the training split."""
    lower = np.array([feature_bounds[col][0] for col in NUMERICAL_FEATURES], dtype=float)
    upper = np.array([feature_bounds[col][1] for col in NUMERICAL_FEATURES], dtype=float)
    return np.clip(values, lower, upper)


def _enforce_sulfur_dioxide_invariant(
    df_samples: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Enforce physical constraint free sulfur dioxide <= total sulfur dioxide."""
    free_col = "free sulfur dioxide"
    total_col = "total sulfur dioxide"
    violated_mask = df_samples[free_col] > df_samples[total_col]
    clamped_count = int(violated_mask.sum())
    if clamped_count > 0:
        df_samples = df_samples.copy()
        df_samples[free_col] = np.minimum(df_samples[free_col], df_samples[total_col])
    return df_samples, clamped_count


def _sample_gaussian_raw(
    x_scaled: np.ndarray,
    wine_type: str,
    split: DatasetSplit,
    n_samples: int,
    noise_scale: float,
    use_type_conditional_std: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate Gaussian perturbations in standardized space and map back to raw space."""
    scaled_stds = _resolve_scaled_noise_stds(
        wine_type=wine_type,
        split=split,
        use_type_conditional_std=use_type_conditional_std,
    )
    noise = rng.normal(
        loc=0.0,
        scale=noise_scale * scaled_stds,
        size=(n_samples, len(NUMERICAL_FEATURES)),
    )
    return split.scaler.inverse_transform(x_scaled + noise)


def _sample_local_quantile_raw(
    instance: pd.Series,
    wine_type: str,
    split: DatasetSplit,
    n_samples: int,
    noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample each numerical feature within a local empirical quantile window around x."""
    type_mask = split.X_train["type"] == wine_type
    train_subset = split.X_train.loc[type_mask, NUMERICAL_FEATURES]
    if train_subset.empty:
        train_subset = split.X_train[NUMERICAL_FEATURES]

    half_window = float(np.clip(0.40 * noise_scale, 0.05, 0.45))
    columns: list[np.ndarray] = []

    for col in NUMERICAL_FEATURES:
        col_train = np.sort(train_subset[col].to_numpy(dtype=float))
        x_val = float(instance[col])
        rank = float(np.searchsorted(col_train, x_val, side="left")) / max(1, len(col_train))
        q_low = max(0.0, rank - half_window)
        q_high = min(1.0, rank + half_window)
        u = rng.uniform(q_low, q_high, size=n_samples)
        columns.append(np.quantile(col_train, u))

    return np.column_stack(columns)


def _sample_nn_interpolation_raw(
    instance: pd.Series,
    x_scaled: np.ndarray,
    wine_type: str,
    split: DatasetSplit,
    n_samples: int,
    noise_scale: float,
    rng: np.random.Generator,
    k_neighbors: int = 30,
) -> np.ndarray:
    """Generate neighbors by interpolating between x and its k nearest same-type training wines."""
    type_mask = split.X_train["type"] == wine_type
    train_subset = split.X_train.loc[type_mask, NUMERICAL_FEATURES]
    if train_subset.empty:
        train_subset = split.X_train[NUMERICAL_FEATURES]

    train_raw = train_subset.to_numpy(dtype=float)
    train_scaled = split.scaler.transform(train_subset)
    dists = np.linalg.norm(train_scaled - x_scaled, axis=1)

    k = min(k_neighbors, len(train_raw))
    nn_indices = np.argpartition(dists, k - 1)[:k]
    chosen_rows = train_raw[rng.choice(nn_indices, size=n_samples, replace=True)]

    x_raw = instance[NUMERICAL_FEATURES].to_numpy(dtype=float)
    max_alpha = float(np.clip(2.0 * noise_scale, 0.1, 1.0))
    alphas = rng.uniform(0.0, max_alpha, size=(n_samples, 1))
    return x_raw + alphas * (chosen_rows - x_raw)


def generate_local_neighborhood(
    instance: pd.Series,
    model: Pipeline,
    split: DatasetSplit,
    n_samples: int = 250,
    noise_scale: float = 0.40,
    kernel_width: float | None = None,
    use_type_conditional_std: bool = True,
    strategy: str = "gaussian_type",
    use_weights: bool = True,
    random_state: int = 42,
) -> LocalNeighborhood:
    """Generate domain-aware perturbed neighbors around instance and query black-box labels."""
    if strategy not in SUPPORTED_PERTURBATION_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy '{strategy}'. Expected one of {SUPPORTED_PERTURBATION_STRATEGIES}."
        )

    rng = np.random.default_rng(random_state)
    wine_type = str(instance["type"])

    x_num_df = pd.DataFrame([instance[NUMERICAL_FEATURES].to_dict()])
    x_scaled = split.scaler.transform(x_num_df)[0]

    if strategy == "gaussian_type":
        perturbed_raw = _sample_gaussian_raw(
            x_scaled=x_scaled,
            wine_type=wine_type,
            split=split,
            n_samples=n_samples,
            noise_scale=noise_scale,
            use_type_conditional_std=use_type_conditional_std,
            rng=rng,
        )
    elif strategy == "gaussian_global":
        perturbed_raw = _sample_gaussian_raw(
            x_scaled=x_scaled,
            wine_type=wine_type,
            split=split,
            n_samples=n_samples,
            noise_scale=noise_scale,
            use_type_conditional_std=False,
            rng=rng,
        )
    elif strategy == "local_quantile":
        perturbed_raw = _sample_local_quantile_raw(
            instance=instance,
            wine_type=wine_type,
            split=split,
            n_samples=n_samples,
            noise_scale=noise_scale,
            rng=rng,
        )
    else:
        perturbed_raw = _sample_nn_interpolation_raw(
            instance=instance,
            x_scaled=x_scaled,
            wine_type=wine_type,
            split=split,
            n_samples=n_samples,
            noise_scale=noise_scale,
            rng=rng,
        )

    perturbed_clipped = _clip_to_training_bounds(perturbed_raw, split.feature_bounds)
    samples_df = pd.DataFrame(perturbed_clipped, columns=NUMERICAL_FEATURES)
    samples_df.insert(0, "type", wine_type)
    samples_df = samples_df[FEATURE_COLUMNS]
    samples_df, clamped_count = _enforce_sulfur_dioxide_invariant(samples_df)

    # Recompute standardized distances after clipping and domain repair.
    repaired_scaled = split.scaler.transform(samples_df[NUMERICAL_FEATURES])
    distances = np.linalg.norm(repaired_scaled - x_scaled, axis=1)

    sigma = (
        float(kernel_width)
        if kernel_width is not None
        else 0.75 * float(np.sqrt(len(NUMERICAL_FEATURES)))
    )
    weights = (
        compute_proximity_weights(distances, kernel_width=sigma)
        if use_weights
        else np.ones(n_samples, dtype=float)
    )

    instance_df = pd.DataFrame([instance[FEATURE_COLUMNS].to_dict()])
    target_class = int(model.predict(instance_df)[0])
    target_prob = float(model.predict_proba(instance_df)[0, 1])

    pseudo_labels = model.predict(samples_df).astype(int)
    pseudo_probs = model.predict_proba(samples_df)[:, 1].astype(float)

    return LocalNeighborhood(
        instance=instance[FEATURE_COLUMNS].copy(),
        samples=samples_df,
        pseudo_labels=pseudo_labels,
        pseudo_probs=pseudo_probs,
        weights=weights,
        distances=distances,
        target_class=target_class,
        target_prob=target_prob,
        noise_scale=noise_scale,
        kernel_width=sigma,
        so2_clamped_count=clamped_count,
        strategy=strategy,
        weighted=use_weights,
    )
