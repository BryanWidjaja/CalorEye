from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from caloreye.contracts import CONFIDENCE_LEVEL
from caloreye.evalx.metrics import wilson_interval

DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 0


@dataclass(frozen=True)
class BootstrapOptions:
    resamples: int = DEFAULT_RESAMPLES
    seed: int = DEFAULT_SEED
    confidence: float = CONFIDENCE_LEVEL


def wilson_lower_bound(
        successes: float,
        total: float,
        confidence: float = CONFIDENCE_LEVEL
    ) -> float:
    if total <= 0:
        return 0.0

    z_value = NormalDist().inv_cdf(confidence)
    lower, _ = wilson_interval(successes, total, z_value)

    return float(lower)


def kish_effective_n(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    squared_sum = float(np.sum(weights ** 2))

    if squared_sum <= 0.0:
        return 0.0

    total = float(np.sum(weights))

    return total * total / squared_sum


def weighted_wilson_lower_bound(
        correct: np.ndarray,
        weights: np.ndarray,
        confidence: float = CONFIDENCE_LEVEL
    ) -> tuple[float, float, float]:
    correct = np.asarray(correct, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weight_total = float(np.sum(weights))

    if weight_total <= 0.0:
        return 0.0, 0.0, 0.0

    precision = float(np.sum(weights * correct)) / weight_total
    n_eff = kish_effective_n(weights)
    lower = wilson_lower_bound(precision * n_eff, n_eff, confidence)

    return precision, n_eff, lower


def draw_statistic(
        values: np.ndarray,
        members: list[np.ndarray],
        generator: np.random.Generator,
        statistic
    ) -> float:
    drawn = generator.integers(0, len(members), size=len(members))
    indices = np.concatenate([members[group_index] for group_index in drawn])

    return float(statistic(values[indices]))


def read_bootstrap_options(options: dict) -> BootstrapOptions:
    allowed = BootstrapOptions.__dataclass_fields__.keys()
    unknown = sorted(set(options) - set(allowed))

    if unknown:
        raise TypeError(f"expected options {sorted(allowed)}, found unknown {unknown}")

    return BootstrapOptions(**options)


def cluster_bootstrap_interval(
        values: np.ndarray,
        groups: np.ndarray,
        statistic,
        **options
    ) -> tuple[float, float]:
    settings = read_bootstrap_options(options)
    values = np.asarray(values)
    groups = np.asarray(groups)

    if len(values) != len(groups):
        raise ValueError(f"expected one group per value, found {len(values)} and {len(groups)}")

    if len(values) == 0:
        raise ValueError("expected at least one value, found none")

    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == group_index) for group_index in range(inverse.max() + 1)]
    generator = np.random.default_rng(settings.seed)
    statistics = [
        draw_statistic(values, members, generator, statistic)
        for resample_index in range(settings.resamples)
    ]
    tail = (1.0 - settings.confidence) / 2.0
    low, high = np.quantile(statistics, [tail, 1.0 - tail])

    return float(low), float(high)
