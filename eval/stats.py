"""Bootstrap confidence intervals for mean scores and for paired differences."""

import random
import statistics

RESAMPLES = 10_000
SEED = 7


def mean_ci(values: list[float], level: float = 0.95) -> tuple[float, float, float]:
    """The mean and its bootstrap confidence interval."""
    return _bootstrap(values, level)


def paired_diff_ci(a: list[float], b: list[float], level: float = 0.95) -> tuple[float, float, float]:
    """The mean of `b - a` over the same queries, and its bootstrap confidence interval."""
    if len(a) != len(b):
        raise ValueError(f"paired lists differ in length: {len(a)} and {len(b)}")
    return _bootstrap([y - x for x, y in zip(a, b, strict=True)], level)


def _bootstrap(values: list[float], level: float) -> tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(SEED)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(RESAMPLES))
    low = means[int((1 - level) / 2 * RESAMPLES)]
    high = means[int((1 + level) / 2 * RESAMPLES) - 1]
    return statistics.fmean(values), low, high
