"""Seeded percentile-bootstrap confidence intervals (pure stdlib)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict


class ConfidenceInterval(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    point: float
    low: float
    high: float
    n: int
    n_resamples: int
    alpha: float


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: Callable[[Sequence[float]], float] = _mean,
    seed: int = 0,
    n_resamples: int = 2000,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Percentile-bootstrap CI for ``statistic`` (default: the mean). Seeded, so
    the same inputs always give the same interval."""
    if not values:
        raise ValueError("bootstrap_ci requires at least one value")
    rng = random.Random(seed)
    n = len(values)
    point = statistic(values)
    stats: list[float] = []
    for _ in range(n_resamples):
        resample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(statistic(resample))
    stats.sort()
    return ConfidenceInterval(
        point=point,
        low=_percentile(stats, alpha / 2),
        high=_percentile(stats, 1 - alpha / 2),
        n=n,
        n_resamples=n_resamples,
        alpha=alpha,
    )
