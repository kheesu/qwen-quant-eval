"""Seed-level variance summary (pure stdlib)."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict


class SeedVarianceReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    n_seeds: int
    per_seed_mean: dict[str, float]
    grand_mean: float | None
    between_seed_variance: float | None  # variance of the per-seed means


def seed_variance(values_by_seed: Mapping[str, Sequence[float]]) -> SeedVarianceReport:
    per_seed_mean = {
        str(seed): statistics.fmean(vals) for seed, vals in values_by_seed.items() if vals
    }
    means = list(per_seed_mean.values())
    grand = statistics.fmean(means) if means else None
    between = statistics.variance(means) if len(means) >= 2 else None
    return SeedVarianceReport(
        n_seeds=len(per_seed_mean),
        per_seed_mean=per_seed_mean,
        grand_mean=grand,
        between_seed_variance=between,
    )
