"""Effect sizes and multiple-comparison correction (pure stdlib)."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


def cohens_d_paired(deltas: Sequence[float]) -> float | None:
    """Paired Cohen's d: mean(delta) / sd(delta). None if <2 points or sd==0."""
    if len(deltas) < 2:
        return None
    sd = statistics.stdev(deltas)
    if sd == 0:
        return None
    return (math.fsum(deltas) / len(deltas)) / sd


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for the difference between two proportions."""
    phi1 = 2 * math.asin(math.sqrt(max(0.0, min(1.0, p1))))
    phi2 = 2 * math.asin(math.sqrt(max(0.0, min(1.0, p2))))
    return phi1 - phi2


def holm_bonferroni(pvalues: Sequence[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values, returned in the input order
    and enforced monotonic (each ≥ the previous in ascending order), capped at 1."""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * pvalues[idx])
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted
