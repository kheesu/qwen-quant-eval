"""Exact-binomial McNemar test for paired binary outcomes (pure stdlib)."""

from __future__ import annotations

import math


def mcnemar_exact(only_reference_correct: int, only_comparison_correct: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts (pairs
    where exactly one of reference/comparison was correct). Uses the exact
    binomial with p=0.5 — appropriate for the small paired samples typical of a
    quant comparison, where the chi-square approximation is unreliable."""
    b = only_reference_correct
    c = only_comparison_correct
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = math.fsum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def discordant_counts(
    reference: list[float], comparison: list[float], threshold: float = 0.5
) -> tuple[int, int, int, int]:
    """Return (both_correct, only_reference, only_comparison, both_wrong) for
    paired binary outcomes, thresholding each value at ``threshold``."""
    both = only_ref = only_cmp = neither = 0
    for r, c in zip(reference, comparison, strict=True):
        rc = r >= threshold
        cc = c >= threshold
        if rc and cc:
            both += 1
        elif rc and not cc:
            only_ref += 1
        elif cc and not rc:
            only_cmp += 1
        else:
            neither += 1
    return both, only_ref, only_cmp, neither
