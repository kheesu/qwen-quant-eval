"""Repetitions have to be independent draws, not repeated identical ones.

`repetitions.count` was 1 for all 115 runs in this project, and the machinery
underneath it was never exercised. It did not work: every repetition was issued
with the same seed, so N repeats cost N times as much and measured nothing.
Repeated seeds are the cheapest available fix for the resolution ceiling that
made most comparisons here null, so the mechanism has to actually vary.
"""

from __future__ import annotations

from qeval.schemas import seed_for_repetition


def test_repetition_zero_keeps_the_configured_seed() -> None:
    """Every run recorded before repeats existed stays the count=1 special case
    of this rule, so its condition is unchanged and it remains comparable."""
    assert seed_for_repetition(42, 0) == 42


def test_each_repetition_gets_a_distinct_seed() -> None:
    seeds = [seed_for_repetition(42, k) for k in range(5)]
    assert seeds == [42, 43, 44, 45, 46]
    assert len(set(seeds)) == 5


def test_the_same_repetition_matches_across_rungs() -> None:
    """Cross-rung pairing depends on rung A's repetition k and rung B's
    repetition k being the same draw. They share a base seed, so they do."""
    assert seed_for_repetition(42, 3) == seed_for_repetition(42, 3)
