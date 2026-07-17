"""Hand-computed checks for the pure fidelity math (stdlib only)."""

from __future__ import annotations

import math

import pytest

from qeval.fidelity.math import (
    mean_logprob,
    perplexity_from_logprobs,
    rank_of,
    topk_overlap,
    topk_truncated_kl,
)


def test_rank_of() -> None:
    assert rank_of(7, [3, 7, 1]) == 1
    assert rank_of(9, [3, 7, 1]) is None


def test_topk_overlap() -> None:
    assert topk_overlap([1, 2, 3, 4], [3, 4, 5, 6]) == 0.5
    assert topk_overlap([1, 2], [1, 2]) == 1.0
    assert topk_overlap([1, 2], [3, 4]) == 0.0
    assert topk_overlap([], [1]) == 0.0


def test_topk_truncated_kl_identical_is_zero() -> None:
    ids = [1, 2, 3]
    lps = [math.log(0.5), math.log(0.3), math.log(0.2)]
    kl = topk_truncated_kl(ids, lps, ids, lps)
    assert kl is not None and abs(kl) < 1e-12


def test_topk_truncated_kl_disjoint_is_none() -> None:
    assert topk_truncated_kl([1, 2], [math.log(0.5)] * 2, [3, 4], [math.log(0.5)] * 2) is None


def test_topk_truncated_kl_hand_value() -> None:
    # Shared ids {1,2}. ref p (renormalized over shared) = [0.5,0.5];
    # cand renormalized = [0.75, 0.25]. KL = 0.5*ln(0.5/0.75) + 0.5*ln(0.5/0.25).
    ref = topk_truncated_kl(
        [1, 2], [math.log(0.5), math.log(0.5)], [1, 2], [math.log(0.75), math.log(0.25)]
    )
    expected = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    assert ref is not None and abs(ref - expected) < 1e-12


def test_perplexity() -> None:
    # Two tokens each with prob 0.5 -> mean logprob -ln2 -> perplexity 2.
    assert abs(perplexity_from_logprobs([math.log(0.5), math.log(0.5)]) - 2.0) < 1e-12
    with pytest.raises(ValueError):
        mean_logprob([])
