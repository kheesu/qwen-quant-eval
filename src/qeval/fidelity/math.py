"""Pure fidelity math — stdlib only (no numpy in the core path, AGENTS.md).

The KL here is an explicit *top-k-truncated* approximation: an HTTP serving API
only exposes the top-k logprobs per position, so the residual probability mass
outside the intersection of the two top-k sets is unknown. We restrict both
distributions to the shared token ids and renormalize — the metric name says
"truncated" so this approximation is never mistaken for a full-distribution KL.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def rank_of(token_id: int, topk_ids: Sequence[int]) -> int | None:
    """0-based rank of ``token_id`` within a top-k id list, or None if absent
    (i.e. the token fell outside the returned top-k)."""
    for i, tid in enumerate(topk_ids):
        if tid == token_id:
            return i
    return None


def topk_overlap(ref_ids: Sequence[int], cand_ids: Sequence[int]) -> float:
    """Jaccard-style overlap of two top-k id sets: |intersection| / k, using the
    reference k. Returns 0.0 if the reference set is empty."""
    if not ref_ids:
        return 0.0
    inter = len(set(ref_ids) & set(cand_ids))
    return inter / len(set(ref_ids))


def topk_truncated_kl(
    ref_ids: Sequence[int],
    ref_logprobs: Sequence[float],
    cand_ids: Sequence[int],
    cand_logprobs: Sequence[float],
) -> float | None:
    """KL(ref || cand) restricted to the intersection of the two top-k id sets,
    each side renormalized over that intersection. Returns None if the
    intersection is empty (nothing comparable)."""
    ref = dict(zip(ref_ids, ref_logprobs, strict=True))
    cand = dict(zip(cand_ids, cand_logprobs, strict=True))
    shared = [tid for tid in ref_ids if tid in cand]
    if not shared:
        return None
    ref_p = [math.exp(ref[t]) for t in shared]
    cand_p = [math.exp(cand[t]) for t in shared]
    ref_z = math.fsum(ref_p)
    cand_z = math.fsum(cand_p)
    if ref_z <= 0.0 or cand_z <= 0.0:
        return None
    kl = 0.0
    for rp, cp in zip(ref_p, cand_p, strict=True):
        pr = rp / ref_z
        pc = cp / cand_z
        if pr > 0.0 and pc > 0.0:
            kl += pr * math.log(pr / pc)
    return kl


def mean_logprob(logprobs: Sequence[float]) -> float:
    if not logprobs:
        raise ValueError("mean_logprob requires at least one logprob")
    return math.fsum(logprobs) / len(logprobs)


def perplexity_from_logprobs(logprobs: Sequence[float]) -> float:
    """exp(-mean natural-log-prob). Perplexity of an empty sequence is
    undefined, so this raises rather than returning a misleading value."""
    return math.exp(-mean_logprob(logprobs))
