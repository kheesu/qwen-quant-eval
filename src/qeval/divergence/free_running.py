"""Free-running divergence between two responses to the same prompt
(evaluation suite spec section 13.2). Pure functions — no engine, no
pydantic — reused both as a standalone comparison tool (BF16 vs quant
response) and as the scoring core for long-generation checkpoint validators
(spec 13.3), since "does this output match the canonical one, and if not,
where's the first divergence" is the same question either way.

Token alignment here is whitespace-based, not the real Qwen tokenizer — that
would need the actual tokenizer wired in (spec 13.2 calls for "the canonical
Qwen tokenizer"; not available in this repository yet, see AGENTS.md honesty
note). Treat token-level results as approximate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefixDivergence:
    common_prefix_len: int
    total_len: int
    match_ratio: float
    first_divergent_index: int | None  # None means one is a prefix of the other or they're equal


def _longest_common_prefix_len(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def longest_common_prefix_chars(a: str, b: str) -> PrefixDivergence:
    common = _longest_common_prefix_len(list(a), list(b))
    total = max(len(a), len(b))
    return PrefixDivergence(
        common_prefix_len=common,
        total_len=total,
        match_ratio=(common / total) if total else 1.0,
        first_divergent_index=common if common < min(len(a), len(b)) else None,
    )


def longest_common_prefix_tokens(a: str, b: str) -> PrefixDivergence:
    tokens_a, tokens_b = a.split(), b.split()
    common = _longest_common_prefix_len(tokens_a, tokens_b)
    total = max(len(tokens_a), len(tokens_b))
    return PrefixDivergence(
        common_prefix_len=common,
        total_len=total,
        match_ratio=(common / total) if total else 1.0,
        first_divergent_index=common if common < min(len(tokens_a), len(tokens_b)) else None,
    )


def first_token_mismatch(a: str, b: str) -> bool:
    """True if the very first token already differs — spec 13.2 is explicit
    that this must never be treated as an error on its own, only reported."""
    tokens_a, tokens_b = a.split(), b.split()
    if not tokens_a or not tokens_b:
        return tokens_a != tokens_b
    return tokens_a[0] != tokens_b[0]


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def first_sentence_divergence(a: str, b: str) -> int | None:
    """Index of the first sentence that differs between a and b, or None if
    one is a sentence-wise prefix of the other (or they're equal)."""
    sentences_a = _SENTENCE_SPLIT.split(a.strip())
    sentences_b = _SENTENCE_SPLIT.split(b.strip())
    for i, (sa, sb) in enumerate(zip(sentences_a, sentences_b, strict=False)):
        if sa != sb:
            return i
    return None


def final_answer_agreement(final_a: str, final_b: str) -> bool:
    return final_a.strip().lower() == final_b.strip().lower()
