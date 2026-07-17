"""Teacher-forced perplexity over a text slice (project map 7.1, 10).

Perplexity = exp(-mean natural-log-prob of each token given its prefix). Uses a
LogitProvider that also tokenizes. On a top-k-only engine (llama.cpp) some
tokens fall outside the returned top-k and have no logprob; ``coverage`` reports
the fraction that were scorable, and perplexity is computed over the scored
tokens only. ``--min-coverage`` lets the CLI fail closed when coverage is too
low to trust.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from qeval.divergence.teacher_forced import LogitTrace
from qeval.fidelity.math import perplexity_from_logprobs


class ScoringProvider(Protocol):
    def tokenize(self, text: str) -> list[int]: ...
    def score_tokens(self, token_ids: Sequence[int], positions: Sequence[int]) -> LogitTrace: ...


class PerplexityExample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    text: str


class PerplexityExampleResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str
    token_count: int
    scored_token_count: int
    coverage: float
    mean_logprob: float | None
    perplexity: float | None


class PerplexityReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    slice_id: str
    corpus_path: str
    corpus_sha256: str
    engine: dict[str, Any]
    top_k: int
    validated_on_hardware: Literal[False] = False
    examples: list[PerplexityExampleResult] = Field(default_factory=list)
    aggregate_perplexity: float | None = None


def _score_one(provider: ScoringProvider, text: str) -> tuple[int, list[float]]:
    tokens = provider.tokenize(text)
    if len(tokens) < 2:
        return len(tokens), []
    positions = list(range(1, len(tokens)))  # position 0 has no prefix to condition on
    trace = provider.score_tokens(tokens, positions)
    scored = [lp for lp in trace.reference_token_logprob if lp is not None]
    return len(tokens), scored


def compute_slice_perplexity(
    provider: ScoringProvider,
    examples: list[PerplexityExample],
    *,
    slice_id: str,
    corpus_path: str,
    corpus_sha256: str,
    engine: dict[str, Any],
    top_k: int,
) -> PerplexityReport:
    results: list[PerplexityExampleResult] = []
    all_scored: list[float] = []
    for ex in examples:
        token_count, scored = _score_one(provider, ex.text)
        scorable = max(token_count - 1, 0)
        coverage = (len(scored) / scorable) if scorable else 0.0
        mean_lp = (sum(scored) / len(scored)) if scored else None
        ppl = perplexity_from_logprobs(scored) if scored else None
        all_scored.extend(scored)
        results.append(
            PerplexityExampleResult(
                example_id=ex.id,
                token_count=token_count,
                scored_token_count=len(scored),
                coverage=coverage,
                mean_logprob=mean_lp,
                perplexity=ppl,
            )
        )
    aggregate = perplexity_from_logprobs(all_scored) if all_scored else None
    return PerplexityReport(
        slice_id=slice_id,
        corpus_path=corpus_path,
        corpus_sha256=corpus_sha256,
        engine=engine,
        top_k=top_k,
        examples=results,
        aggregate_perplexity=aggregate,
    )
