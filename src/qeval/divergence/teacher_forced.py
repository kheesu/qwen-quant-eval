"""Teacher-forced divergence (project map 7.1 / evaluation suite spec 13.1).

A concrete ``LogitProvider`` is now implemented in ``qeval.fidelity.providers``
against the vLLM/llama.cpp HTTP APIs (top-k logprobs only — see the honest
metric naming below). It has NOT been validated on real engine hardware: every
artifact produced records ``validated_on_hardware: false`` and the CLI warns
before running.

Metric-naming honesty: an HTTP serving API returns only the *top-k* logprobs
per position, so:
  * ``reference_token_logprob`` / ``selected_token_rank`` are None at a position
    when the scored token fell outside the returned top-k;
  * KL is reported as ``topk_truncated_kl_vs_reference`` (restricted to the
    shared top-k support), never as a full-distribution ``kl_divergence_vs_bf16``
    — that field stays reserved for a future direct-logit offline backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from qeval.errors import ConfigError
from qeval.fidelity.math import topk_overlap, topk_truncated_kl


class LogitTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    positions: list[int]
    token_ids: list[int] = Field(default_factory=list)
    top_k: int = 0
    # Per-position; None where the scored token was outside the returned top-k.
    reference_token_logprob: list[float | None] = Field(default_factory=list)
    bf16_selected_token_rank: list[int | None] = Field(default_factory=list)
    top1_token_id: list[int] = Field(default_factory=list)
    topk_token_ids: list[list[int]] = Field(default_factory=list)
    topk_logprobs: list[list[float]] = Field(default_factory=list)
    # Reserved for a future full-distribution (direct-logit) backend — HTTP
    # providers never populate these (they cannot see the full distribution).
    topk_logits: list[list[float]] = Field(default_factory=list)
    kl_divergence_vs_bf16: list[float | None] = Field(default_factory=list)
    topk_overlap: list[float | None] = Field(default_factory=list)


class TokenizerProvider(Protocol):
    def tokenize(self, text: str) -> list[int]: ...


class LogitProvider(Protocol):
    def score_tokens(self, token_ids: Sequence[int], positions: Sequence[int]) -> LogitTrace: ...


class TraceArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    created_at: str
    engine: dict[str, Any]
    text_sha256: str
    top_k: int
    validated_on_hardware: Literal[False] = False
    trace: LogitTrace


class TraceComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    positions: list[int]
    top1_agreement: list[bool]
    topk_overlap: list[float | None]
    topk_truncated_kl: list[float | None]
    reference_rank_in_candidate: list[int | None]


def compare_traces(candidate: LogitTrace, reference: LogitTrace) -> TraceComparison:
    """Compare a candidate trace against a reference (BF16) trace. Fails closed
    if the two were not produced over the same positions/tokens/top_k — comparing
    mismatched traces would be meaningless."""
    if candidate.positions != reference.positions:
        raise ConfigError("cannot compare traces: positions differ")
    if candidate.token_ids != reference.token_ids:
        raise ConfigError("cannot compare traces: scored token_ids differ")
    if candidate.top_k != reference.top_k:
        raise ConfigError("cannot compare traces: top_k differs")

    n = len(reference.positions)
    top1_agreement: list[bool] = []
    overlaps: list[float | None] = []
    kls: list[float | None] = []
    ref_rank_in_cand: list[int | None] = []
    for i in range(n):
        ref_top1 = reference.top1_token_id[i] if i < len(reference.top1_token_id) else None
        cand_top1 = candidate.top1_token_id[i] if i < len(candidate.top1_token_id) else None
        top1_agreement.append(ref_top1 is not None and ref_top1 == cand_top1)

        ref_ids = reference.topk_token_ids[i] if i < len(reference.topk_token_ids) else []
        cand_ids = candidate.topk_token_ids[i] if i < len(candidate.topk_token_ids) else []
        overlaps.append(topk_overlap(ref_ids, cand_ids) if ref_ids else None)

        ref_lp = reference.topk_logprobs[i] if i < len(reference.topk_logprobs) else []
        cand_lp = candidate.topk_logprobs[i] if i < len(candidate.topk_logprobs) else []
        if ref_ids and cand_ids:
            kls.append(topk_truncated_kl(ref_ids, ref_lp, cand_ids, cand_lp))
        else:
            kls.append(None)

        # Where does the reference's argmax token rank inside the candidate top-k?
        if ref_top1 is not None and cand_ids:
            ref_rank_in_cand.append(
                next((j for j, t in enumerate(cand_ids) if t == ref_top1), None)
            )
        else:
            ref_rank_in_cand.append(None)

    return TraceComparison(
        positions=list(reference.positions),
        top1_agreement=top1_agreement,
        topk_overlap=overlaps,
        topk_truncated_kl=kls,
        reference_rank_in_candidate=ref_rank_in_cand,
    )


REQUIRED_POSITIONS: list[int] = [512, 2048, 8192, 16384, 32768]
