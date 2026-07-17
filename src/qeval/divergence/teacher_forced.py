"""Teacher-forced divergence (evaluation suite spec section 13.1).

This module defines the interface only. Computing per-position log-probabilities
against a reference model needs a direct-logit path that the OpenAI-compatible
serving API this repository uses elsewhere doesn't expose — a llama.cpp- or
vLLM-specific offline path would be required, and neither has been validated
here (see AGENTS.md, "honesty about validation status"). Implement a concrete
``LogitProvider`` only after checking the runtime and storage cost on real
hardware, per the spec's own caution: "Extend only after validating runtime
and storage requirements."
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class LogitTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    positions: list[int]
    reference_token_logprob: list[float]
    bf16_selected_token_rank: list[int]
    top1_token_id: list[int]
    topk_token_ids: list[list[int]] = Field(default_factory=list)
    topk_logits: list[list[float]] = Field(default_factory=list)
    kl_divergence_vs_bf16: list[float | None] = Field(default_factory=list)
    topk_overlap: list[float | None] = Field(default_factory=list)


class LogitProvider(Protocol):
    def score_tokens(self, token_ids: Sequence[int], positions: Sequence[int]) -> LogitTrace: ...


REQUIRED_POSITIONS: list[int] = [512, 2048, 8192, 16384, 32768]
