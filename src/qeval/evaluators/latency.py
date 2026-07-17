"""Performance-adjacent evaluators: latency and token-count consistency.

These report measurements, not correctness judgments — they never fail an
example, only annotate it (spec section 16: no undocumented composite scores).
"""

from __future__ import annotations

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse


class LatencyEvaluator:
    evaluator_id = "latency"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        outputs = [
            EvaluatorOutput(
                metric="latency_seconds", value=response.latency_seconds, unit="seconds"
            )
        ]
        if response.time_to_first_token_seconds is not None:
            outputs.append(
                EvaluatorOutput(
                    metric="time_to_first_token_seconds",
                    value=response.time_to_first_token_seconds,
                    unit="seconds",
                )
            )
        return outputs


class TokenCountConsistencyEvaluator:
    """Flags responses where the engine's reported completion length disagrees
    with a simple whitespace-token count of the returned text — a cheap sanity
    check that catches truncation or encoding bugs in an adapter."""

    evaluator_id = "token_count_consistency"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.completion_tokens is None:
            return [
                EvaluatorOutput(
                    metric="token_count_consistency",
                    value=None,
                    unit="boolean",
                    metadata={"reason": "engine_did_not_report_completion_tokens"},
                )
            ]
        whitespace_tokens = len(response.text.split())
        # Whitespace tokenization is not the model's tokenizer, so allow generous
        # slack rather than asserting exact equality.
        consistent = whitespace_tokens == 0 or response.completion_tokens >= max(
            1, whitespace_tokens // 3
        )
        return [
            EvaluatorOutput(
                metric="token_count_consistency",
                value=1.0 if consistent else 0.0,
                unit="boolean",
                metadata={
                    "completion_tokens": response.completion_tokens,
                    "whitespace_tokens": whitespace_tokens,
                },
            )
        ]
