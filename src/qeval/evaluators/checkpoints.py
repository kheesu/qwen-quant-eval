"""Checkpoint validator for long-generation tasks (evaluation suite spec
section 13.3): compares the full response against a canonical expected
sequence and reports the earliest point of divergence, reusing the free-
running divergence utilities (section 13.2) rather than duplicating them.
"""

from __future__ import annotations

from qeval.divergence.free_running import longest_common_prefix_tokens
from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse


class PrefixCheckpointEvaluator:
    evaluator_id = "prefix_checkpoint"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="prefix_checkpoint_match_ratio",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        expected = example.expected.get("answer")
        if expected is None:
            return [
                EvaluatorOutput(
                    metric="prefix_checkpoint_match_ratio",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_expected_answer"},
                )
            ]
        divergence = longest_common_prefix_tokens(response.text, str(expected))
        return [
            EvaluatorOutput(
                metric="prefix_checkpoint_match_ratio",
                value=divergence.match_ratio,
                unit="proportion",
                metadata={
                    "common_prefix_tokens": divergence.common_prefix_len,
                    "total_tokens": divergence.total_len,
                    "first_divergent_token_index": divergence.first_divergent_index,
                },
            )
        ]
