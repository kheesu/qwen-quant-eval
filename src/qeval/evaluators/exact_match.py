"""Exact-match and normalized-exact-match evaluators."""

from __future__ import annotations

import unicodedata

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse


class ExactMatchEvaluator:
    evaluator_id = "exact_match"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="exact_match",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        expected = example.expected.get("answer")
        if expected is None:
            return [
                EvaluatorOutput(
                    metric="exact_match",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_expected_answer"},
                )
            ]
        matched = response.text.strip() == str(expected).strip()
        return [
            EvaluatorOutput(metric="exact_match", value=1.0 if matched else 0.0, unit="proportion")
        ]


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.strip().lower().split())


class NormalizedExactMatchEvaluator:
    evaluator_id = "normalized_exact_match"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="normalized_exact_match",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        expected = example.expected.get("answer")
        if expected is None:
            return [
                EvaluatorOutput(
                    metric="normalized_exact_match",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_expected_answer"},
                )
            ]
        matched = _normalize(response.text) == _normalize(str(expected))
        return [
            EvaluatorOutput(
                metric="normalized_exact_match", value=1.0 if matched else 0.0, unit="proportion"
            )
        ]
