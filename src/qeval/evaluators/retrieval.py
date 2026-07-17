"""Long-context retrieval evaluator (evaluation suite spec section 12).
Expects ``example.expected["retrieval_targets"]``: a list of strings that
must all appear in the response, e.g. a passkey or a set of planted facts.
"""

from __future__ import annotations

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse
from qeval.scoring.retrieval import score_retrieval


class RetrievalEvaluator:
    evaluator_id = "retrieval"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="retrieval_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        targets = example.expected.get("retrieval_targets")
        if not targets:
            return [
                EvaluatorOutput(
                    metric="retrieval_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_retrieval_targets"},
                )
            ]
        score = score_retrieval(response.text, targets)
        return [
            EvaluatorOutput(
                metric="retrieval_correct",
                value=1.0 if score.all_found else 0.0,
                unit="proportion",
                metadata={
                    "found_count": score.found_count,
                    "expected_count": score.expected_count,
                    "missing": score.missing,
                },
            )
        ]
