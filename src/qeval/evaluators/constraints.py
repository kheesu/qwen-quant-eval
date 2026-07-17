"""Constraint-following evaluator for the custom CJK instruction subset
(evaluation suite spec section 9.3). Expects
``example.expected["constraints"]``: a list of ``{"type": ..., ...params}``
dicts, each checked objectively — never by LLM judging.
"""

from __future__ import annotations

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse
from qeval.scoring.constraints import check_all_constraints


class ConstraintsEvaluator:
    evaluator_id = "constraints"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="constraints_all_satisfied",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        constraints = example.expected.get("constraints")
        if not constraints:
            return [
                EvaluatorOutput(
                    metric="constraints_all_satisfied",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_constraints"},
                )
            ]
        results = check_all_constraints(response.text, constraints)
        all_passed = all(r.passed for r in results)
        return [
            EvaluatorOutput(
                metric="constraints_all_satisfied",
                value=1.0 if all_passed else 0.0,
                unit="proportion",
                metadata={
                    "per_constraint": [
                        {"type": r.constraint_type, "passed": r.passed, "detail": r.detail}
                        for r in results
                    ]
                },
            )
        ]
