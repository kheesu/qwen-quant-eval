"""Math answer-matching (evaluation suite spec section 8.3): boxed answers,
plain integers, or explanatory final lines, normalized before comparison.
Expects ``example.expected["numeric_answer"]``.
"""

from __future__ import annotations

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse
from qeval.scoring.answer_extraction import extract_integer_answer


class MathAnswerEvaluator:
    evaluator_id = "math_answer"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="math_answer_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        expected = example.expected.get("numeric_answer")
        if expected is None:
            return [
                EvaluatorOutput(
                    metric="math_answer_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_numeric_answer"},
                )
            ]
        parsed = extract_integer_answer(response.text)
        if parsed is None:
            return [
                EvaluatorOutput(
                    metric="math_answer_correct",
                    value=0.0,
                    unit="proportion",
                    metadata={"parse_valid": False, "reason": "no_integer_found"},
                )
            ]
        return [
            EvaluatorOutput(
                metric="math_answer_correct",
                value=1.0 if parsed == int(expected) else 0.0,
                unit="proportion",
                metadata={"parse_valid": True, "parsed_answer": parsed},
            )
        ]
