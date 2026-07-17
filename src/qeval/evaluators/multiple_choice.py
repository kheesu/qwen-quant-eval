"""Multiple-choice scoring (evaluation suite spec section 8.1). Expects
``example.choices`` (the option list) and ``example.expected["choice_index"]``
(0-based index of the correct option).
"""

from __future__ import annotations

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse
from qeval.scoring.answer_extraction import extract_letter_answer


class MultipleChoiceEvaluator:
    evaluator_id = "multiple_choice"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="multiple_choice_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        if not example.choices or example.expected.get("choice_index") is None:
            return [
                EvaluatorOutput(
                    metric="multiple_choice_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_choices_or_expected_index"},
                )
            ]
        letter = extract_letter_answer(response.text, len(example.choices))
        if letter is None:
            return [
                EvaluatorOutput(
                    metric="multiple_choice_correct",
                    value=0.0,
                    unit="proportion",
                    metadata={"parse_valid": False, "reason": "no_letter_answer_found"},
                )
            ]
        expected_letter = chr(ord("A") + int(example.expected["choice_index"]))
        return [
            EvaluatorOutput(
                metric="multiple_choice_correct",
                value=1.0 if letter == expected_letter else 0.0,
                unit="proportion",
                metadata={
                    "parse_valid": True,
                    "parsed_letter": letter,
                    "expected_letter": expected_letter,
                },
            )
        ]
