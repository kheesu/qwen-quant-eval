"""Tool-call evaluator (project map §10.1). Wraps the pure scorers in
qeval.scoring.tool_calls: it parses the actual calls out of the model's text
(JSON or BFCL Python-call syntax) and scores them against the expected calls.

Three expected shapes are supported, chosen by which key is present:
  * ``expected["tool_calls_possible"]`` — BFCL ground truth
    ``[{func_name: {param: [acceptable values]}}]`` (per-parameter acceptable
    value lists) -> score_tool_calls_possible.
  * ``expected["tool_calls"]`` — exact-match calls ``[{name, arguments}]``
    (e.g. deterministic reference tasks) -> score_tool_calls.
  * ``expected["tool_call_expected"]`` — a bool, for BFCL's relevance and
    irrelevance categories, which ship no ground truth and ask only whether the
    model should have called anything at all -> score_tool_call_relevance.

Reports overall correctness plus the sub-signals the map asks for (function vs.
argument correctness, extra/missing/repeated call counts), never collapsing to
a single flag.
"""

from __future__ import annotations

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse
from qeval.scoring.tool_calls import (
    ToolCallScore,
    parse_tool_calls,
    score_tool_call_relevance,
    score_tool_calls,
    score_tool_calls_possible,
)


class ToolCallEvaluator:
    evaluator_id = "tool_calls"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="tool_call_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]

        possible = example.expected.get("tool_calls_possible")
        exact = example.expected.get("tool_calls")
        # BFCL's relevance/irrelevance categories ship no ground truth: the whole
        # question is whether to call anything at all. Explicitly `is not None`
        # because the interesting case is False (should NOT call).
        should_call = example.expected.get("tool_call_expected")
        if possible is None and exact is None and should_call is None:
            return [
                EvaluatorOutput(
                    metric="tool_call_correct",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_expected_tool_calls"},
                )
            ]

        actual = parse_tool_calls(response.text)
        if possible is not None:
            score: ToolCallScore = score_tool_calls_possible(actual, possible)
        elif should_call is not None:
            score = score_tool_call_relevance(actual, bool(should_call))
        else:
            score = score_tool_calls(actual, exact or [])

        overall = (
            1.0
            if (score.syntax_valid and score.function_correct and score.arguments_correct)
            else 0.0
        )
        shared = {
            "parsed_call_count": len(actual),
            "syntax_valid": score.syntax_valid,
            "extra_calls": score.extra_calls,
            "missing_calls": score.missing_calls,
            "repeated_calls": score.repeated_calls,
            **score.detail,
        }
        return [
            EvaluatorOutput(
                metric="tool_call_correct", value=overall, unit="proportion", metadata=shared
            ),
            EvaluatorOutput(
                metric="tool_function_correct",
                value=1.0 if score.function_correct else 0.0,
                unit="proportion",
            ),
            EvaluatorOutput(
                metric="tool_arguments_correct",
                value=1.0 if score.arguments_correct else 0.0,
                unit="proportion",
            ),
            EvaluatorOutput(
                metric="tool_call_syntax_valid",
                value=1.0 if score.syntax_valid else 0.0,
                unit="boolean",
            ),
            EvaluatorOutput(
                metric="tool_calls_extra", value=float(score.extra_calls), unit="count"
            ),
            EvaluatorOutput(
                metric="tool_calls_missing", value=float(score.missing_calls), unit="count"
            ),
            EvaluatorOutput(
                metric="tool_calls_repeated", value=float(score.repeated_calls), unit="count"
            ),
        ]
