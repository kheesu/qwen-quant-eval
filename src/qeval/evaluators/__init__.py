"""Evaluator registry.

Evaluators are looked up by stable string id (as listed in
``evaluation.evaluators`` in an experiment config) and are independent of any
particular benchmark (spec section 16).
"""

from __future__ import annotations

from qeval.evaluators.base import Evaluator
from qeval.evaluators.checkpoints import PrefixCheckpointEvaluator
from qeval.evaluators.code_execution import CodeExecutionEvaluator
from qeval.evaluators.constraints import ConstraintsEvaluator
from qeval.evaluators.exact_match import ExactMatchEvaluator, NormalizedExactMatchEvaluator
from qeval.evaluators.json_schema import JSONParseValidityEvaluator, JSONSchemaValidityEvaluator
from qeval.evaluators.latency import LatencyEvaluator, TokenCountConsistencyEvaluator
from qeval.evaluators.math_answer import MathAnswerEvaluator
from qeval.evaluators.multiple_choice import MultipleChoiceEvaluator
from qeval.evaluators.retrieval import RetrievalEvaluator
from qeval.evaluators.tool_calls import ToolCallEvaluator

EVALUATOR_REGISTRY: dict[str, Evaluator] = {
    e.evaluator_id: e
    for e in (
        ExactMatchEvaluator(),
        NormalizedExactMatchEvaluator(),
        JSONParseValidityEvaluator(),
        JSONSchemaValidityEvaluator(),
        LatencyEvaluator(),
        TokenCountConsistencyEvaluator(),
        RetrievalEvaluator(),
        ConstraintsEvaluator(),
        PrefixCheckpointEvaluator(),
        MultipleChoiceEvaluator(),
        MathAnswerEvaluator(),
        CodeExecutionEvaluator(),
        ToolCallEvaluator(),
    )
}


def get_evaluator(evaluator_id: str) -> Evaluator:
    try:
        return EVALUATOR_REGISTRY[evaluator_id]
    except KeyError as exc:
        raise KeyError(
            f"unknown evaluator id '{evaluator_id}'; registered evaluators: "
            f"{sorted(EVALUATOR_REGISTRY)}"
        ) from exc
