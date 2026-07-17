from qeval.evaluators.code_execution import CodeExecutionEvaluator
from qeval.evaluators.math_answer import MathAnswerEvaluator
from qeval.evaluators.multiple_choice import MultipleChoiceEvaluator
from qeval.schemas import Example, GenerationResponse


def _response(text: str) -> GenerationResponse:
    return GenerationResponse(
        request_id="r1",
        text=text,
        started_at="2026-01-01T00:00:00.000Z",
        completed_at="2026-01-01T00:00:00.100Z",
        latency_seconds=0.1,
    )


def test_multiple_choice_evaluator_correct() -> None:
    example = Example(id="e1", choices=["Osaka", "Tokyo", "Kyoto"], expected={"choice_index": 1})
    result = MultipleChoiceEvaluator().evaluate(example, _response("Final answer: B"))
    assert result[0].value == 1.0


def test_multiple_choice_evaluator_incorrect() -> None:
    example = Example(id="e1", choices=["Osaka", "Tokyo", "Kyoto"], expected={"choice_index": 1})
    result = MultipleChoiceEvaluator().evaluate(example, _response("Final answer: A"))
    assert result[0].value == 0.0


def test_multiple_choice_evaluator_no_choices_is_none() -> None:
    example = Example(id="e1")
    result = MultipleChoiceEvaluator().evaluate(example, _response("Final answer: A"))
    assert result[0].value is None


def test_math_answer_evaluator_boxed() -> None:
    example = Example(id="e1", expected={"numeric_answer": 42})
    result = MathAnswerEvaluator().evaluate(example, _response(r"work \boxed{42}"))
    assert result[0].value == 1.0


def test_math_answer_evaluator_wrong() -> None:
    example = Example(id="e1", expected={"numeric_answer": 42})
    result = MathAnswerEvaluator().evaluate(example, _response("Final answer: 41"))
    assert result[0].value == 0.0


def test_code_execution_evaluator_perfect() -> None:
    example = Example(id="e1", expected={"program_tests": ["assert add(2, 3) == 5"]})
    result = CodeExecutionEvaluator().evaluate(
        example, _response("def add(a, b):\n    return a + b")
    )
    assert result[0].value == 1.0


def test_code_execution_evaluator_partial_credit() -> None:
    example = Example(
        id="e1",
        expected={"program_tests": ["assert add(2, 3) == 5", "assert add(1, 1) == 3"]},
    )
    result = CodeExecutionEvaluator().evaluate(
        example, _response("def add(a, b):\n    return a + b")
    )
    assert result[0].value == 0.5
    assert result[0].metadata["failure_category"] == "test_failure"


def test_code_execution_evaluator_no_tests_is_none() -> None:
    example = Example(id="e1")
    result = CodeExecutionEvaluator().evaluate(example, _response("def add(a, b): return a+b"))
    assert result[0].value is None
