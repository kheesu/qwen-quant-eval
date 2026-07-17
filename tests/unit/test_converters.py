"""Offline tests for the external-benchmark converters.

No network: each converter's pure map_row is exercised with representative
upstream rows, and the produced canonical Examples are validated and round-
tripped through their assigned evaluator. The live HF download is a separate,
network-gated step (`qeval benchmark prepare`).
"""

from __future__ import annotations

from qeval.evaluators import get_evaluator
from qeval.external.converters import (
    aime,
    evalplus,
    get_converter,
    gpqa,
    ifeval,
    mmlu_pro,
    processbench,
    registered_converters,
)
from qeval.schemas import Example, GenerationResponse


def _response(text: str) -> GenerationResponse:
    return GenerationResponse(
        request_id="r",
        engine_request_id=None,
        text=text,
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        started_at="2026-01-01T00:00:00.000Z",
        completed_at="2026-01-01T00:00:00.100Z",
        latency_seconds=0.1,
        content_hash="h",
    )


def _score(example_dict: dict, evaluator_id: str, text: str) -> float | None:
    example = Example.model_validate(example_dict)
    out = get_evaluator(evaluator_id).evaluate(example, _response(text))
    return out[0].value


def test_registry_has_all_expected_converters() -> None:
    assert set(registered_converters()) == {
        "mmlu-pro",
        "gpqa-diamond",
        "aime-2025",
        "humaneval-plus",
        "mbpp-plus",
        "processbench",
        "ifeval",
    }
    assert get_converter("mmlu-pro").hf_repo == "TIGER-Lab/MMLU-Pro"


def test_mmlu_pro_maps_and_scores() -> None:
    row = mmlu_pro.map_row(
        {
            "question": "2+2?",
            "options": ["3", "4", "5"],
            "answer_index": 1,
            "category": "math",
            "question_id": 7,
        }
    )
    assert row is not None
    Example.model_validate(row)
    assert row["expected"]["choice_index"] == 1
    # MultipleChoiceBenchmark asks for the letter; index 1 -> "B".
    assert _score(row, "multiple_choice", "Final answer: B") == 1.0
    assert _score(row, "multiple_choice", "Final answer: A") == 0.0


def test_gpqa_deterministic_shuffle_places_correct_answer() -> None:
    raw = {
        "Question": "What is the SI unit of force?",
        "Correct Answer": "newton",
        "Incorrect Answer 1": "joule",
        "Incorrect Answer 2": "watt",
        "Incorrect Answer 3": "pascal",
        "Record ID": "rec-1",
    }
    row = gpqa.map_row(raw)
    assert row is not None
    idx = row["expected"]["choice_index"]
    assert row["choices"][idx] == "newton"
    # Deterministic: same input -> same placement.
    assert gpqa.map_row(raw)["expected"]["choice_index"] == idx


def test_aime_maps_numeric_answer() -> None:
    row = aime.map_row({"id": "2025-I-1", "problem": "Compute 6*7.", "answer": "42"})
    assert row is not None
    assert row["expected"]["numeric_answer"] == 42
    assert _score(row, "math_answer", "The product is 42.\nFinal answer: 42") == 1.0
    assert _score(row, "math_answer", "Final answer: 41") == 0.0
    # Non-integer answer -> skipped.
    assert aime.map_row({"id": "x", "problem": "p", "answer": "not-a-number"}) is None


def test_humaneval_plus_code_execution_roundtrip() -> None:
    raw = {
        "task_id": "HumanEval/0",
        "prompt": "def add(a, b):\n    '''return a+b'''\n",
        "entry_point": "add",
        "test": (
            "def check(candidate):\n"
            "    assert candidate(2, 3) == 5\n"
            "    assert candidate(0, 0) == 0\n"
        ),
    }
    row = evalplus._humaneval_row(raw)
    assert row is not None
    Example.model_validate(row)
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    assert _score(row, "code_execution", good) == 1.0
    assert _score(row, "code_execution", bad) == 0.0


def test_mbpp_plus_code_execution_roundtrip() -> None:
    raw = {
        "task_id": "Mbpp/1",
        "prompt": "Write a function inc(x) that returns x+1.",
        "test": "assert inc(1) == 2\nassert inc(10) == 11",
        "test_imports": [],
    }
    row = evalplus._mbpp_row(raw)
    assert row is not None
    assert _score(row, "code_execution", "```python\ndef inc(x):\n    return x + 1\n```") == 1.0
    assert _score(row, "code_execution", "```python\ndef inc(x):\n    return x + 2\n```") == 0.0


def test_processbench_labels() -> None:
    valid = processbench.map_row({"id": "p1", "problem": "2+2", "steps": ["2+2=4"], "label": -1})
    assert valid is not None and valid["expected"]["trace_valid"] is True
    invalid = processbench.map_row(
        {"id": "p2", "problem": "2+2", "steps": ["2+2=5", "done"], "label": 1}
    )
    assert invalid["expected"]["trace_valid"] is False
    assert invalid["expected"]["first_error_step"] == 1


def test_ifeval_supported_row_maps_and_scores() -> None:
    raw = {
        "key": 1,
        "prompt": "Write a short note.",
        "instruction_id_list": ["punctuation:no_comma", "keywords:existence"],
        "kwargs": [{}, {"keywords": ["note"]}],
    }
    row = ifeval.map_row(raw)
    assert row is not None
    Example.model_validate(row)
    assert _score(row, "constraints", "Here is a note without punctuation issues") == 1.0
    # A comma violates punctuation:no_comma -> not all satisfied.
    assert _score(row, "constraints", "Here, is a note") == 0.0


def test_ifeval_skips_unsupported_instruction() -> None:
    raw = {
        "key": 2,
        "prompt": "Do something exotic.",
        "instruction_id_list": ["some:unsupported_instruction"],
        "kwargs": [{}],
    }
    assert ifeval.map_row(raw) is None
