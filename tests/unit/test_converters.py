"""Offline tests for the external-benchmark converters.

No network: each converter's pure map_row is exercised with representative
upstream rows, and the produced canonical Examples are validated and round-
tripped through their assigned evaluator. The live HF download is a separate,
network-gated step (`qeval benchmark prepare`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
        "longbench-v2",
        "jsonschema-bench",
        "livecodebench",
        "bfcl-v4",
    }
    assert get_converter("mmlu-pro").hf_repo == "TIGER-Lab/MMLU-Pro"


def test_bfcl_maps_embeds_functions_and_scores() -> None:
    from qeval.external.converters import bfcl

    row = {
        "id": "simple_42",
        "question": [[{"role": "user", "content": "Weather in Paris in celsius?"}]],
        "function": [
            {
                "name": "get_weather",
                "description": "w",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
        "ground_truth": [{"get_weather": {"city": ["Paris"], "unit": ["celsius", ""]}}],
    }
    ex = bfcl.map_row(row)
    assert ex is not None
    Example.model_validate(ex)
    # function schema is embedded in the prompt (textual mode) and kept as tools
    assert "get_weather" in ex["messages"][0]["content"]
    assert [t["name"] for t in ex["tools"]] == ["get_weather"]
    assert ex["expected"]["tool_calls_possible"] == row["ground_truth"]

    # scored via the tool_calls evaluator with possible-answer semantics
    assert _score(ex, "tool_calls", "[get_weather(city='Paris', unit='celsius')]") == 1.0
    # optional 'unit' may be omitted (its acceptable list includes "")
    assert _score(ex, "tool_calls", "[get_weather(city='Paris')]") == 1.0
    assert _score(ex, "tool_calls", "[get_weather(city='Berlin')]") == 0.0
    assert _score(ex, "tool_calls", "no tool call here") == 0.0

    # rows without a question/function/ground-truth are skipped (counted)
    assert bfcl.map_row({**row, "ground_truth": None}) is None
    assert bfcl.map_row({**row, "function": []}) is None


def test_livecodebench_maps_decodes_and_scores() -> None:
    import base64 as _b64
    import json as _json
    import zlib as _zlib

    from qeval.external.converters import livecodebench

    private = [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]
    private_blob = _b64.b64encode(_zlib.compress(_json.dumps(private).encode())).decode()
    row = {
        "question_id": "q1",
        "question_content": "Read two integers and print their sum.",
        "platform": "codeforces",
        "contest_date": "2025-06-01",
        "difficulty": "easy",
        "public_test_cases": _json.dumps(
            [{"input": "1 1\n", "output": "2\n", "testtype": "stdin"}]
        ),
        "private_test_cases": private_blob,
        "starter_code": "",
    }
    ex = livecodebench.map_row(row)
    assert ex is not None
    Example.model_validate(ex)
    # public + base64+zlib-decoded private stdin cases both present
    assert len(ex["expected"]["stdio_tests"]) == 2

    correct = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    wrong = "```python\na, b = map(int, input().split())\nprint(a * b)\n```"
    assert _score(ex, "code_execution", correct) == 1.0
    assert _score(ex, "code_execution", wrong) == 0.0

    # Functional-only problems are skipped (counted), not silently under-scored.
    functional_cases = [{"input": "[1,2]", "output": "3", "testtype": "functional"}]
    functional = dict(
        row,
        public_test_cases=_json.dumps(functional_cases),
        private_test_cases="",
    )
    assert livecodebench.map_row(functional) is None
    assert livecodebench.map_row({**row, "question_content": ""}) is None


def test_longbench_v2_maps_and_scores() -> None:
    from qeval.external.converters import longbench_v2

    row = {
        "_id": "q1",
        "context": "A long document about colors and other topics.",
        "question": "Which color is mentioned as the sky?",
        "choice_A": "red",
        "choice_B": "blue",
        "choice_C": "green",
        "choice_D": "black",
        "answer": "B",
        "domain": "single-doc",
        "difficulty": "easy",
    }
    ex = longbench_v2.map_row(row)
    assert ex is not None
    Example.model_validate(ex)
    assert ex["expected"]["choice_index"] == 1
    assert ex["choices"] == ["red", "blue", "green", "black"]
    assert _score(ex, "multiple_choice", "Final answer: B") == 1.0
    assert _score(ex, "multiple_choice", "Final answer: A") == 0.0
    # A row missing any option or the gold letter is skipped (counted), not
    # partially converted.
    assert longbench_v2.map_row({**row, "answer": "Z"}) is None
    assert longbench_v2.map_row({**row, "choice_C": None}) is None
    assert longbench_v2.map_row({**row, "context": ""}) is None


def test_jsonschema_bench_maps_and_scores() -> None:
    import json as _json

    from qeval.external.converters import jsonschema_bench

    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    ex = jsonschema_bench.map_row({"unique_id": "s1", "json_schema": _json.dumps(schema)})
    assert ex is not None
    Example.model_validate(ex)
    assert ex["expected"]["json_schema"]["required"] == ["n"]
    assert _score(ex, "json_schema_validity", '{"n": 7}') == 1.0
    assert _score(ex, "json_schema_validity", '{"n": "seven"}') == 0.0
    # Absent / unparseable / structurally-invalid schemas are skipped, so the
    # evaluator never sees a schema it would refuse to score.
    assert jsonschema_bench.map_row({"unique_id": "x"}) is None
    assert jsonschema_bench.map_row({"json_schema": "{not json"}) is None
    assert jsonschema_bench.map_row({"json_schema": _json.dumps({"type": "not-a-type"})}) is None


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


def test_bfcl_joins_questions_to_answers_by_id(tmp_path: Path) -> None:
    """BFCL keeps prompts and ground truth in separate files whose lengths do
    not always match upstream, so the join must be by id — zipping by position
    would pair a prompt with someone else's ground truth."""
    from qeval.external.converters.bfcl import load_rows

    data = tmp_path / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"
    (data / "possible_answer").mkdir(parents=True)
    (data / "BFCL_v4_simple_python.json").write_text(
        json.dumps(
            {
                "id": "simple_python_0",
                "question": [[{"role": "user", "content": "q0"}]],
                "function": [{"name": "f", "parameters": {}}],
            }
        )
        + "\n"
        + json.dumps(
            {
                "id": "simple_python_1",
                "question": [[{"role": "user", "content": "q1"}]],
                "function": [{"name": "g", "parameters": {}}],
            }
        )
        + "\n"
    )
    # Answers are out of order AND include an id with no question — both of which
    # a positional zip would mis-pair.
    (data / "possible_answer" / "BFCL_v4_simple_python.json").write_text(
        json.dumps({"id": "simple_python_1", "ground_truth": [{"g": {}}]})
        + "\n"
        + json.dumps({"id": "orphan", "ground_truth": [{"zzz": {}}]})
        + "\n"
        + json.dumps({"id": "simple_python_0", "ground_truth": [{"f": {}}]})
        + "\n"
    )
    rows = {r["id"]: r for r in load_rows(tmp_path)}
    assert set(rows) == {"simple_python_0", "simple_python_1"}
    assert rows["simple_python_0"]["ground_truth"] == [{"f": {}}]
    assert rows["simple_python_1"]["ground_truth"] == [{"g": {}}]


def test_bfcl_skips_question_without_ground_truth(tmp_path: Path) -> None:
    from qeval.external.converters.bfcl import load_rows

    data = tmp_path / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"
    (data / "possible_answer").mkdir(parents=True)
    (data / "BFCL_v4_simple_python.json").write_text(
        json.dumps(
            {
                "id": "simple_python_0",
                "question": [[{"role": "user", "content": "q"}]],
                "function": [{"name": "f", "parameters": {}}],
            }
        )
        + "\n"
    )
    (data / "possible_answer" / "BFCL_v4_simple_python.json").write_text("")
    assert list(load_rows(tmp_path)) == []


def test_local_loader_refuses_wrong_revision(tmp_path: Path) -> None:
    """A benchmark converted from an unpinned checkout is unreproducible, and
    the manifest would record the pin while the rows came from elsewhere."""
    import subprocess

    from qeval.external.converters.base import ConverterSpec, ConverterUnavailable, load_raw

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f.txt").write_text("x")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            "c",
        ],
        check=True,
    )
    spec = ConverterSpec(
        benchmark_id="x",
        hf_repo="r",
        hf_split="s",
        map_row=lambda r: r,
        local_root=str(tmp_path),
        local_loader=lambda root: [{"id": 1}],
    )
    assert list(load_raw(spec, None, None)) == [{"id": 1}]  # no pin -> no check
    with pytest.raises(ConverterUnavailable, match="pins"):
        load_raw(spec, "0" * 40, None)


def test_local_loader_reports_missing_checkout(tmp_path: Path) -> None:
    from qeval.external.converters.base import ConverterSpec, ConverterUnavailable, load_raw

    spec = ConverterSpec(
        benchmark_id="x",
        hf_repo="r",
        hf_split="s",
        map_row=lambda r: r,
        local_root=str(tmp_path / "nope"),
        local_loader=lambda root: [],
    )
    with pytest.raises(ConverterUnavailable, match="source checkout not found"):
        load_raw(spec, None, None)
