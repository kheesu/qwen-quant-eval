"""HumanEval+ / MBPP+ converters (project map 7.4). Sources:
evalplus/humanevalplus and evalplus/mbppplus.

EvalPlus ships a ``check(candidate)`` harness (its ``test`` field) rather than a
list of asserts, so these produce ``expected.code_test_program`` — a single
self-contained program the code_execution evaluator runs against the model's
completion via run_python_code. The wrapper defines the pass/fail counters the
harness protocol expects and treats the whole EvalPlus check as one test.
"""

from __future__ import annotations

from typing import Any

from qeval.external.converters.base import ConverterSpec

_PROMPT_SUFFIX = (
    "\n\nComplete the function. Respond with a single self-contained Python code "
    "block defining the required function(s) and nothing else."
)


def _wrap_check(test_source: str, entry_point: str) -> str:
    # run_python_code appends this after the candidate code and expects it to set
    # _qeval_tests_passed / _qeval_tests_total. EvalPlus's `test` defines
    # `check(candidate)`; we call it once and record a single binary result.
    return (
        f"{test_source}\n"
        "_qeval_tests_total = 1\n"
        "_qeval_tests_passed = 0\n"
        "try:\n"
        f"    check({entry_point})\n"
        "    _qeval_tests_passed = 1\n"
        "except Exception:\n"
        "    pass\n"
    )


def _humaneval_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    entry_point = raw.get("entry_point")
    test = raw.get("test")
    prompt = raw.get("prompt")
    if not entry_point or not test or not prompt:
        return None
    return {
        "id": f"humaneval-plus-{raw['task_id'].replace('/', '-')}",
        "benchmark_id": "humaneval-plus",
        "messages": [{"role": "user", "content": str(prompt) + _PROMPT_SUFFIX}],
        "expected": {
            "code_test_program": _wrap_check(str(test), str(entry_point)),
            "entry_point": str(entry_point),
        },
        "metadata": {
            "task_id": raw["task_id"],
            "source": "evalplus/humanevalplus",
            "license": "Apache-2.0",
        },
    }


def _mbpp_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    test = raw.get("test")
    prompt = raw.get("prompt")
    if not test or not prompt:
        return None
    # MBPP+ 'test' is already a full assertion harness invoking the target
    # function by name; run it directly, counting it as one binary test. Any
    # test_imports must precede it.
    imports = "\n".join(raw.get("test_imports", []) or [])
    program = (
        f"{imports}\n"
        "_qeval_tests_total = 1\n"
        "_qeval_tests_passed = 0\n"
        "try:\n"
        + "".join(f"    {line}\n" for line in str(test).splitlines())
        + "    _qeval_tests_passed = 1\n"
        "except Exception:\n"
        "    pass\n"
    )
    # CRITICAL: MBPP tests call a specific function name that lives ONLY in the
    # test, not the natural-language prompt. Without showing it, the model names
    # its function arbitrarily and every test fails on a name mismatch. The
    # standard MBPP prompt appends example assertions (which reveal the exact
    # name + signature). Prefer the clean test_list; fall back to the first
    # asserts parsed from the harness.
    examples = [str(t) for t in (raw.get("test_list") or []) if "assert" in str(t)]
    if not examples:
        examples = [ln.strip() for ln in str(test).splitlines() if ln.strip().startswith("assert")]
    tests_hint = ""
    if examples:
        tests_hint = "\n\nYour function must pass tests like:\n" + "\n".join(examples[:3])
    return {
        "id": f"mbpp-plus-{str(raw['task_id']).replace('/', '-')}",
        "benchmark_id": "mbpp-plus",
        "messages": [{"role": "user", "content": str(prompt) + tests_hint + _PROMPT_SUFFIX}],
        "expected": {"code_test_program": program},
        "metadata": {
            "task_id": raw["task_id"],
            "source": "evalplus/mbppplus",
            "license": "Apache-2.0",
        },
    }


HUMANEVAL_SPEC = ConverterSpec(
    benchmark_id="humaneval-plus",
    hf_repo="evalplus/humanevalplus",
    hf_config="default",
    hf_split="test",
    map_row=_humaneval_row,
    evaluator="code_execution",
    license="Apache-2.0",
    notes="164 problems with the EvalPlus expanded test suite.",
)

MBPP_SPEC = ConverterSpec(
    benchmark_id="mbpp-plus",
    hf_repo="evalplus/mbppplus",
    hf_config="default",
    hf_split="test",
    map_row=_mbpp_row,
    evaluator="code_execution",
    license="Apache-2.0",
    notes="~400 problems with the EvalPlus expanded test suite.",
)
