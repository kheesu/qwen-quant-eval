"""Code-execution evaluator (evaluation suite spec section 8.4). Expects
``example.expected["program_tests"]``: a list of assert-style statements run
against the candidate code in a resource-limited subprocess (spec section
2.7: infrastructure failures — sandbox errors, timeouts — must never be
scored as an incorrect answer; they get their own failure_category instead).
"""

from __future__ import annotations

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse
from qeval.scoring.code_execution import (
    extract_python_code,
    run_python_code,
    run_python_stdio_tests,
    run_python_tests,
)


class CodeExecutionEvaluator:
    evaluator_id = "code_execution"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="tests_passed_ratio",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        # EvalPlus-style benchmarks (HumanEval+/MBPP+) ship a self-contained
        # check(candidate) harness rather than a list of asserts; the converter
        # stores it as expected["code_test_program"]. Everything else uses the
        # assert-list path.
        test_program = example.expected.get("code_test_program")
        if test_program:
            candidate = extract_python_code(response.text)
            result = run_python_code(candidate, str(test_program))
            value = (result.tests_passed / result.tests_total) if result.tests_total else None
            return [
                EvaluatorOutput(
                    metric="tests_passed_ratio",
                    value=value,
                    unit="proportion",
                    metadata={
                        "compile_status": result.compile_status,
                        "runtime_status": result.runtime_status,
                        "tests_passed": result.tests_passed,
                        "tests_total": result.tests_total,
                        "timeout": result.timeout,
                        "failure_category": result.failure_category,
                        "stderr": result.stderr[:500],
                        "harness": "code_test_program",
                    },
                )
            ]
        # Competitive-programming style: run the whole program per (input ->
        # output) case, feeding stdin and comparing stdout (LiveCodeBench's
        # stdin test type). The converter stores these as expected["stdio_tests"].
        stdio_tests = example.expected.get("stdio_tests")
        if stdio_tests:
            candidate = extract_python_code(response.text)
            result = run_python_stdio_tests(candidate, stdio_tests)
            value = (result.tests_passed / result.tests_total) if result.tests_total else None
            return [
                EvaluatorOutput(
                    metric="tests_passed_ratio",
                    value=value,
                    unit="proportion",
                    metadata={
                        "compile_status": result.compile_status,
                        "runtime_status": result.runtime_status,
                        "tests_passed": result.tests_passed,
                        "tests_total": result.tests_total,
                        "timeout": result.timeout,
                        "failure_category": result.failure_category,
                        "stderr": result.stderr[:500],
                        "harness": "stdio",
                    },
                )
            ]

        program_tests = example.expected.get("program_tests")
        if not program_tests:
            return [
                EvaluatorOutput(
                    metric="tests_passed_ratio",
                    value=None,
                    unit="proportion",
                    metadata={"reason": "no_program_tests"},
                )
            ]
        result = run_python_tests(response.text, program_tests)
        value = (result.tests_passed / result.tests_total) if result.tests_total else None
        return [
            EvaluatorOutput(
                metric="tests_passed_ratio",
                value=value,
                unit="proportion",
                metadata={
                    "compile_status": result.compile_status,
                    "runtime_status": result.runtime_status,
                    "tests_passed": result.tests_passed,
                    "tests_total": result.tests_total,
                    "timeout": result.timeout,
                    "failure_category": result.failure_category,
                    "stderr": result.stderr[:500],
                },
            )
        ]
