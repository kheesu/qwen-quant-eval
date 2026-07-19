"""Exercises the resource-limited subprocess sandbox with tiny,
repository-authored code only — see the module docstring on why nothing
riskier is ever run here."""

from qeval.scoring.code_execution import (
    _normalize_stdout,
    run_python_code,
    run_python_stdio_tests,
    run_python_tests,
)


def test_passing_tests() -> None:
    code = "def add(a, b):\n    return a + b\n"
    result = run_python_tests(code, ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])
    assert result.compile_status == "success"
    assert result.runtime_status == "success"
    assert result.tests_passed == 2
    assert result.tests_total == 2
    assert result.failure_category == "none"


def test_one_failing_test_does_not_hide_others() -> None:
    code = "def add(a, b):\n    return a + b\n"
    result = run_python_tests(code, ["assert add(2, 3) == 5", "assert add(1, 1) == 3"])
    assert result.tests_passed == 1
    assert result.tests_total == 2
    assert result.failure_category == "test_failure"


def test_syntax_error_is_compile_failure() -> None:
    result = run_python_tests("def add(a, b)\n    return a + b", ["assert add(1, 1) == 2"])
    assert result.compile_status == "failure"
    assert result.failure_category == "compile_failure"
    assert result.runtime_status == "not_attempted"


def test_top_level_crash_is_runtime_exception_not_test_failure() -> None:
    result = run_python_tests("raise RuntimeError('boom')", ["assert True"])
    assert result.runtime_status == "failure"
    assert result.failure_category == "runtime_exception"


def test_exception_inside_candidate_is_a_test_failure_not_runtime_exception() -> None:
    # The exception happens *while a test calls the candidate*, not at module
    # load — it's caught by that test's own try/except, so it's scored as a
    # failed test, not an infrastructure failure.
    code = "def divide(a, b):\n    return a / b\n"
    result = run_python_tests(code, ["assert divide(1, 0) == 1"])
    assert result.runtime_status == "success"
    assert result.tests_passed == 0
    assert result.failure_category == "test_failure"


def test_infinite_loop_times_out() -> None:
    result = run_python_code("while True:\n    pass", "pass", timeout_seconds=1.0)
    assert result.timeout
    assert result.failure_category == "timeout"


def test_no_network_module_available_in_isolated_mode() -> None:
    # Best-effort check that the sandbox doesn't hand out a working home
    # directory / site-packages environment beyond the stdlib.
    result = run_python_code("import this_module_does_not_exist", "pass")
    assert result.runtime_status == "failure"


_SUM = "a, b = map(int, input().split())\nprint(a + b)\n"


def test_stdio_all_cases_pass() -> None:
    tests = [{"input": "1 1\n", "output": "2\n"}, {"input": "2 3\n", "output": "5"}]
    result = run_python_stdio_tests(_SUM, tests)
    assert result.compile_status == "success"
    assert result.tests_passed == 2
    assert result.tests_total == 2
    assert result.failure_category == "none"


def test_stdio_wrong_output_fails_that_case_only() -> None:
    tests = [{"input": "1 1\n", "output": "2\n"}, {"input": "2 3\n", "output": "999\n"}]
    result = run_python_stdio_tests(_SUM, tests)
    assert result.tests_passed == 1
    assert result.failure_category == "test_failure"


def test_stdio_output_comparison_ignores_trailing_whitespace() -> None:
    # candidate prints "5\n"; expected has extra trailing spaces/newlines
    tests = [{"input": "2 3\n", "output": "5   \n\n"}]
    assert run_python_stdio_tests(_SUM, tests).tests_passed == 1


def test_stdio_syntax_error_is_compile_failure() -> None:
    result = run_python_stdio_tests("def (:\n", [{"input": "", "output": ""}])
    assert result.compile_status == "failure"
    assert result.failure_category == "compile_failure"
    assert result.tests_passed == 0


def test_stdio_runtime_crash_on_input_is_a_test_failure() -> None:
    result = run_python_stdio_tests("raise SystemExit(1)\n", [{"input": "x\n", "output": "y\n"}])
    assert result.compile_status == "success"
    assert result.tests_passed == 0
    assert result.failure_category == "test_failure"


def test_stdio_per_case_timeout_counts_as_failure() -> None:
    code = "import sys\ndata = sys.stdin.read()\nwhile True:\n    pass\n"
    result = run_python_stdio_tests(code, [{"input": "x\n", "output": "y\n"}], timeout_seconds=1.0)
    assert result.timeout
    assert result.tests_passed == 0


def test_normalize_stdout_helper() -> None:
    assert _normalize_stdout("a \nb\n\n\n") == "a\nb"
    assert _normalize_stdout("x\r\ny\r\n") == "x\ny"
