"""Sandboxed Python code execution (evaluation suite spec section 8.4).

Runs candidate code plus a test snippet as a subprocess with CPU/memory/
wall-time limits and no inherited environment (best-effort network isolation
— this is a resource-limited subprocess, not a container; see
manifests/sandbox_images.yaml id=python-restricted for the documented scope).
Only ever exercised in this repository against tiny, repository-authored
fixture code — never arbitrary untrusted input without the caller having
made that tradeoff explicitly.
"""

from __future__ import annotations

import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

FailureCategory = Literal[
    "none",
    "parse_failure",
    "compile_failure",
    "runtime_exception",
    "timeout",
    "test_failure",
    "sandbox_failure",
]

_CPU_SECONDS_LIMIT = 5
# 2 GiB address space: EvalPlus/HumanEval+ test harnesses import numpy, and
# OpenBLAS reserves a large virtual arena on init — 256 MiB made it fail
# ("OpenBLAS Memory allocation ... giving up"), crashing every code test. This
# is virtual (RLIMIT_AS); actual residency stays small.
_MEMORY_BYTES_LIMIT = 2 * 1024 * 1024 * 1024

# Minimal env for the sandboxed subprocess: pin BLAS/OpenMP to one thread so
# numpy doesn't spawn a thread-per-core and balloon memory. (env is otherwise
# empty — no inherited environment.)
_SANDBOX_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

# Standard preamble prepended before running candidate code (the EvalPlus
# convention). Reasoning models often emit a self-contained function that USES
# ``List``/``math``/etc. from the prompt's imports without re-importing them;
# because Python evaluates annotations at def-time, ``def f(x: List[int])``
# then raises NameError and the whole program can't run. Providing the common
# imports here makes such completions runnable (a missing import is a harness
# gap, not a wrong answer).
_COMMON_IMPORTS = (
    "from typing import *\n"
    "import math, re, collections, itertools, functools, operator, heapq, "
    "bisect, string, random\n"
)


class CodeExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    compile_status: Literal["success", "failure"]
    runtime_status: Literal["success", "failure", "not_attempted"]
    tests_passed: int
    tests_total: int
    timeout: bool
    exit_code: int | None
    failure_category: FailureCategory
    stdout: str
    stderr: str


def _limit_resources() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (_CPU_SECONDS_LIMIT, _CPU_SECONDS_LIMIT))
    resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_BYTES_LIMIT, _MEMORY_BYTES_LIMIT))


def extract_python_code(text: str) -> str:
    """Return the code inside the first Markdown code fence, or the raw text if
    there is no fence. Models usually wrap completions in ```python ... ```;
    EvalPlus's check() harness needs the bare function definition."""
    import re

    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if match:
        return match.group(1)
    return text


def build_test_harness(program_tests: list[str]) -> str:
    """Turns a list of assert-style statements into test code that counts
    passes independently — one failing assertion doesn't hide the rest."""
    lines = [
        "_qeval_tests_passed = 0",
        f"_qeval_tests_total = {len(program_tests)}",
    ]
    for statement in program_tests:
        lines.append(
            f"try:\n    {statement}\n    _qeval_tests_passed += 1\nexcept Exception:\n    pass"
        )
    return "\n".join(lines)


def run_python_tests(
    candidate_code: str, program_tests: list[str], timeout_seconds: float = 5.0
) -> CodeExecutionResult:
    return run_python_code(candidate_code, build_test_harness(program_tests), timeout_seconds)


def _normalize_stdout(text: str) -> str:
    """Competitive-judge-style comparison: ignore trailing whitespace on each
    line and any trailing blank lines, but keep interior structure."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def run_python_stdio_tests(
    candidate_code: str,
    stdio_tests: list[dict[str, str]],
    timeout_seconds: float = 5.0,
) -> CodeExecutionResult:
    """Run a whole candidate program once per (input -> expected output) test,
    feeding ``input`` on stdin and comparing normalized stdout. This is the
    stdin/stdout harness competitive-programming benchmarks (LiveCodeBench's
    ``stdin`` test type) need — distinct from the assert/``check()`` path.

    Each test is an independent subprocess so one crashing/slow input doesn't
    hide the rest; a per-test timeout or nonzero exit counts as that test
    failing (the program was wrong or too slow on that input), not a global
    sandbox failure. Only a genuine launch failure (OSError) is reported as
    ``sandbox_failure``.
    """
    try:
        compile(candidate_code, "<candidate>", "exec")
    except SyntaxError as exc:
        return CodeExecutionResult(
            compile_status="failure",
            runtime_status="not_attempted",
            tests_passed=0,
            tests_total=len(stdio_tests),
            timeout=False,
            exit_code=None,
            failure_category="compile_failure",
            stdout="",
            stderr=str(exc),
        )

    passed = 0
    any_timeout = False
    last_stderr = ""
    with tempfile.TemporaryDirectory(prefix="qeval-code-stdio-") as tmp_dir:
        script_path = Path(tmp_dir) / "candidate.py"
        script_path.write_text(f"{_COMMON_IMPORTS}\n{candidate_code}")
        for test in stdio_tests:
            stdin_data = str(test.get("input", ""))
            expected = _normalize_stdout(str(test.get("output", "")))
            try:
                result = subprocess.run(  # noqa: S603
                    [sys.executable, "-I", str(script_path)],
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    cwd=tmp_dir,
                    env=_SANDBOX_ENV,
                    preexec_fn=_limit_resources,  # noqa: PLW1509 - Unix-only sandbox
                    check=False,
                )
            except subprocess.TimeoutExpired:
                any_timeout = True
                continue
            except OSError as exc:
                return CodeExecutionResult(
                    compile_status="success",
                    runtime_status="failure",
                    tests_passed=passed,
                    tests_total=len(stdio_tests),
                    timeout=False,
                    exit_code=None,
                    failure_category="sandbox_failure",
                    stdout="",
                    stderr=str(exc),
                )
            if result.returncode != 0:
                last_stderr = result.stderr
                continue
            if _normalize_stdout(result.stdout) == expected:
                passed += 1
            else:
                last_stderr = result.stderr

    total = len(stdio_tests)
    if passed == total:
        category: FailureCategory = "none"
    elif any_timeout and passed == 0:
        category = "timeout"
    else:
        category = "test_failure"
    return CodeExecutionResult(
        compile_status="success",
        runtime_status="success",
        tests_passed=passed,
        tests_total=total,
        timeout=any_timeout,
        exit_code=0,
        failure_category=category,
        stdout="",
        stderr=last_stderr[:500],
    )


def run_python_code(
    candidate_code: str, test_code: str, timeout_seconds: float = 5.0
) -> CodeExecutionResult:
    try:
        compile(candidate_code, "<candidate>", "exec")
    except SyntaxError as exc:
        return CodeExecutionResult(
            compile_status="failure",
            runtime_status="not_attempted",
            tests_passed=0,
            tests_total=0,
            timeout=False,
            exit_code=None,
            failure_category="compile_failure",
            stdout="",
            stderr=str(exc),
        )

    marker = "QEVAL_TESTS_PASSED:"
    harness = (
        f"{_COMMON_IMPORTS}\n{candidate_code}\n\n{test_code}\n\n"
        f"print('{marker}', _qeval_tests_passed, _qeval_tests_total)\n"
    )

    with tempfile.TemporaryDirectory(prefix="qeval-code-exec-") as tmp_dir:
        script_path = Path(tmp_dir) / "candidate.py"
        script_path.write_text(harness)
        try:
            result = subprocess.run(  # noqa: S603
                [sys.executable, "-I", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                cwd=tmp_dir,
                env=_SANDBOX_ENV,
                preexec_fn=_limit_resources,  # noqa: PLW1509 - Unix-only, acceptable for this sandbox
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return CodeExecutionResult(
                compile_status="success",
                runtime_status="failure",
                tests_passed=0,
                tests_total=0,
                timeout=True,
                exit_code=None,
                failure_category="timeout",
                stdout=(exc.stdout or b"").decode()
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or ""),
                stderr=(exc.stderr or b"").decode()
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or ""),
            )
        except OSError as exc:
            return CodeExecutionResult(
                compile_status="success",
                runtime_status="failure",
                tests_passed=0,
                tests_total=0,
                timeout=False,
                exit_code=None,
                failure_category="sandbox_failure",
                stdout="",
                stderr=str(exc),
            )

    if result.returncode != 0:
        return CodeExecutionResult(
            compile_status="success",
            runtime_status="failure",
            tests_passed=0,
            tests_total=0,
            timeout=False,
            exit_code=result.returncode,
            failure_category="runtime_exception",
            stdout=result.stdout,
            stderr=result.stderr,
        )

    for line in result.stdout.splitlines():
        if line.startswith(marker):
            _, passed_str, total_str = line.split()
            passed, total = int(passed_str), int(total_str)
            return CodeExecutionResult(
                compile_status="success",
                runtime_status="success",
                tests_passed=passed,
                tests_total=total,
                timeout=False,
                exit_code=0,
                failure_category="none" if passed == total else "test_failure",
                stdout=result.stdout,
                stderr=result.stderr,
            )

    return CodeExecutionResult(
        compile_status="success",
        runtime_status="failure",
        tests_passed=0,
        tests_total=0,
        timeout=False,
        exit_code=result.returncode,
        failure_category="sandbox_failure",
        stdout=result.stdout,
        stderr=result.stderr,
    )
