"""LiveCodeBench converter (project map §8.5 / Section A recent code).
Source: livecodebench/code_generation_lite.

LiveCodeBench problems carry public and private test cases, each tagged with a
``testtype`` of ``stdin`` (feed input on stdin, compare stdout) or
``functional`` (call a named function). This converter handles the **stdin**
type — the competitive-programming shape that needs the stdin/stdout harness
(qeval.scoring.code_execution.run_python_stdio_tests) — and stores the cases as
``expected["stdio_tests"]``.

Problems with NO stdin-type test are skipped (counted): scoring functional-type
problems needs a call harness that isn't built yet, so converting them would
silently under-score. Private cases are frequently shipped as a
base64+zlib-compressed JSON blob; ``_parse_test_cases`` transparently decodes
that, falling back to plain JSON.

Per §8.5, freeze a DATE-STRATIFIED subset (contest_date is kept in metadata for
scripts/freeze_subset.py) and pin the dataset revision — never evaluate against
a moving "latest" partition.
"""

from __future__ import annotations

import base64
import binascii
import json
import zlib
from typing import Any

from qeval.external.converters.base import ConverterSpec

# Bound per-problem test count so one problem can't dominate eval wall-clock;
# public cases are kept first, then private up to the cap.
_MAX_TESTS = 20

_PROMPT_SUFFIX = (
    "\n\nWrite a complete Python program that reads from standard input and "
    "writes the answer to standard output. Respond with a single Python code "
    "block and nothing else."
)


def _parse_test_cases(value: Any) -> list[dict[str, Any]]:
    """Return a list of test-case dicts from a field that may be a list, a JSON
    string, or a base64+zlib-compressed JSON blob (LCB private cases)."""
    if value is None:
        return []
    if isinstance(value, list):
        return [c for c in value if isinstance(c, dict)]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [c for c in parsed if isinstance(c, dict)]
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        decompressed = zlib.decompress(base64.b64decode(value))
        parsed = json.loads(decompressed)
        if isinstance(parsed, list):
            return [c for c in parsed if isinstance(c, dict)]
    except (binascii.Error, zlib.error, json.JSONDecodeError, ValueError):
        pass
    return []


def _stdin_tests(cases: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for c in cases:
        if str(c.get("testtype", "")).lower() != "stdin":
            continue
        if "input" not in c or "output" not in c:
            continue
        out.append({"input": str(c["input"]), "output": str(c["output"])})
    return out


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    content = str(raw.get("question_content", "")).strip()
    if not content:
        return None
    public = _parse_test_cases(raw.get("public_test_cases"))
    private = _parse_test_cases(raw.get("private_test_cases"))
    stdio = _stdin_tests(public) + _stdin_tests(private)
    if not stdio:
        return None  # skipped (counted): functional-only, unsupported for now
    stdio = stdio[:_MAX_TESTS]

    starter = str(raw.get("starter_code", "")).strip()
    prompt = content + (f"\n\nStarter code:\n{starter}" if starter else "") + _PROMPT_SUFFIX
    qid = raw.get("question_id") or raw.get("question_title") or "?"
    return {
        "id": f"livecodebench-{qid}",
        "benchmark_id": "livecodebench",
        "messages": [{"role": "user", "content": prompt}],
        "expected": {"stdio_tests": stdio},
        "metadata": {
            "platform": str(raw.get("platform", "")),
            "contest_date": str(raw.get("contest_date", "")),
            "difficulty": str(raw.get("difficulty", "")),
            "n_stdin_tests": len(stdio),
            "source": "livecodebench/code_generation_lite",
            "license": "MIT",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="livecodebench",
    hf_repo="livecodebench/code_generation_lite",
    hf_config=None,
    hf_split="test",
    map_row=map_row,
    evaluator="code_execution",
    license="MIT",
    # The repo ships a loading *script* (modern `datasets` refuses it), so read
    # the JSONL shards directly. test6.jsonl is the newest release increment —
    # the most recent contests, which is the point of LiveCodeBench (§8.5:
    # pin a fixed, immutable slice; never a moving "latest" partition).
    hf_data_files=("test6.jsonl",),
    notes=(
        "stdin-type problems only (functional-type skipped, counted). Private "
        "cases decoded from base64+zlib when needed; <=20 tests/problem. Reads "
        "pinned JSONL shards directly (test6.jsonl = newest contests)."
    ),
)
