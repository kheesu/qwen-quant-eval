"""Tool-call canonicalization and correctness scoring (evaluation suite spec
sections 10.1, 23.3). Pure functions — no engine, no pydantic — so they're
usable by any adapter that produces a list of ``{"name": ..., "arguments":
{...}}`` calls, whether parsed from text (reference loop, textual BFCL mode)
or read from an engine's native tool-call response field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolCallScore:
    syntax_valid: bool
    function_correct: bool
    arguments_correct: bool
    extra_calls: int
    missing_calls: int
    repeated_calls: int
    termination_correct: bool | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def canonicalize_call(raw: dict[str, Any]) -> ToolCall | None:
    """Normalize one engine- or text-parsed call into a ToolCall, or None if
    it's too malformed to canonicalize at all (a syntax failure, not a wrong
    answer)."""
    name = raw.get("name") or raw.get("tool")
    if not isinstance(name, str) or not name:
        return None
    arguments = raw.get("arguments", {})
    if not isinstance(arguments, dict):
        return None
    return ToolCall(name=name, arguments=arguments)


def _calls_equal(a: ToolCall, b: ToolCall) -> bool:
    return a.name == b.name and a.arguments == b.arguments


def score_tool_calls(
    actual_raw: list[dict[str, Any]], expected: list[dict[str, Any]]
) -> ToolCallScore:
    """Compare a sequence of actual calls against expected calls
    (order-insensitive, spec section 10.1/23.3: extra/missing/repeated counts,
    not just a single correct/incorrect flag)."""
    canonical_actual = [canonicalize_call(c) for c in actual_raw]
    syntax_valid = all(c is not None for c in canonical_actual)
    actual_calls = [c for c in canonical_actual if c is not None]
    expected_calls = [c for c in (canonicalize_call(c) for c in expected) if c is not None]

    remaining_expected = list(expected_calls)
    matched_actual: list[ToolCall] = []
    for call in actual_calls:
        match = next((e for e in remaining_expected if _calls_equal(call, e)), None)
        if match is not None:
            remaining_expected.remove(match)
            matched_actual.append(call)

    missing_calls = len(remaining_expected)
    extra_calls = len(actual_calls) - len(matched_actual)

    seen: list[ToolCall] = []
    repeated_calls = 0
    for call in actual_calls:
        if call in seen:
            repeated_calls += 1
        else:
            seen.append(call)

    function_correct = (
        all(any(a.name == e.name for a in actual_calls) for e in expected_calls)
        if expected_calls
        else len(actual_calls) == 0
    )
    arguments_correct = missing_calls == 0 and extra_calls == 0

    return ToolCallScore(
        syntax_valid=syntax_valid,
        function_correct=function_correct,
        arguments_correct=arguments_correct,
        extra_calls=extra_calls,
        missing_calls=missing_calls,
        repeated_calls=repeated_calls,
    )
