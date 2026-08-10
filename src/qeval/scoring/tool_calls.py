"""Tool-call canonicalization and correctness scoring (evaluation suite spec
sections 10.1, 23.3). Pure functions — no engine, no pydantic — so they're
usable by any adapter that produces a list of ``{"name": ..., "arguments":
{...}}`` calls, whether parsed from text (reference loop, textual BFCL mode)
or read from an engine's native tool-call response field.
"""

from __future__ import annotations

import ast
import json
import re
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


# --------------------------------------------------------------------------- #
# Parsing actual calls out of a model's text response
# --------------------------------------------------------------------------- #


def _func_name(node: ast.expr) -> str | None:
    """Dotted name for a Call's func, e.g. ``math.factorial`` -> that string."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _func_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _parse_python_calls(text: str) -> list[dict[str, Any]] | None:
    """Parse BFCL AST-style output: ``[fn(a=1, b='x'), fn2(c=[1,2])]`` (or a
    bare ``fn(...)``). Keyword arguments only — positional args can't be named
    without the function signature and are recorded as a count. Returns None if
    the slice doesn't parse as Python at all."""
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    snippet = match.group(0) if match else text.strip()
    try:
        tree = ast.parse(snippet, mode="eval").body
    except (SyntaxError, ValueError):
        return None
    call_nodes: list[ast.Call]
    if isinstance(tree, ast.List):
        call_nodes = [e for e in tree.elts if isinstance(e, ast.Call)]
    elif isinstance(tree, ast.Call):
        call_nodes = [tree]
    else:
        return None
    calls: list[dict[str, Any]] = []
    for node in call_nodes:
        name = _func_name(node.func)
        if not name:
            continue
        arguments: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                continue
            try:
                arguments[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                arguments[kw.arg] = None
        call: dict[str, Any] = {"name": name, "arguments": arguments}
        if node.args:
            call["_positional_count"] = len(node.args)
        calls.append(call)
    return calls or None


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Best-effort extraction of tool calls from a model response, supporting
    both a JSON array/object of ``{name/tool, arguments}`` and the BFCL
    Python-call syntax ``[fn(a=1)]``. Returns [] if nothing parses."""
    stripped = text.strip()
    # JSON path first (also covers a single object or the reference-loop shape).
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        if "tool_calls" in parsed and isinstance(parsed["tool_calls"], list):
            return [c for c in parsed["tool_calls"] if isinstance(c, dict)]
        return [parsed]
    if isinstance(parsed, list) and all(isinstance(c, dict) for c in parsed):
        return parsed
    # Fall back to Python-call syntax.
    return _parse_python_calls(stripped) or []


# --------------------------------------------------------------------------- #
# BFCL "possible answers" scoring (per-parameter acceptable-value lists)
# --------------------------------------------------------------------------- #


def _value_acceptable(actual: Any, acceptable: Any) -> bool:
    """BFCL ground truth lists acceptable values per parameter. A parameter's
    entry is a list of acceptable values; membership is type-tolerant (1 == 1.0,
    "1" == 1) because models stringify inconsistently."""
    candidates = acceptable if isinstance(acceptable, list) else [acceptable]
    for cand in candidates:
        # A bool only matches a bool — never let True==1 / False==0 slip through
        # numeric or string coercion below.
        if isinstance(actual, bool) or isinstance(cand, bool):
            if isinstance(actual, bool) and isinstance(cand, bool) and actual == cand:
                return True
            continue
        if actual == cand:
            return True
        try:
            if str(actual).strip() == str(cand).strip():
                return True
            if float(actual) == float(cand):
                return True
        except (TypeError, ValueError):
            continue
    return False


def _matches_ground_truth(call: ToolCall, gt_entry: dict[str, Any]) -> bool:
    """gt_entry is ``{func_name: {param: [acceptable...]}}`` (one BFCL call)."""
    ((gt_name, gt_params),) = gt_entry.items()
    if call.name != gt_name:
        return False
    for param, acceptable in gt_params.items():
        # An empty acceptable list ([""] / [] ) means the parameter is optional.
        optional = acceptable in ([], [""]) or (
            isinstance(acceptable, list) and acceptable and "" in acceptable
        )
        if param not in call.arguments:
            if optional:
                continue
            return False
        if not _value_acceptable(call.arguments[param], acceptable):
            return False
    # Reject calls that pass arguments the ground truth doesn't recognize.
    extra = set(call.arguments) - set(gt_params)
    return not extra


def score_tool_calls_possible(
    actual_raw: list[dict[str, Any]], ground_truth: list[dict[str, Any]]
) -> ToolCallScore:
    """Score actual calls against BFCL-style ground truth
    (``[{func_name: {param: [acceptable values]}}]``): each expected call must
    match some actual call on function name and every required parameter's value
    being acceptable. Order-insensitive; reports missing/extra/repeated."""
    canonical_actual = [canonicalize_call(c) for c in actual_raw]
    syntax_valid = all(c is not None for c in canonical_actual)
    actual_calls = [c for c in canonical_actual if c is not None]

    remaining = list(actual_calls)
    matched = 0
    for gt_entry in ground_truth:
        hit = next((a for a in remaining if _matches_ground_truth(a, gt_entry)), None)
        if hit is not None:
            remaining.remove(hit)
            matched += 1

    missing_calls = len(ground_truth) - matched
    extra_calls = len(remaining)

    seen: list[ToolCall] = []
    repeated_calls = 0
    for call in actual_calls:
        if call in seen:
            repeated_calls += 1
        else:
            seen.append(call)

    function_correct = (
        all(any(a.name == next(iter(gt)) for a in actual_calls) for gt in ground_truth)
        if ground_truth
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
        detail={"matched": matched, "expected": len(ground_truth)},
    )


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


def score_tool_call_relevance(actual_raw: list[dict[str, Any]], should_call: bool) -> ToolCallScore:
    """Score BFCL's relevance/irrelevance categories, which ship no ground truth.

    These test *whether to act at all*: irrelevance items offer only functions
    that cannot answer the question, so the correct behaviour is to call nothing
    and say so; relevance items offer a function that can, so the correct
    behaviour is to call something. Which function, with which arguments, is not
    scored — BFCL provides no possible-answer table for these.

    This is the category that most directly probes format adherence under
    quantization: a model that has lost the ability to *withhold* a call emits a
    plausible-looking call for an unanswerable request, which is indistinguishable
    from a hallucinated tool use in an agent loop.
    """
    canonical = [canonicalize_call(c) for c in actual_raw]
    syntax_valid = all(c is not None for c in canonical)
    calls = [c for c in canonical if c is not None]
    called = len(calls) > 0
    correct = called == should_call
    return ToolCallScore(
        syntax_valid=syntax_valid,
        # There is no expected function or argument set, so the sub-signals
        # collapse onto the single decision being tested. Reporting them as
        # separate judgements would imply a check that did not happen.
        function_correct=correct,
        arguments_correct=correct,
        extra_calls=len(calls) if not should_call else 0,
        missing_calls=0 if called or should_call is False else 1,
        repeated_calls=0,
        detail={"should_call": should_call, "did_call": called, "n_calls": len(calls)},
    )
