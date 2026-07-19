"""BFCL (Berkeley Function-Calling Leaderboard) converter
(project map §10.1 / Section A tool use). Source: the gorilla BFCL data.

BFCL's single-turn AST categories give, per problem: a user ``question``, a list
of available ``function`` schemas, and a ground truth of the form
``[{func_name: {param: [acceptable values]}}]`` (each parameter has a LIST of
acceptable values — BFCL does not require an exact string match). We:

  * embed the function schemas into the prompt (textual/"prompting" mode, so the
    engine path stays plain-text and engine-agnostic) and ask the model to reply
    with a Python list of calls ``[fn(arg=value, ...)]``;
  * store the ground truth verbatim in ``expected["tool_calls_possible"]`` so the
    ``tool_calls`` evaluator scores it with BFCL possible-answer semantics
    (qeval.scoring.tool_calls.score_tool_calls_possible).

Only problems with an extractable question, function list, and ground truth are
converted; anything else (e.g. multi-turn / executable categories that need a
live tool runtime) is skipped (counted). Confirm the exact HF repo/config/field
names at prepare time — BFCL is distributed as the gorilla monorepo's
question + possible_answer file pairs, and HF mirrors vary in column naming.
"""

from __future__ import annotations

import json
from typing import Any

from qeval.external.converters.base import ConverterSpec

_INSTRUCTION = (
    "\n\nYou have access to the following functions (JSON Schema):\n{functions}\n\n"
    "Respond with ONLY a Python list of the function call(s) needed to answer, "
    "using keyword arguments, e.g. [func_name(param=value)]. Do not add prose."
)


def _extract_question(question: Any) -> str:
    """BFCL 'question' is a list of turns, each a list of {role, content}. For
    single-turn categories we join the user turns of the first conversation."""
    if isinstance(question, str):
        return question.strip()
    if not isinstance(question, list) or not question:
        return ""
    first = question[0]
    if isinstance(first, str):
        return first.strip()
    if isinstance(first, list):  # list of message dicts
        parts = [
            str(m.get("content", ""))
            for m in first
            if isinstance(m, dict) and m.get("role") in (None, "user", "system")
        ]
        return "\n".join(p for p in parts if p).strip()
    if isinstance(first, dict):
        return str(first.get("content", "")).strip()
    return ""


def _ground_truth(raw: dict[str, Any]) -> list[dict[str, Any]] | None:
    gt = raw.get("ground_truth", raw.get("possible_answer"))
    if isinstance(gt, str):
        try:
            gt = json.loads(gt)
        except (json.JSONDecodeError, ValueError):
            return None
    if not isinstance(gt, list) or not gt:
        return None
    # Each entry must be a single {func_name: {param: [...]}} mapping.
    if not all(isinstance(e, dict) and len(e) == 1 for e in gt):
        return None
    return gt


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    question = _extract_question(raw.get("question"))
    functions = raw.get("function")
    if isinstance(functions, str):
        try:
            functions = json.loads(functions)
        except (json.JSONDecodeError, ValueError):
            functions = None
    gt = _ground_truth(raw)
    if not question or not isinstance(functions, list) or not functions or gt is None:
        return None

    tools = [
        {
            "name": str(f.get("name", "")),
            "description": str(f.get("description", "")),
            "parameters": f.get("parameters", {}) if isinstance(f.get("parameters"), dict) else {},
        }
        for f in functions
        if isinstance(f, dict) and f.get("name")
    ]
    if not tools:
        return None

    prompt = question + _INSTRUCTION.format(functions=json.dumps(functions, ensure_ascii=False))
    return {
        "id": f"bfcl-v4-{raw.get('id', '?')}",
        "benchmark_id": "bfcl-v4",
        "messages": [{"role": "user", "content": prompt}],
        "tools": tools,
        "expected": {"tool_calls_possible": gt},
        "metadata": {
            "category": str(raw.get("id", "")).rsplit("_", 1)[0] if raw.get("id") else "",
            "n_functions": len(tools),
            "source": "gorilla BFCL",
            "license": "Apache-2.0",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="bfcl-v4",
    hf_repo="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
    hf_config="default",
    hf_split="train",
    map_row=map_row,
    evaluator="tool_calls",
    license="Apache-2.0",
    notes=(
        "Single-turn AST categories in textual/prompting mode. Multi-turn and "
        "executable categories (need a live tool runtime) are skipped (counted). "
        "Confirm hf_repo/config/split and field names at prepare time."
    ),
)
