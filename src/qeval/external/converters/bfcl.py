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
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from qeval.external.converters.base import ConverterSpec

# Single-turn AST categories: the model emits function call(s) in one shot and
# they are scored against a possible-answer table. These are the only ones this
# converter can carry, because everything else needs machinery we do not have:
#
#   multi_turn_* / memory / web_search  — need a live tool runtime and a dialogue
#       loop (that is the agent harness, not this benchmark path)
#   multi_turn_* / memory / web_search  — need a live tool runtime and a dialogue
#       loop (that is the agent harness, not this benchmark path)
#   simple_java / simple_javascript     — ground truth is in Java/JS call syntax;
#       parse_tool_calls reads Python-style calls, so these would score as
#       parse failures rather than as model errors
#
# Skipping is counted and reported, so the coverage claim stays honest.
_AST_CATEGORIES = (
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
)

# Relevance categories: no possible_answer file, because the question is only
# whether to act at all. Irrelevance items offer functions that cannot answer the
# request (correct = call nothing); relevance items offer one that can
# (correct = call something). Scored by score_tool_call_relevance.
#
# These are the categories that most directly probe format adherence: a model
# that has lost the ability to WITHHOLD a call emits a plausible-looking call for
# an unanswerable request, which in an agent loop is a hallucinated tool use.
_RELEVANCE_CATEGORIES = {
    "irrelevance": False,
    "live_irrelevance": False,
    "live_relevance": True,
}

_DATA_SUBDIR = "berkeley-function-call-leaderboard/bfcl_eval/data"

# NOT a data file: BFCL_v4_format_sensitivity.json is an *index* mapping category
# -> ids, naming the items BFCL re-runs under varied prompt phrasings. It adds no
# prompts, so it is exposed as a frozen subset over the converted items rather
# than as a category. Written by prepare so it can be selected with
# `subset: format_sensitivity`.
_FORMAT_SENSITIVITY_INDEX = "BFCL_v4_format_sensitivity.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_rows(root: Path) -> Iterator[dict[str, Any]]:
    """Join each category's question file with its possible_answer file on ``id``.

    BFCL keeps prompts and ground truth in separate files, so a row is only
    usable when both halves are present. The two are not always the same length
    upstream (live_simple ships 257 questions against 258 answers), so this joins
    by id and drops unmatched questions rather than zipping by position — which
    would silently pair a prompt with someone else's ground truth.
    """
    data = root / _DATA_SUBDIR
    for category in _AST_CATEGORIES:
        qpath = data / f"BFCL_v4_{category}.json"
        apath = data / "possible_answer" / f"BFCL_v4_{category}.json"
        if not qpath.exists() or not apath.exists():
            continue
        answers = {r.get("id"): r.get("ground_truth") for r in _read_jsonl(apath)}
        for row in _read_jsonl(qpath):
            gt = answers.get(row.get("id"))
            if gt is None:
                continue  # unmatched question — counted as skipped by the caller
            yield {**row, "ground_truth": gt, "_category": category}
    for category, should_call in _RELEVANCE_CATEGORIES.items():
        qpath = data / f"BFCL_v4_{category}.json"
        if not qpath.exists():
            continue
        for row in _read_jsonl(qpath):
            yield {**row, "_category": category, "_should_call": should_call}


def load_format_sensitivity_ids(root: Path) -> list[str]:
    """The ids BFCL designates for its format-sensitivity analysis, prefixed to
    match converted example ids."""
    path = root / _DATA_SUBDIR / _FORMAT_SENSITIVITY_INDEX
    if not path.exists():
        return []
    index = json.loads(path.read_text(encoding="utf-8"))
    return [f"bfcl-v4-{i}" for ids in index.values() for i in ids]


# ONE instruction for every category, deliberately. The irrelevance categories
# test whether the model withholds a call when no function fits — so the prompt
# must permit declining. If only those items were told they could decline, the
# instruction would leak which category the item belongs to, and the benchmark
# would measure prompt-reading rather than judgement. The cost is that the AST
# categories are no longer told they must call; that is the same prompt BFCL
# itself uses in prompting mode.
_INSTRUCTION = (
    "\n\nYou have access to the following functions (JSON Schema):\n{functions}\n\n"
    "Respond with ONLY a Python list of the function call(s) needed to answer, "
    "using keyword arguments, e.g. [func_name(param=value)]. Do not add prose. "
    "If none of the available functions can answer the request, reply with the "
    "single word NONE instead of a list."
)
_INSTRUCTION_RELEVANCE = _INSTRUCTION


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
    should_call = raw.get("_should_call")
    gt = None if should_call is not None else _ground_truth(raw)
    if not question or not isinstance(functions, list) or not functions:
        return None
    if should_call is None and gt is None:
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

    instruction = _INSTRUCTION_RELEVANCE if should_call is not None else _INSTRUCTION
    prompt = question + instruction.format(functions=json.dumps(functions, ensure_ascii=False))
    expected: dict[str, Any] = (
        {"tool_call_expected": bool(should_call)}
        if should_call is not None
        else {"tool_calls_possible": gt}
    )
    return {
        "id": f"bfcl-v4-{raw.get('id', '?')}",
        "benchmark_id": "bfcl-v4",
        "messages": [{"role": "user", "content": prompt}],
        "tools": tools,
        "expected": expected,
        "metadata": {
            "category": raw.get("_category")
            or (str(raw.get("id", "")).rsplit("_", 1)[0] if raw.get("id") else ""),
            "n_functions": len(tools),
            "n_expected_calls": 0 if gt is None else len(gt),
            "scoring": "relevance" if should_call is not None else "possible_answer",
            "source": "gorilla BFCL v4",
            "license": "Apache-2.0",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="bfcl-v4",
    # Provenance is the gorilla monorepo, not the Hub: the HF mirror
    # (gorilla-llm/Berkeley-Function-Calling-Leaderboard) is stale at v3, while
    # the pinned commit carries v4. These fields are recorded in the conversion
    # report; the rows come from local_root.
    hf_repo="https://github.com/ShishirPatil/gorilla.git",
    hf_config=None,
    hf_split="n/a",
    local_root=".vendor/gorilla",
    local_loader=load_rows,
    map_row=map_row,
    evaluator="tool_calls",
    license="Apache-2.0",
    notes=(
        "BFCL v4 single-turn AST categories in textual/prompting mode, read from "
        "the pinned gorilla checkout. Multi-turn, memory, web_search, "
        "irrelevance/relevance, format_sensitivity and Java/JavaScript categories "
        "are skipped (counted) — see _AST_CATEGORIES for why each is excluded."
    ),
)
