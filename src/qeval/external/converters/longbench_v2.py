"""LongBench v2 converter (project map §12.2 / Section B natural long-context).
Source: THUDM/LongBench-v2.

LongBench v2 is a 503-question, four-way multiple-choice long-context benchmark:
each row carries a long ``context``, a ``question``, four options
(``choice_A``..``choice_D``) and the gold ``answer`` letter. We map it straight
onto this harness's multiple-choice family — the context+question become the
rendered prompt, the four options become ``choices``, and the gold letter
becomes a 0-based ``choice_index`` — so the existing ``multiple_choice``
evaluator scores it with no new scoring code.

The upstream field names are stable but a row missing any of them is skipped
(counted), never partially converted.
"""

from __future__ import annotations

import hashlib
from typing import Any

from qeval.external.converters.base import ConverterSpec

_LETTERS = ("A", "B", "C", "D")


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    context = str(raw.get("context", "")).strip()
    question = str(raw.get("question", "")).strip()
    choices = [raw.get(f"choice_{letter}") for letter in _LETTERS]
    answer = str(raw.get("answer", "")).strip().upper()
    if not context or not question:
        return None
    if any(c is None or str(c).strip() == "" for c in choices):
        return None
    if answer not in _LETTERS:
        return None

    choice_index = _LETTERS.index(answer)
    raw_id = raw.get("_id") or hashlib.sha256(question.encode()).hexdigest()[:12]
    # The multiple-choice benchmark takes the question from messages[-1] and
    # renders the option list itself, so the long context is prepended here.
    prompt = f"{context}\n\n{question}"
    return {
        "id": f"longbench-v2-{raw_id}",
        "benchmark_id": "longbench-v2",
        "messages": [{"role": "user", "content": prompt}],
        "choices": [str(c).strip() for c in choices],
        "expected": {"choice_index": choice_index},
        "metadata": {
            "domain": str(raw.get("domain", "")),
            "sub_domain": str(raw.get("sub_domain", "")),
            "difficulty": str(raw.get("difficulty", "")),
            "length": str(raw.get("length", "")),
            "source": "THUDM/LongBench-v2",
            "license": "MIT",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="longbench-v2",
    hf_repo="THUDM/LongBench-v2",
    hf_config="default",
    hf_split="train",
    map_row=map_row,
    evaluator="multiple_choice",
    license="MIT",
    notes=(
        "503 four-way multiple-choice long-context questions. Rows missing "
        "context/question/any option/gold letter are skipped (counted). Use a "
        "frozen screening subset for routine runs."
    ),
)
