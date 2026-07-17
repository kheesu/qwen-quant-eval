"""MMLU-Pro converter (project map 7.2). Source: TIGER-Lab/MMLU-Pro on the Hub.

Rows carry ``question``, ``options`` (list), ``answer_index`` (int), plus
``category`` and ``question_id`` — a direct fit for the multiple_choice
evaluator (choices + expected.choice_index).
"""

from __future__ import annotations

from typing import Any

from qeval.external.converters.base import ConverterSpec


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    options = list(raw["options"])
    idx = int(raw["answer_index"])
    if not (0 <= idx < len(options)):
        return None
    category = str(raw.get("category", "unknown"))
    qid = raw.get("question_id", raw.get("id", "?"))
    return {
        "id": f"mmlu-pro-{category}-{qid}",
        "benchmark_id": "mmlu-pro",
        "messages": [{"role": "user", "content": str(raw["question"])}],
        "choices": [str(o) for o in options],
        "expected": {"choice_index": idx},
        "metadata": {
            "category": category,
            "source": "TIGER-Lab/MMLU-Pro",
            "license": "MIT",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="mmlu-pro",
    hf_repo="TIGER-Lab/MMLU-Pro",
    hf_config=None,
    hf_split="test",
    map_row=map_row,
    evaluator="multiple_choice",
    license="MIT",
    notes="Multiple-choice; ~12k questions across 14 categories.",
)
