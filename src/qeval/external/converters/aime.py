"""AIME 2025 converter (project map 7.3). Source: yentinglin/aime_2025.

Answers are integers 0-999 -> the math_answer evaluator (expected.numeric_answer).
"""

from __future__ import annotations

from typing import Any

from qeval.external.converters.base import ConverterSpec

_INSTRUCTION = (
    "\n\nSolve the problem and give the final integer answer on the last line "
    "as 'Final answer: <integer>'."
)


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    try:
        answer = int(str(raw["answer"]).strip())
    except (KeyError, ValueError):
        return None
    problem = str(raw["problem"]).strip()
    if not problem:
        return None
    return {
        "id": f"aime-2025-{raw.get('id', '?')}",
        "benchmark_id": "aime-2025",
        "messages": [{"role": "user", "content": problem + _INSTRUCTION}],
        "expected": {"numeric_answer": answer},
        "metadata": {
            "year": raw.get("year", 2025),
            "source": "yentinglin/aime_2025",
            "license": "MIT",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="aime-2025",
    hf_repo="yentinglin/aime_2025",
    hf_config="default",
    hf_split="train",
    map_row=map_row,
    evaluator="math_answer",
    license="MIT",
    notes="30 competition problems; integer answers 0-999.",
)
