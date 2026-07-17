"""GPQA Diamond converter (project map 7.2). Source: Idavidrein/gpqa (gated).

GPQA gives a correct answer plus three distractors rather than a pre-shuffled
option list. We build the choice list and pick the correct index with a
deterministic per-question permutation (seeded by a hash of the question) so the
answer position is stable across runs but not always first — no global RNG, so
conversion is reproducible.
"""

from __future__ import annotations

import hashlib
from typing import Any

from qeval.external.converters.base import ConverterSpec


def _deterministic_permutation(n: int, seed: str) -> list[int]:
    # A stable shuffle without touching the global RNG: order indices by the
    # hash of (seed, index). Same input -> same permutation, every time.
    def key(i: int) -> str:
        return hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()

    return sorted(range(n), key=key)


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    correct = raw.get("Correct Answer")
    distractors = [
        raw.get("Incorrect Answer 1"),
        raw.get("Incorrect Answer 2"),
        raw.get("Incorrect Answer 3"),
    ]
    if correct is None or any(d is None for d in distractors):
        return None
    question = str(raw.get("Question", "")).strip()
    if not question:
        return None
    unshuffled = [str(correct).strip()] + [str(d).strip() for d in distractors]
    perm = _deterministic_permutation(len(unshuffled), seed=question)
    choices = [unshuffled[i] for i in perm]
    correct_index = perm.index(0)  # position 0 was the correct answer
    qid = raw.get("Record ID", hashlib.sha256(question.encode()).hexdigest()[:12])
    return {
        "id": f"gpqa-diamond-{qid}",
        "benchmark_id": "gpqa-diamond",
        "messages": [{"role": "user", "content": question}],
        "choices": choices,
        "expected": {"choice_index": correct_index},
        "metadata": {
            "subdomain": str(raw.get("Subdomain", "")),
            "source": "Idavidrein/gpqa",
            "license": "CC-BY-4.0 (gated)",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="gpqa-diamond",
    hf_repo="Idavidrein/gpqa",
    hf_config="gpqa_diamond",
    hf_split="train",
    map_row=map_row,
    evaluator="multiple_choice",
    gated=True,
    license="CC-BY-4.0 (gated)",
    notes="Gated: accept terms on the Hub and set HF_TOKEN. 198 diamond questions.",
)
