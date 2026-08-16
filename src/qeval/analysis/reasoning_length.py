"""How long a model reasons, and whether it stopped reasoning at all.

The 2-bit finding in this project is not about code quality — it is about
reasoning *calibration*. IQ2_M reasons a quarter as long as BF16 on MBPP+ and
three times as long on LiveCodeBench: it has not lost the ability to reason, it
has lost the ability to judge how much a problem needs. Two consequences have to
be measured alongside accuracy:

* **At-budget rate.** A fixed thinking budget is not a fixed constraint. IQ2_M's
  LiveCodeBench score was measured with the cap binding on 70% of its items
  against 4-9% for every other rung, which makes that number a floor rather than
  a like-for-like comparison.
* **Answer-channel degeneracy.** A thinking budget bounds the reasoning channel
  and nothing bounds the answer. IQ2_M produced 18 answer-channel loops against
  0-2 for every other rung — text that repeats until the output cap.

Both were computed ad hoc when they were first reported. This module is that
computation, committed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

from pydantic import BaseModel, ConfigDict

# 12-gram over whitespace tokens. Chosen because it is long enough that ordinary
# prose almost never repeats one, so a high ratio means real degeneracy rather
# than a common phrase.
LOOP_NGRAM_SIZE = 12
# Observed loopers ran 0.91-0.94 duplication. One legitimate-but-long answer
# measured 0.05, so the two populations are far apart and the threshold does not
# need to be delicate — but it must not be a blunt length cap, which would have
# cost that answer.
LOOP_DUPLICATION_THRESHOLD = 0.5
# A short answer cannot be judged degenerate: with few n-grams the ratio is
# noise.
LOOP_MIN_TOKENS = 200


def ngram_duplication(text: str, n: int = LOOP_NGRAM_SIZE) -> float:
    """Fraction of n-grams that are repeats of one already seen.

    0.0 means every n-gram is unique; approaching 1.0 means the text is almost
    entirely repetition.
    """
    tokens = text.split()
    if len(tokens) < n + 1:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


class ResponseLengths(BaseModel):
    """Reasoning-length statistics for one pooled set of responses."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_responses: int
    median_completion_tokens: float | None
    p99_completion_tokens: float | None
    at_budget: int
    at_budget_fraction: float | None
    answer_channel_loops: int
    empty_answers: int


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def _iter_responses(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "responses.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def analyze_responses(
    run_dirs: Sequence[Path],
    *,
    reasoning_budget: int | None,
    at_budget_fraction: float = 0.97,
) -> ResponseLengths:
    """Pool responses across cells and describe how long the model reasoned."""
    completion_tokens: list[float] = []
    at_budget = 0
    loops = 0
    empty_answers = 0
    total = 0

    threshold = reasoning_budget * at_budget_fraction if reasoning_budget else None
    for run_dir in run_dirs:
        for response in _iter_responses(run_dir):
            total += 1
            tokens = response.get("completion_tokens")
            if tokens is not None:
                completion_tokens.append(float(tokens))
                if threshold is not None and tokens >= threshold:
                    at_budget += 1
            answer = response.get("text") or ""
            # An item that spends its whole budget thinking and commits nothing
            # scores 0 regardless of whether the model knew the answer — the
            # spurious-zero failure mode the thinking budget exists to prevent.
            if not answer.strip():
                empty_answers += 1
            elif (
                len(answer.split()) >= LOOP_MIN_TOKENS
                and ngram_duplication(answer) >= LOOP_DUPLICATION_THRESHOLD
            ):
                loops += 1

    return ResponseLengths(
        n_responses=total,
        median_completion_tokens=median(completion_tokens) if completion_tokens else None,
        p99_completion_tokens=_percentile(completion_tokens, 0.99),
        at_budget=at_budget,
        at_budget_fraction=(at_budget / total) if total else None,
        answer_channel_loops=loops,
        empty_answers=empty_answers,
    )
