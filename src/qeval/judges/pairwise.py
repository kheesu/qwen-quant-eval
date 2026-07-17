"""Pairwise judging (evaluation suite spec section 14.4): blind candidate
IDs, randomized ordering, A/B and B/A reversal, inconsistent-order flagging,
tie/both-invalid options. No quantization/engine metadata ever goes into the
judge prompt — callers must not put it in ``text_a``/``text_b``.
"""

from __future__ import annotations

import random
from typing import Literal

from pydantic import BaseModel, ConfigDict


class PairwiseTrial(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_id: str
    # Which real candidate landed in each slot — hidden from the judge prompt itself.
    slot_a_source_id: str
    slot_b_source_id: str
    text_a: str
    text_b: str
    is_reversal: bool


class PairwiseVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    winner: Literal["A", "B", "tie", "both_invalid"]
    reasoning: str = ""
    confidence: float = 0.5


def build_reversal_pair(
    trial_id: str,
    source_id_a: str,
    text_a: str,
    source_id_b: str,
    text_b: str,
    seed: int | None = None,
) -> tuple[PairwiseTrial, PairwiseTrial]:
    """Build the normal trial and its A/B-reversed counterpart. `seed`
    randomizes which real candidate starts in slot A for the *normal* trial
    (spec: "randomized ordering") — the reversal always swaps from there."""
    rng = random.Random(seed)
    if rng.random() < 0.5:
        source_id_a, text_a, source_id_b, text_b = source_id_b, text_b, source_id_a, text_a

    normal = PairwiseTrial(
        trial_id=f"{trial_id}-normal",
        slot_a_source_id=source_id_a,
        slot_b_source_id=source_id_b,
        text_a=text_a,
        text_b=text_b,
        is_reversal=False,
    )
    reversed_trial = PairwiseTrial(
        trial_id=f"{trial_id}-reversed",
        slot_a_source_id=source_id_b,
        slot_b_source_id=source_id_a,
        text_a=text_b,
        text_b=text_a,
        is_reversal=True,
    )
    return normal, reversed_trial


def _winner_source_id(trial: PairwiseTrial, verdict: PairwiseVerdict) -> str | None:
    if verdict.winner == "A":
        return trial.slot_a_source_id
    if verdict.winner == "B":
        return trial.slot_b_source_id
    return None  # tie or both_invalid — no winner to compare


def check_order_consistency(
    normal_trial: PairwiseTrial,
    normal_verdict: PairwiseVerdict,
    reversed_trial: PairwiseTrial,
    reversed_verdict: PairwiseVerdict,
) -> bool:
    """True if the same underlying candidate wins regardless of which slot
    (A or B) it was shown in. Ties/both-invalid on both sides count as
    consistent; a tie on one side and a definite winner on the other does not."""
    winner_normal = _winner_source_id(normal_trial, normal_verdict)
    winner_reversed = _winner_source_id(reversed_trial, reversed_verdict)
    if winner_normal is None and winner_reversed is None:
        return True
    return winner_normal == winner_reversed
