"""MTP sweep conditions and metric extraction (evaluation suite spec section
17). MTP is an engine configuration, not a benchmark parameter — the sweep
varies ``generation.mtp_num_speculative_tokens`` while holding the benchmark
fixed (see configs/sweeps/mtp_core.yaml).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

MTP_DEPTHS: list[int] = [0, 1, 2, 3, 4, 5]


class MTPStats(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    depth: int
    draft_acceptance_rate: float | None
    mean_accepted_draft_length: float | None
    available: bool


def extract_mtp_stats(depth: int, engine_inspection_extra: dict[str, Any]) -> MTPStats:
    """Reads acceptance statistics from ``engine.inspect().extra`` if the
    engine exposes them. Never inferred from throughput alone (spec 17: "If
    the engine cannot expose acceptance statistics, mark them unavailable")."""
    mtp_stats = engine_inspection_extra.get("mtp_stats")
    if not isinstance(mtp_stats, dict):
        return MTPStats(
            depth=depth,
            draft_acceptance_rate=None,
            mean_accepted_draft_length=None,
            available=False,
        )
    return MTPStats(
        depth=depth,
        draft_acceptance_rate=mtp_stats.get("draft_acceptance_rate"),
        mean_accepted_draft_length=mtp_stats.get("mean_accepted_draft_length"),
        available=True,
    )
