"""The final SWE-bench Verified board: condition spec, wall-cut rule, and the
raised-wall substitution.

Twelve cells (four rungs x three seeds) ran shard_00 of SWE-bench Verified
through mini-SWE-agent under one limit profile (journals 10-09..10-12). The
raised-wall sensitivity cell (journal 10-14 §2) re-runs only each board's
wall-cut tasks under a 6x wall; it is a *different condition* (its own
harness profile and its own id-list per (rung, seed)) and is read by
substituting its outcomes for the board's wall-cut rows, per (rung, seed),
never by pooling the two profiles.

Selection is by condition through ``select_cells`` (never by run-dir name):
benchmark id, the per-run ``generation.seed`` (the experiment-level seed is 42
on every run and is NOT the seed), the unbudgeted generation, the harness, the
limit profile, and the ids-file stem.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.ladder import LadderCell, select_cells
from qeval.analysis.paper_pack import LadderSpec

FINAL_BENCHMARK = "swe-bench-verified"
FINAL_SUBSET = "shard_00"
FINAL_SEEDS: tuple[int, ...] = (42, 43, 44)
FINAL_RUNGS: tuple[str, ...] = ("BF16", "Q8_0", "Q4_K_M", "IQ2_M")
REFERENCE_RUNG = "BF16"
RUNG_SLUGS = {"BF16": "bf16", "Q8_0": "q8", "Q4_K_M": "q4km", "IQ2_M": "iq2m"}
FINAL_HARNESS = "mini-swe-agent"
BOARD_PROFILE = "calls75-wall3600s-tools300"
RAISED_WALL_PROFILE = "calls75-wall21600s-tools300"
FINAL_CONTEXT_LENGTH = 131072
STEP_LIMIT = 75
BOARD_WALL_SECONDS = 3600.0
# Journal 10-14 §1: a budget_exhausted task under the step limit that ran to
# within 10 s of the wall was cut by the wall (mini's own cut fires at ~3595 s;
# the adapter backstop at 3660 s).
WALL_CUT_MIN_SECONDS = 3590.0

FINAL_VERIFIED_SPEC = LadderSpec(
    benchmark_id=FINAL_BENCHMARK,
    label="SWE-bench Verified (shard_00)",
    metric="task_passed",
    reasoning_budget=None,
    subset_contains=FINAL_SUBSET,
    context_length=FINAL_CONTEXT_LENGTH,
    binarize_at=None,
    harness=FINAL_HARNESS,
    harness_profile=BOARD_PROFILE,
)


class BoardSpec(BaseModel):
    """One final board: a benchmark × subset run by every rung × seed under BOARD_PROFILE.

    Verified shard_00 is the registered board; the post-release SWE-bench-Live
    MultiLang C cell is a second board analysed with the same pipeline. Boards
    are never pooled.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    benchmark: str
    subset: str
    label: str
    rungs: tuple[str, ...] = FINAL_RUNGS
    seeds: tuple[int, ...] = FINAL_SEEDS
    has_raised_wall_cell: bool = False


VERIFIED_BOARD = BoardSpec(
    name="final_verified",
    benchmark=FINAL_BENCHMARK,
    subset=FINAL_SUBSET,
    label="SWE-bench Verified shard_00",
    has_raised_wall_cell=True,
)
LIVE_C_BOARD = BoardSpec(
    name="final_live_c",
    benchmark="swe-bench-live-multilang",
    subset="post_release_c50_goldstable",
    label="SWE-bench-Live MultiLang C, post-release gold-stable 47",
)
BOARDS: dict[str, BoardSpec] = {"verified": VERIFIED_BOARD, "live-c": LIVE_C_BOARD}


class BoardError(RuntimeError):
    """A (rung, seed, profile) condition matched zero or several runs."""


def wallcut_subset_stem(rung: str, seed: int) -> str:
    return f"final-{RUNG_SLUGS[rung]}-seed{seed}"


def board_cells(
    run_dirs: Iterable[Path],
    *,
    rung: str,
    seed: int,
    profile: str = BOARD_PROFILE,
    board: BoardSpec = VERIFIED_BOARD,
) -> list[LadderCell]:
    """Every completed cell of one (rung, seed, profile) condition of a board."""
    if profile != BOARD_PROFILE and not board.has_raised_wall_cell:
        return []
    subset = board.subset if profile == BOARD_PROFILE else wallcut_subset_stem(rung, seed)
    return select_cells(
        run_dirs,
        benchmark=board.benchmark,
        seed=seed,
        reasoning_budget=None,
        subset_contains=subset,
        quantization=rung,
        context_length=FINAL_CONTEXT_LENGTH,
        harness=FINAL_HARNESS,
        harness_profile=profile,
    )


def board_cell(
    run_dirs: Iterable[Path],
    *,
    rung: str,
    seed: int,
    profile: str = BOARD_PROFILE,
) -> LadderCell:
    """The one cell of a condition; one run per (rung, seed, profile) is the contract."""
    cells = board_cells(run_dirs, rung=rung, seed=seed, profile=profile)
    if len(cells) != 1:
        raise BoardError(
            f"{len(cells)} completed runs match rung={rung} seed={seed} profile={profile}: "
            f"{[c.run_id for c in cells]}"
        )
    return cells[0]


def is_wall_cut(row: Mapping[str, Any], *, step_limit: int = STEP_LIMIT) -> bool:
    """The committed wall-cut rule (subsets/wallcut/*.json provenance)."""
    return (
        row.get("termination_reason") == "budget_exhausted"
        and int(row.get("model_calls") or 0) < step_limit
        and float(row.get("wall_time_seconds") or 0.0) >= WALL_CUT_MIN_SECONDS
    )


def wallcut_ids(datasets_root: Path, rung: str, seed: int) -> list[str]:
    path = (
        datasets_root
        / "prepared"
        / FINAL_BENCHMARK
        / "subsets"
        / "wallcut"
        / f"{wallcut_subset_stem(rung, seed)}.json"
    )
    loaded = json.loads(path.read_text())
    return [str(x) for x in loaded["ids"]]


def read_agent_results(run_dir: Path) -> dict[str, dict[str, Any]]:
    """task_id -> agent_results.jsonl row, in file order (execution order at concurrency 1)."""
    rows: dict[str, dict[str, Any]] = {}
    path = run_dir / "agent_results.jsonl"
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["task_id"])] = row
    return rows


def relax_wall(
    board_rows: Mapping[str, Mapping[str, Any]],
    cell_rows: Mapping[str, Mapping[str, Any]],
    ids: Sequence[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The board "with the wall relaxed" for one (rung, seed).

    Rows for ``ids`` (that board's wall-cut tasks) are replaced by the raised-
    wall cell's rows, tagged ``profile=RAISED_WALL_PROFILE``. Ids the cell has
    not produced yet keep the board row and are returned as pending, so a
    table can say how much of the substitution is still outstanding.
    """
    relaxed: dict[str, dict[str, Any]] = {k: dict(v) for k, v in board_rows.items()}
    pending: list[str] = []
    for task_id in ids:
        replacement = cell_rows.get(task_id)
        if replacement is None:
            pending.append(task_id)
            continue
        relaxed[task_id] = {**dict(replacement), "profile": RAISED_WALL_PROFILE}
    return relaxed, pending


__all__ = [
    "BOARDS",
    "BOARD_PROFILE",
    "LIVE_C_BOARD",
    "VERIFIED_BOARD",
    "BoardSpec",
    "FINAL_BENCHMARK",
    "FINAL_RUNGS",
    "FINAL_SEEDS",
    "FINAL_SUBSET",
    "FINAL_VERIFIED_SPEC",
    "RAISED_WALL_PROFILE",
    "REFERENCE_RUNG",
    "RUNG_SLUGS",
    "STEP_LIMIT",
    "WALL_CUT_MIN_SECONDS",
    "BoardError",
    "board_cell",
    "board_cells",
    "is_wall_cut",
    "read_agent_results",
    "relax_wall",
    "wallcut_ids",
    "wallcut_subset_stem",
]
