#!/usr/bin/env python3
"""Step-level analysis of a final board (Verified shard_00, or the Live MultiLang C cell).

    uv run python scripts/evaluations/final_verified_steps.py extract
    uv run python scripts/evaluations/final_verified_steps.py tables
    uv run python scripts/evaluations/final_verified_steps.py figures
    uv run python scripts/evaluations/final_verified_steps.py all

`extract` reads the twelve board cells (and, with --include-raised-wall, the
sensitivity cells) and writes reports/final_verified/{features.jsonl,
validation_logs/, provenance.json}. `tables` and `figures` read features.jsonl.
`--board live-c` analyses the SWE-bench-Live MultiLang C board instead; its
outputs default to reports/final_live_c/. Boards are never pooled.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qeval.analysis.final_board import BOARD_PROFILE, BOARDS, RAISED_WALL_PROFILE
from qeval.analysis.paper_pack import ladder_run_dirs
from qeval.analysis.step_pipeline import extract_board, write_features, write_provenance


def _extract(args: argparse.Namespace) -> None:
    run_dirs = ladder_run_dirs(args.runs)
    board = BOARDS[args.board]
    if args.include_raised_wall and not board.has_raised_wall_cell:
        raise SystemExit(f"board {args.board} has no raised-wall cell")
    profiles = [BOARD_PROFILE] + ([RAISED_WALL_PROFILE] if args.include_raised_wall else [])
    result = extract_board(
        run_dirs,
        datasets_root=args.datasets,
        output_dir=args.output_dir,
        profiles=profiles,
        board=board,
    )
    features = write_features(result, args.output_dir)
    provenance = write_provenance(result, args.output_dir, datasets_root=args.datasets, board=board)
    n = sum(len(c.features) for c in result.cells)
    print(f"{len(result.cells)} cells, {n} trajectories -> {features}")
    print(f"provenance -> {provenance}")
    if result.missing:
        print(f"missing cells: {', '.join(result.missing)}")
    for cell in result.cells:
        acc = cell.accounting
        flag = (
            ""
            if acc.n_cancelled_engine == acc.n_backstop_tasks and not acc.unmatched_tasks
            else "  <-- CHECK"
        )
        print(
            f"  {cell.rung:7s} seed {cell.seed} {cell.profile}: cancelled={acc.n_cancelled_engine} "
            f"backstop={acc.n_backstop_tasks} matched={acc.n_matched_calls}/{acc.n_expected_calls} "
            f"skipped={acc.n_skipped_requests} unmatched={acc.unmatched_tasks}{flag}"
        )


def _tables(args: argparse.Namespace) -> None:
    from qeval.analysis.step_tables import write_tables

    for path in write_tables(args.output_dir):
        print(f"wrote {path}")


def _figures(args: argparse.Namespace) -> None:
    from qeval.analysis.step_figures import render_step_figures

    for path in render_step_figures(args.output_dir):
        print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "tables", "figures", "all"])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--board", choices=sorted(BOARDS), default="verified")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--include-raised-wall", action="store_true")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path("reports") / BOARDS[args.board].name
    if args.command in ("extract", "all"):
        _extract(args)
    if args.command in ("tables", "all"):
        _tables(args)
    if args.command in ("figures", "all"):
        _figures(args)


if __name__ == "__main__":
    main()
