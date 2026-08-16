#!/usr/bin/env python3
"""Reasoning-length table: how long each rung thinks, and whether it stops.

The 2-bit break in this project is a reasoning-calibration failure, not a code
failure, so these columns are the mechanism behind the accuracy board and belong
next to it. Median completion length, the at-budget rate (a fixed budget is not
a fixed constraint across rungs), and answer-channel loops (which no thinking
budget can bound).

    uv run python scripts/evaluations/reasoning_length_table.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qeval.analysis.ladder import select_cells
from qeval.analysis.reasoning_length import analyze_responses

RUNGS = ["BF16", "Q8_0", "Q4_K_M", "Q3_K_M", "IQ3_XS", "IQ2_M"]
BENCHMARKS = [
    ("humaneval-plus", "HumanEval+", 24576, 131072),
    ("mbpp-plus", "MBPP+", 49152, 131072),
    ("livecodebench", "LiveCodeBench", 98304, 131072),
    ("bfcl-v4", "BFCL", 16384, None),
]
SUBSETS = {"bfcl-v4": "ladder_third_"}


def build_report(runs_root: Path) -> str:
    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    lines = ["# Reasoning length", ""]
    lines.append(
        "Median completion tokens, the share of responses that ran into the "
        "thinking budget, and answer-channel loops (12-gram duplication >= 0.5 "
        "over an answer of at least 200 tokens). A rung whose at-budget rate is "
        "far above the others is not being measured on equal terms — its score "
        "is a floor."
    )
    lines.append("")
    lines.append(
        "| Benchmark | Rung | n | median tok | p99 tok | at-budget | at-budget % | loops | empty |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")

    for benchmark_id, label, budget, context_length in BENCHMARKS:
        for rung in RUNGS:
            cells = select_cells(
                run_dirs,
                benchmark=benchmark_id,
                reasoning_budget=budget,
                subset_contains=SUBSETS.get(benchmark_id, "third_"),
                quantization=rung,
                context_length=context_length,
            )
            if not cells:
                continue
            stats = analyze_responses([c.run_dir for c in cells], reasoning_budget=budget)
            median_tokens = (
                f"{stats.median_completion_tokens:,.0f}"
                if stats.median_completion_tokens is not None
                else "—"
            )
            p99 = (
                f"{stats.p99_completion_tokens:,.0f}"
                if stats.p99_completion_tokens is not None
                else "—"
            )
            pct = (
                f"{stats.at_budget_fraction * 100:.1f}%"
                if stats.at_budget_fraction is not None
                else "—"
            )
            lines.append(
                f"| {label} | {rung} | {stats.n_responses} | {median_tokens} | {p99} | "
                f"{stats.at_budget} | {pct} | {stats.answer_channel_loops} | "
                f"{stats.empty_answers} |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/reasoning_length.md"))
    parser.add_argument("--stdout", action="store_true", help="print instead of writing a file")
    args = parser.parse_args()

    report = build_report(args.runs)
    if args.stdout:
        print(report)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
