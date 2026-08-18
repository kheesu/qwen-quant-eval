#!/usr/bin/env python3
"""Pool BFCL ladder cells into a per-rung table.

Cells are identified by the CONDITION they ran under — the resolved config must
point at a frozen ``ladder_third_*`` id-list AND carry the 16384 thinking budget
— not by run-directory name or item count. The 2026-08-11 timing probe shares
the naming pattern, overlaps the ladder subset by 18 of its 44 items, and ran
with no budget; identifying cells by name or by membership silently mixes it in
and drags that rung down by several points.

Selection and pooling now live in ``qeval.analysis.ladder`` so the code ladder
uses the same rule and both are covered by tests. This script is the BFCL-shaped
presentation of it, plus the two things BFCL needs that the code board does not:
relevance must never be pooled with AST, and should-not-call is reported
separately. The full BFCL pool is 1120 do-not-call against 16 do-call, where a
model that never calls anything scores 98.6%; the frozen subset rebalances that
to 60/16, but the two metrics still answer different questions.

    uv run python scripts/evaluations/bfcl_ladder_table.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qeval.analysis.ladder import (
    at_budget_count,
    load_example_metadata,
    paired_mcnemar,
    pool_metric,
    select_cells,
    with_holm,
)

# The condition spec lives in qeval.analysis.paper_pack, shared with the code
# board, the figures, and the run manifest.
from qeval.analysis.paper_pack import BFCL_SPEC, REFERENCE_RUNG, RUNGS

BUDGET = BFCL_SPEC.reasoning_budget
SUBSET = BFCL_SPEC.subset_contains
BENCHMARK = BFCL_SPEC.benchmark_id
METRIC = BFCL_SPEC.metric


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _slices(pooled: dict[str, float], metadata: dict[str, dict]) -> dict[str, list[float]]:
    """Split pooled values into BFCL's scoring groups.

    `possible_answer` is the AST slice; `relevance` splits further by whether a
    call was expected at all.
    """
    groups: dict[str, list[float]] = {}
    for example_id, value in pooled.items():
        entry = metadata.get(example_id)
        if entry is None:
            continue
        scoring = (entry["metadata"] or {}).get("scoring")
        if scoring is None:
            continue
        groups.setdefault(str(scoring), []).append(value)
        if scoring == "relevance":
            expected_call = (entry["expected"] or {}).get("tool_call_expected")
            groups.setdefault("should_call" if expected_call else "should_not", []).append(value)
    return groups


def build_report(runs_root: Path, datasets_root: Path) -> str:
    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    metadata = load_example_metadata(BENCHMARK, datasets_root)

    lines = ["# BFCL ladder", ""]
    lines.append(
        f"Pooled over the three frozen `{SUBSET}*` cells at a {BUDGET}-token thinking "
        "budget. AST (`possible_answer`) and relevance are reported separately on "
        "purpose — they answer different questions and pooling them rewards a model "
        "that never calls anything."
    )
    lines.append("")
    lines.append("| Rung | overall | AST | relevance | should-not-call | n | at-budget | GPU-h |")
    lines.append("|---|---|---|---|---|---|---|---|")

    pooled_by_rung: dict[str, dict[str, float]] = {}
    ast_by_rung: dict[str, dict[str, float]] = {}
    should_not_by_rung: dict[str, dict[str, float]] = {}

    for rung in RUNGS:
        cells = select_cells(
            run_dirs,
            benchmark=BENCHMARK,
            seed=42,  # the published board's seed; replications select their own
            reasoning_budget=BUDGET,
            subset_contains=SUBSET,
            quantization=rung,
        )
        pooled = pool_metric(cells, METRIC)
        pooled_by_rung[rung] = pooled
        if not pooled:
            lines.append(f"| {rung} | — | — | — | — | 0 | 0 | 0.00 |")
            continue
        groups = _slices(pooled, metadata)
        # Keep the per-example view of each slice for the paired tests below.
        ast_by_rung[rung] = {
            k: v
            for k, v in pooled.items()
            if (metadata.get(k, {}).get("metadata") or {}).get("scoring") == "possible_answer"
        }
        should_not_by_rung[rung] = {
            k: v
            for k, v in pooled.items()
            if (metadata.get(k, {}).get("metadata") or {}).get("scoring") == "relevance"
            and not (metadata.get(k, {}).get("expected") or {}).get("tool_call_expected")
        }
        hours = sum(c.gpu_hours or 0.0 for c in cells)
        lines.append(
            f"| {rung} | {_mean(list(pooled.values())):.4f} | "
            f"{_mean(groups.get('possible_answer', [])):.3f} | "
            f"{_mean(groups.get('relevance', [])):.3f} | "
            f"{_mean(groups.get('should_not', [])):.3f} | "
            f"{len(pooled)} | {at_budget_count(cells)} | {hours:.2f} |"
        )
    lines.append("")

    # The sign tests the original script never had: the journal's BFCL claim is
    # "nothing is significantly different from BF16", which is a statistical
    # claim that was being made from means alone.
    for title, board in (
        ("AST slice", ast_by_rung),
        ("should-not-call slice", should_not_by_rung),
    ):
        reference = board.get(REFERENCE_RUNG)
        if not reference:
            continue
        lines.append(f"## Paired comparisons vs {REFERENCE_RUNG} — {title}")
        lines.append("")
        lines.append("| Comparison | n | discordant | p | p (Holm) |")
        lines.append("|---|---|---|---|---|")
        results = [
            paired_mcnemar(reference, board[rung], rung)
            for rung in RUNGS
            if rung != REFERENCE_RUNG and board.get(rung)
        ]
        for result in with_holm(results):
            holm = f"{result.p_value_holm:.4f}" if result.p_value_holm is not None else "—"
            lines.append(
                f"| {REFERENCE_RUNG} vs {result.label} | {result.n_pairs} | "
                f"{result.only_reference_correct}/{result.only_comparison_correct} | "
                f"{result.p_value:.4f} | {holm} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("reports/bfcl_ladder.md"))
    parser.add_argument("--stdout", action="store_true", help="print instead of writing a file")
    args = parser.parse_args()

    report = build_report(args.runs, args.datasets)
    if args.stdout:
        print(report)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
