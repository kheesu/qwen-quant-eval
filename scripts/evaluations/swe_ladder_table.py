#!/usr/bin/env python3
"""The SWE-bench Lite agent ladder: four rungs over the frozen ladder60
subset, one table (journal 08-18 §2).

Cells are selected by the full condition — benchmark, seed, the unbudgeted
generation (a condition, not a missing value), harness, and limit profile —
so pilot cells (`swe_bench_lite_pilot*`) and any future budgeted or re-limited
board can never pool in. Outcome and termination are independent axes, and
the per-task step counts are reported because the 08-18/19 finding lives
there: the 2-bit rung matches outcomes while spending ~1.5x the steps.

    uv run python scripts/evaluations/swe_ladder_table.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from qeval.analysis.ladder import paired_mcnemar, pool_metric, with_holm
from qeval.analysis.paper_pack import (
    REFERENCE_RUNG,
    SWE_AGENT_SPEC,
    SWE_RUNGS,
    agent_termination_counts,
    ladder_run_dirs,
    spec_cells,
)


def _mean(values: dict[str, float]) -> float:
    return sum(values.values()) / len(values) if values else float("nan")


def _step_medians(cells: list) -> tuple[float, float]:  # noqa: ANN001
    calls: list[int] = []
    for cell in cells:
        path = cell.run_dir / "agent_results.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                calls.append(int(json.loads(line).get("model_calls") or 0))
    if not calls:
        return float("nan"), float("nan")
    return statistics.median(calls), float(sorted(calls)[int(0.9 * (len(calls) - 1))])


def build_report(runs_root: Path) -> str:
    run_dirs = ladder_run_dirs(runs_root)
    lines = [
        "# SWE-bench Lite agent ladder (mini-SWE, ladder60)",
        "",
        f"60 frozen repo-stratified instances (`subsets/ladder60.json`, seed 42 "
        f"selection), agent in the official digest-pinned per-instance container, "
        f"scored by the official SWE-bench harness. Harness limits "
        f"`{SWE_AGENT_SPEC.harness_profile}`; generation unbudgeted (recorded "
        "condition — identical across rungs). Unscored cells are evaluation-"
        "infrastructure outcomes, excluded from n, never zeros.",
        "",
        "| Rung | resolve rate | n | resolved | budget_exhausted | harness_error "
        "| steps med | steps p90 | GPU-h |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    pooled_by_rung: dict[str, dict[str, float]] = {}
    for rung in SWE_RUNGS:
        cells = spec_cells(run_dirs, SWE_AGENT_SPEC, rung)
        pooled = pool_metric(cells, SWE_AGENT_SPEC.metric, binarize_at=0.5)
        pooled_by_rung[rung] = pooled
        if not pooled:
            lines.append(f"| {rung} | — | 0 | 0 | — | — | — | — | — |")
            continue
        terms = agent_termination_counts(cells)
        med, p90 = _step_medians(cells)
        hours = sum(c.gpu_hours or 0.0 for c in cells)
        lines.append(
            f"| {rung} | {_mean(pooled):.3f} | {len(pooled)} | "
            f"{sum(1 for v in pooled.values() if v >= 1.0)} | "
            f"{terms.get('budget_exhausted', 0)} | {terms.get('harness_error', 0)} | "
            f"{med:.0f} | {p90:.0f} | {hours:.2f} |"
        )
    lines.append("")

    reference = pooled_by_rung.get(REFERENCE_RUNG)
    if reference:
        lines.append(f"## Paired comparisons vs {REFERENCE_RUNG}")
        lines.append("")
        lines.append(
            "Exact-binomial McNemar on the instances both rungs scored, "
            "Holm-corrected across the three comparisons. At n=60 this resolves "
            "~15-20-point gaps (the LCB break was 15): a null licenses 'no break "
            "at this horizon', never 'equivalent'."
        )
        lines.append("")
        lines.append("| Comparison | n | discordant | p | p (Holm) |")
        lines.append("|---|---|---|---|---|")
        results = [
            paired_mcnemar(reference, pooled_by_rung[rung], rung)
            for rung in SWE_RUNGS
            if rung != REFERENCE_RUNG and pooled_by_rung[rung]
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
    parser.add_argument("--output", type=Path, default=Path("reports/swe_ladder.md"))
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
