#!/usr/bin/env python3
"""The agent ladder: mini-SWE over agent_repo_tasks, six rungs, one table.

Cells are selected by the full agent condition — benchmark, thinking budget
(8192, pinned from the BF16 pilot), harness, and harness limit profile — so
neither the unbudgeted pilot, the budget-delivery probes (512/32), nor any
limit-test run can pool with the ladder. Pass rate and termination are
reported as independent axes: the LiveCodeBench result predicts the low rungs
fail by running OUT OF BUDGET, which is a different finding from reasoning
wrongly, and would otherwise be misread as "2-bit cannot do agentic work".

    uv run python scripts/evaluations/agent_ladder_table.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qeval.analysis.ladder import paired_mcnemar, pool_metric, with_holm
from qeval.analysis.paper_pack import (
    AGENT_SPEC,
    REFERENCE_RUNG,
    RUNGS,
    agent_termination_counts,
    ladder_run_dirs,
    spec_cells,
)


def _mean(values: dict[str, float]) -> float:
    return sum(values.values()) / len(values) if values else float("nan")


def build_report(runs_root: Path) -> str:
    run_dirs = ladder_run_dirs(runs_root)
    lines = ["# Agent ladder (mini-SWE, agent_repo_tasks)", ""]
    lines.append(
        f"20 self-validating repo tasks per rung, thinking budget "
        f"{AGENT_SPEC.reasoning_budget} tokens/request (sized by the BF16 pilot), "
        f"harness limits `{AGENT_SPEC.harness_profile}`. Outcome and termination "
        "are independent axes: `budget_exhausted` is a *different finding* from a "
        "task the model got wrong."
    )
    lines.append("")
    lines.append("| Rung | pass rate | n | passed | budget_exhausted | harness_error | GPU-h |")
    lines.append("|---|---|---|---|---|---|---|")

    pooled_by_rung: dict[str, dict[str, float]] = {}
    for rung in RUNGS:
        cells = spec_cells(run_dirs, AGENT_SPEC, rung)
        pooled = pool_metric(cells, AGENT_SPEC.metric, binarize_at=AGENT_SPEC.binarize_at)
        pooled_by_rung[rung] = pooled
        if not pooled:
            lines.append(f"| {rung} | — | 0 | 0 | — | — | 0.00 |")
            continue
        terms = agent_termination_counts(cells)
        hours = sum(c.gpu_hours or 0.0 for c in cells)
        lines.append(
            f"| {rung} | {_mean(pooled):.3f} | {len(pooled)} | "
            f"{sum(1 for v in pooled.values() if v >= 1.0)} | "
            f"{terms.get('budget_exhausted', 0)} | {terms.get('harness_error', 0)} | "
            f"{hours:.2f} |"
        )
    lines.append("")

    reference = pooled_by_rung.get(REFERENCE_RUNG)
    if reference:
        lines.append(f"## Paired comparisons vs {REFERENCE_RUNG}")
        lines.append("")
        lines.append(
            "Exact-binomial McNemar on the tasks both rungs scored, Holm-corrected "
            "across the five comparisons. n=20 resolves only large gaps: a null "
            "here is 'not a catastrophic break', never 'equivalent'."
        )
        lines.append("")
        lines.append("| Comparison | n | discordant | p | p (Holm) |")
        lines.append("|---|---|---|---|---|")
        results = [
            paired_mcnemar(reference, pooled_by_rung[rung], rung)
            for rung in RUNGS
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
    parser.add_argument("--output", type=Path, default=Path("reports/agent_ladder.md"))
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
