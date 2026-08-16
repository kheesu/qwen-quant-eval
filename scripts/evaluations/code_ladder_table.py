#!/usr/bin/env python3
"""Pool the code ladder (HumanEval+, MBPP+, LiveCodeBench) into a paper table.

Cells are identified by the CONDITION they ran under — benchmark, quantization,
a frozen ``third_*`` id-list, the per-benchmark thinking budget, and the context
length — never by run-directory name. The pre-ladder Q8 runs share the naming
pattern and ran with no thinking budget; selecting by name would pool them with
the ladder and compare precisions at different budgets, which is the one
variable already shown to dominate measured code accuracy.

Writes markdown to reports/ (or stdout with --stdout).

    uv run python scripts/evaluations/code_ladder_table.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qeval.analysis.ladder import (
    STRICT_PASS_THRESHOLD,
    at_budget_count,
    load_example_metadata,
    paired_mcnemar,
    pool_metric,
    select_cells,
    slice_means,
    with_holm,
)

# The rungs, largest to smallest. Labels are the `model.quantization` values.
RUNGS = ["BF16", "Q8_0", "Q4_K_M", "Q3_K_M", "IQ3_XS", "IQ2_M"]
REFERENCE_RUNG = "BF16"

# Budgets are per benchmark and held constant across quantizations: lower-bit
# models inflate chain-of-thought, so an unequal thinking allowance would
# measure budget rather than precision.
BENCHMARKS = [
    ("humaneval-plus", "HumanEval+", 24576),
    ("mbpp-plus", "MBPP+", 49152),
    ("livecodebench", "LiveCodeBench", 98304),
]
LADDER_CONTEXT_LENGTH = 131072
CODE_METRIC = "tests_passed_ratio"


def _mean(values: dict[str, float]) -> float:
    return sum(values.values()) / len(values) if values else float("nan")


def build_report(runs_root: Path, datasets_root: Path) -> str:
    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    lines: list[str] = ["# Code ladder", ""]
    lines.append(
        "Strict pass@1 (an item counts only if every test passed), pooled over the "
        "three frozen thirds. Cells selected by condition: subset `third_*`, the "
        "per-benchmark thinking budget, and context length "
        f"{LADDER_CONTEXT_LENGTH}."
    )
    lines.append("")

    pooled_by_benchmark: dict[str, dict[str, dict[str, float]]] = {}
    cells_by_benchmark: dict[str, dict[str, list]] = {}

    header = "| Rung | " + " | ".join(label for _, label, _ in BENCHMARKS) + " |"
    lines.append(header)
    lines.append("|---" * (len(BENCHMARKS) + 1) + "|")
    for rung in RUNGS:
        row = [rung]
        for benchmark_id, _, budget in BENCHMARKS:
            cells = select_cells(
                run_dirs,
                benchmark=benchmark_id,
                reasoning_budget=budget,
                subset_contains="third_",
                quantization=rung,
                context_length=LADDER_CONTEXT_LENGTH,
            )
            pooled = pool_metric(cells, CODE_METRIC, binarize_at=STRICT_PASS_THRESHOLD)
            pooled_by_benchmark.setdefault(benchmark_id, {})[rung] = pooled
            cells_by_benchmark.setdefault(benchmark_id, {})[rung] = cells
            row.append(f"{_mean(pooled):.4f}" if pooled else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Item counts and cost, so an incomplete board is visible rather than
    # silently averaged over fewer items.
    lines.append("## Coverage and cost")
    lines.append("")
    lines.append("| Benchmark | Rung | n | cells | at-budget | GPU-h |")
    lines.append("|---|---|---|---|---|---|")
    for benchmark_id, label, _ in BENCHMARKS:
        for rung in RUNGS:
            cells = cells_by_benchmark[benchmark_id][rung]
            pooled = pooled_by_benchmark[benchmark_id][rung]
            hours = sum(c.gpu_hours or 0.0 for c in cells)
            lines.append(
                f"| {label} | {rung} | {len(pooled)} | {len(cells)} | "
                f"{at_budget_count(cells)} | {hours:.2f} |"
            )
    lines.append("")

    lines.append(f"## Paired comparisons vs {REFERENCE_RUNG}")
    lines.append("")
    lines.append(
        "Exact-binomial McNemar on the items both rungs scored. `discordant` is "
        f"(only {REFERENCE_RUNG} correct)/(only comparison correct). Holm-Bonferroni "
        "is applied across the five comparisons *within* one benchmark; the "
        "corrected values must not then be combined across benchmarks, which "
        "share items and correlated models."
    )
    lines.append("")
    lines.append("| Benchmark | Comparison | n | discordant | p | p (Holm) |")
    lines.append("|---|---|---|---|---|---|")
    for benchmark_id, label, _ in BENCHMARKS:
        reference = pooled_by_benchmark[benchmark_id][REFERENCE_RUNG]
        if not reference:
            continue
        results = [
            paired_mcnemar(reference, pooled_by_benchmark[benchmark_id][rung], rung)
            for rung in RUNGS
            if rung != REFERENCE_RUNG and pooled_by_benchmark[benchmark_id][rung]
        ]
        for result in with_holm(results):
            holm = f"{result.p_value_holm:.5f}" if result.p_value_holm is not None else "—"
            lines.append(
                f"| {label} | {REFERENCE_RUNG} vs {result.label} | {result.n_pairs} | "
                f"{result.only_reference_correct}/{result.only_comparison_correct} | "
                f"{result.p_value:.5f} | {holm} |"
            )
    lines.append("")

    # Difficulty slices for LiveCodeBench: this is where the 2-bit break lives,
    # and where a saturated benchmark can be seen carrying no information.
    metadata = load_example_metadata("livecodebench", datasets_root)
    if metadata:
        lines.append("## LiveCodeBench by difficulty")
        lines.append("")
        lines.append(
            "Descriptive only. A slice moves by ~10 points on this subset, so no "
            "call should be made from one — see notes/journal/2026-08-12.md."
        )
        lines.append("")
        difficulties = ["easy", "medium", "hard"]
        lines.append("| Rung | " + " | ".join(difficulties) + " |")
        lines.append("|---" * (len(difficulties) + 1) + "|")
        for rung in RUNGS:
            sliced = slice_means(pooled_by_benchmark["livecodebench"][rung], metadata, "difficulty")
            row = [rung]
            for name in difficulties:
                mean, count = sliced.get(name, (float("nan"), 0))
                row.append(f"{mean:.3f} (n={count})" if count else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("reports/code_ladder.md"))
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
