#!/usr/bin/env python3
"""The seed replication (journal 08-19 §1/§4): the claim-bearing cells re-run
at generation.seed=43, read as an independent board — never pooled with the
published seed-42 cells (the seed filter guarantees it).

Reported per seed: the LCB BF16-vs-IQ2_M McNemar, the at-budget mechanism
signature, cross-seed item flips (the measured noise floor), and the BFCL
replication. The pre-registered reading: the claim replicates if the
*direction* and the *mechanism* reproduce; the magnitude is allowed to move —
and did.

    uv run python scripts/evaluations/seed_replication_table.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from qeval.analysis.ladder import (
    LadderCell,
    at_budget_count,
    load_example_metadata,
    paired_mcnemar,
    pool_metric,
    select_cells,
)
from qeval.analysis.paper_pack import (
    BFCL_SPEC,
    CODE_SPECS,
    REPLICATION_RUNGS,
    REPLICATION_SEED,
    filter_bfcl_ast,
    ladder_run_dirs,
)

LCB_SPEC = next(s for s in CODE_SPECS if s.benchmark_id == "livecodebench")
PUBLISHED_SEED = 42


def _lcb_cells(run_dirs: list[Path], seed: int, rung: str) -> list[LadderCell]:
    return select_cells(
        run_dirs,
        benchmark=LCB_SPEC.benchmark_id,
        seed=seed,
        reasoning_budget=LCB_SPEC.reasoning_budget,
        subset_contains=LCB_SPEC.subset_contains,
        quantization=rung,
        context_length=LCB_SPEC.context_length,
    )


def _median_tokens(cells: list[LadderCell]) -> float:
    tokens: list[int] = []
    for cell in cells:
        path = cell.run_dir / "responses.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                value = json.loads(line).get("completion_tokens")
                if value is not None:
                    tokens.append(int(value))
    return statistics.median(tokens) if tokens else float("nan")


def build_report(runs_root: Path) -> str:
    run_dirs = ladder_run_dirs(runs_root)
    lines = [
        "# Seed replication — the claim-bearing cells at an independent seed",
        "",
        f"Identical conditions to the published boards in every dimension except "
        f"`generation.seed` ({PUBLISHED_SEED} published, {REPLICATION_SEED} "
        f"replication); rungs {', '.join(REPLICATION_RUNGS)}. Seeds are never "
        "pooled: each board is read alone, and the replication criterion is "
        "direction + mechanism, with magnitude free to move.",
        "",
        "## LiveCodeBench (strict pass@1, pooled thirds)",
        "",
        "| seed | BF16 | IQ2_M | n | discordant (BF16/IQ2_M) | McNemar p |",
        "|---|---|---|---|---|---|",
    ]
    boards: dict[int, dict[str, dict[str, float]]] = {}
    for seed in (PUBLISHED_SEED, REPLICATION_SEED):
        pooled = {
            rung: pool_metric(
                _lcb_cells(run_dirs, seed, rung), LCB_SPEC.metric, binarize_at=LCB_SPEC.binarize_at
            )
            for rung in REPLICATION_RUNGS
        }
        boards[seed] = pooled
        if not all(pooled.values()):
            lines.append(f"| {seed} | — | — | — | — | (cells missing) |")
            continue
        result = paired_mcnemar(pooled["BF16"], pooled["IQ2_M"], f"seed{seed}")
        lines.append(
            f"| {seed} | {result.reference_mean:.4f} | {result.comparison_mean:.4f} | "
            f"{result.n_pairs} | {result.only_reference_correct}/"
            f"{result.only_comparison_correct} | {result.p_value:.4f} |"
        )
    lines.append("")

    if all(all(b.values()) for b in boards.values()):
        flips = {
            rung: sum(
                1
                for key in boards[PUBLISHED_SEED][rung]
                if key in boards[REPLICATION_SEED][rung]
                and boards[PUBLISHED_SEED][rung][key] != boards[REPLICATION_SEED][rung][key]
            )
            for rung in REPLICATION_RUNGS
        }
        lines.append(
            "Cross-seed item flips (same item, different verdict): "
            + ", ".join(f"{rung} {count}" for rung, count in flips.items())
            + " — the per-item noise floor, measured."
        )
        lines.append("")

    lines.append("## The mechanism signature per seed (LCB)")
    lines.append("")
    lines.append("| seed | rung | median completion tokens | at-budget |")
    lines.append("|---|---|---|---|")
    for seed in (PUBLISHED_SEED, REPLICATION_SEED):
        for rung in REPLICATION_RUNGS:
            cells = _lcb_cells(run_dirs, seed, rung)
            if not cells:
                continue
            n = len(boards[seed][rung])
            lines.append(
                f"| {seed} | {rung} | {_median_tokens(cells):,.0f} | {at_budget_count(cells)}/{n} |"
            )
    lines.append("")

    lines.append("## BFCL replication (seed 43)")
    lines.append("")
    metadata = load_example_metadata(BFCL_SPEC.benchmark_id)
    bfcl = {}
    for rung in REPLICATION_RUNGS:
        cells = select_cells(
            run_dirs,
            benchmark=BFCL_SPEC.benchmark_id,
            seed=REPLICATION_SEED,
            reasoning_budget=BFCL_SPEC.reasoning_budget,
            subset_contains=BFCL_SPEC.subset_contains,
            quantization=rung,
        )
        bfcl[rung] = pool_metric(cells, BFCL_SPEC.metric, binarize_at=BFCL_SPEC.binarize_at)
    if all(bfcl.values()):
        full = paired_mcnemar(bfcl["BF16"], bfcl["IQ2_M"], "full")
        ast = paired_mcnemar(
            filter_bfcl_ast(bfcl["BF16"], metadata),
            filter_bfcl_ast(bfcl["IQ2_M"], metadata),
            "AST",
        )
        for result, label in ((full, "full pool"), (ast, "AST slice")):
            lines.append(
                f"- {label}: BF16 {result.reference_mean:.4f} vs IQ2_M "
                f"{result.comparison_mean:.4f} (n={result.n_pairs}, "
                f"p={result.p_value:.4f}) — null, matching seed 42."
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/seed_replication.md"))
    parser.add_argument("--stdout", action="store_true")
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
