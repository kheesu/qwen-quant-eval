"""Markdown tables for the final-board step analysis, read from features.jsonl."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median

from qeval.analysis.failure_stage import FAILURE_STAGES
from qeval.analysis.final_board import REFERENCE_RUNG
from qeval.analysis.step_pipeline import load_features
from qeval.analysis.step_stats import (
    FEATURE_METRICS,
    SeedSummary,
    by_cell,
    paired_feature_deltas,
    per_seed_outcome_mcnemar,
    rungs_of,
    seeds_of,
    stage_agreement,
    stage_distribution,
    violation_rates,
)
from qeval.analysis.trajectory_features import TrajectoryFeatures

Rows = Sequence[TrajectoryFeatures]


def _fmt(x: float | None, nd: int = 1) -> str:
    if x is None or x != x:
        return "—"
    return f"{x:.{nd}f}"


def _seed_cells(values: Mapping[int, float], seeds: Sequence[int], nd: int = 0) -> str:
    return " / ".join(_fmt(values[s], nd) if s in values else "—" for s in seeds)


def _summary_cell(s: SeedSummary | None, seeds: Sequence[int], nd: int) -> str:
    if s is None:
        return "—"
    return f"{_seed_cells(s.per_seed, seeds, nd)} ({_fmt(s.mean, nd)} ± {_fmt(s.sd, nd)})"


def _header(columns: Sequence[str]) -> list[str]:
    return ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]


def board_outcomes_table(rows: Rows) -> str:
    seeds = seeds_of(rows)
    cells = by_cell(rows)
    lines = [
        "# Board outcomes (SWE-bench Verified shard_00, per seed)",
        "",
        "Resolve counts per seed, then the paired-by-instance exact McNemar test "
        f"against {REFERENCE_RUNG} within each seed (Holm over the rungs within the "
        "seed). Seeds are separate boards and are never pooled.",
        "",
        *_header(["rung", f"resolved {' / '.join(map(str, seeds))}", "mean %", "sd"]),
    ]
    for rung in rungs_of(rows):
        counts: dict[int, float] = {}
        pct: list[float] = []
        for s in seeds:
            cell = cells.get((rung, s))
            if not cell:
                continue
            counts[s] = float(sum(r.resolved for r in cell.values()))
            pct.append(100 * counts[s] / len(cell))
        m = sum(pct) / len(pct) if pct else float("nan")
        sd = (sum((p - m) ** 2 for p in pct) / (len(pct) - 1)) ** 0.5 if len(pct) > 1 else 0.0
        lines.append(f"| {rung} | {_seed_cells(counts, seeds)} | {_fmt(m)} | {_fmt(sd)} |")
    lines += ["", f"## Paired McNemar vs {REFERENCE_RUNG} (per seed)", ""]
    lines += _header(["seed", "rung", "n pairs", "only BF16", "only rung", "p", "p (Holm)"])
    for seed, results in per_seed_outcome_mcnemar(rows).items():
        for r in results:
            lines.append(
                f"| {seed} | {r.label} | {r.n_pairs} | {r.only_reference_correct} | "
                f"{r.only_comparison_correct} | {r.p_value:.3f} | {_fmt(r.p_value_holm, 3)} |"
            )
    return "\n".join(lines) + "\n"


def failure_stages_table(rows: Rows) -> str:
    seeds = seeds_of(rows)
    rungs = rungs_of(rows)
    dist = stage_distribution(rows)
    lines = [
        "# Failure stages (per seed counts; mean ± sd across seeds)",
        "",
        "wall_cut_runaway = killed inside one model call decoding ≥ 8192 tokens; "
        "wall_cut_pace = cut by the wall between steps or inside a short call; "
        "step_cut = 75 calls; submitted_* / f2p_fail / p2p_regression = submitted patches "
        "by how the official harness scored them.",
        "",
        *_header(["stage", *rungs]),
    ]
    for stage in FAILURE_STAGES:
        cells = [_summary_cell(dist[rung].get(stage), seeds, 1) for rung in rungs]
        lines.append(f"| {stage.value} | " + " | ".join(cells) + " |")
    lines += ["", "## Stage agreement on instances both rungs failed (per seed)", ""]
    lines += _header(["rung", "seed", "both failed", "same stage", "transitions"])
    for (rung, seed), info in stage_agreement(rows).items():
        table = info["table"]
        assert isinstance(table, dict)
        transitions = ", ".join(f"{k}: {v}" for k, v in table.items())
        lines.append(
            f"| {rung} | {seed} | {info['n_both_failed']} | {info['same_stage']} | {transitions} |"
        )
    return "\n".join(lines) + "\n"


def trajectory_features_table(rows: Rows) -> str:
    seeds = seeds_of(rows)
    cells = by_cell(rows)
    lines = [
        f"# Trajectory features (medians per rung, per seed) and paired deltas vs {REFERENCE_RUNG}",
        "",
        "Deltas are per-instance (rung − BF16) within a seed, mean with a 95% percentile "
        "bootstrap CI; three seeds shown side by side, never pooled.",
        "",
    ]
    for metric, fn in FEATURE_METRICS.items():
        lines += [f"## {metric}", ""]
        lines += _header(
            [
                "rung",
                f"median {' / '.join(map(str, seeds))}",
                "Δ vs BF16 per seed (mean [95% CI], n)",
            ]
        )
        deltas = {(d.rung, d.seed): d for d in paired_feature_deltas(rows, metric)}
        for rung in rungs_of(rows):
            meds: dict[int, float] = {}
            for s in seeds:
                raw = (fn(r) for r in cells.get((rung, s), {}).values())
                vals = [v for v in raw if v is not None]
                if vals:
                    meds[s] = median(vals)
            delta_cells = []
            for s in seeds:
                d = deltas.get((rung, s))
                if d is None or d.delta is None:
                    delta_cells.append("—")
                else:
                    ci = d.delta
                    delta_cells.append(
                        f"{ci.point:+.2f} [{ci.low:+.2f}, {ci.high:+.2f}] n={d.n_pairs}"
                    )
            lines.append(f"| {rung} | {_seed_cells(meds, seeds, 1)} | {' ; '.join(delta_cells)} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def localization_table(rows: Rows) -> str:
    seeds = seeds_of(rows)
    cells = by_cell(rows)
    lines = [
        "# Gold-patch-grounded localization (per seed)",
        "",
        "gold view = first step that reads/greps a file the reference patch touches; "
        "gold edit = first edit to one; patch touches gold = submitted patch includes ≥1 "
        "gold file.",
        "",
        *_header(
            [
                "rung",
                "seed",
                "n",
                "never viewed gold",
                "never edited gold",
                "median gold-view step",
                "median gold-edit step",
                "patch touches gold",
                "patch recall (mean)",
                "non-gold files in patch (mean)",
                "resolved | touches gold",
                "resolved | not",
            ]
        ),
    ]
    for rung in rungs_of(rows):
        for seed in seeds:
            cell = list(cells.get((rung, seed), {}).values())
            if not cell:
                continue
            n = len(cell)
            views = [r.first_gold_view_step for r in cell if r.first_gold_view_step is not None]
            edits = [r.first_gold_edit_step for r in cell if r.first_gold_edit_step is not None]
            touch = [r for r in cell if r.patch_touches_gold]
            submitted = [r for r in cell if r.patch_files]
            not_touch = [r for r in submitted if not r.patch_touches_gold]
            recall = [r.patch_gold_recall for r in cell if r.patch_gold_recall is not None]
            view_med = _fmt(median(views) if views else None)
            edit_med = _fmt(median(edits) if edits else None)
            recall_mean = _fmt(sum(recall) / len(recall) if recall else None, 2)
            nongold = sum(r.patch_nongold_files for r in submitted)
            nongold_mean = _fmt(nongold / len(submitted) if submitted else None, 2)
            lines.append(
                f"| {rung} | {seed} | {n} | {n - len(views)} | {n - len(edits)} | "
                f"{view_med} | {edit_med} | {len(touch)} | {recall_mean} | {nongold_mean} | "
                f"{sum(r.resolved for r in touch)}/{len(touch)} | "
                f"{sum(r.resolved for r in not_touch)}/{len(not_touch)} |"
            )
    return "\n".join(lines) + "\n"


def violations_table(rows: Rows) -> str:
    seeds = seeds_of(rows)
    rungs = rungs_of(rows)
    rates = violation_rates(rows)
    lines = [
        "# Constraint-check violation rates",
        "",
        "Fraction of trajectories with ≥1 violation of each check, per seed "
        "(mean ± sd across seeds).",
        "",
        *_header(["check", *rungs]),
    ]
    for check, per_rung in rates.items():
        cells = [_summary_cell(per_rung.get(rung), seeds, 2) for rung in rungs]
        lines.append(f"| {check} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


TABLES = {
    "board_outcomes.md": board_outcomes_table,
    "failure_stages.md": failure_stages_table,
    "trajectory_features.md": trajectory_features_table,
    "localization.md": localization_table,
    "violations.md": violations_table,
}


def write_tables(output_dir: Path) -> list[Path]:
    rows = load_features(output_dir / "features.jsonl")
    written = []
    for name, build in TABLES.items():
        path = output_dir / name
        path.write_text(build(rows))
        written.append(path)
    summary = {"n_rows": len(rows), "rungs": rungs_of(rows), "seeds": seeds_of(rows)}
    (output_dir / "tables_manifest.json").write_text(json.dumps(summary, indent=1) + "\n")
    return written


__all__ = ["TABLES", "write_tables"]
