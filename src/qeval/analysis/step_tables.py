"""Markdown tables for the final-board step analysis, read from features.jsonl."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median

from qeval.analysis.failure_stage import FAILURE_STAGES
from qeval.analysis.final_board import BOARD_PROFILE, RAISED_WALL_PROFILE, REFERENCE_RUNG
from qeval.analysis.step_pipeline import load_features
from qeval.analysis.step_stats import (
    FEATURE_METRICS,
    SeedSummary,
    by_cell,
    paired_feature_deltas,
    per_seed_outcome_mcnemar,
    relax_board,
    rows_of_profile,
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


def board_outcomes_table(rows: Rows, *, label: str = "SWE-bench Verified shard_00") -> str:
    seeds = seeds_of(rows)
    cells = by_cell(rows)
    lines = [
        f"# Board outcomes ({label}, per seed)",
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


def wall_relaxed_table(rows: Rows) -> str:
    """Board with the 3600 s wall relaxed (raised-wall cell substituted per rung × seed)."""
    relaxed = relax_board(rows)
    seeds = seeds_of(relaxed.rows)
    lines = [
        "# Board with the wall relaxed (per seed)",
        "",
        f"Each board cell's wall-cut tasks (stage wall_cut_runaway / wall_cut_pace) are "
        f"replaced by the same rung × seed × instance re-run under `{RAISED_WALL_PROFILE}` "
        f"(6 h wall, same step limit). Substitution is per (rung, seed); profiles and seeds "
        "are never pooled. Caveat (journal 10-15): a re-run re-rolls the trajectory as well "
        "as raising the wall, so this measures both together; the 3600 s re-run control "
        "has not been run.",
        "",
        *_header(
            [
                "rung",
                "seed",
                "resolved board → relaxed",
                "wall cuts re-run",
                "re-runs resolved",
                "…needing > 1 h",
                "wall-cut again",
                "step-cut",
                "pending",
            ]
        ),
    ]
    for c in relaxed.cells:
        lines.append(
            f"| {c.rung} | {c.seed} | {c.board_resolved} → {c.relaxed_resolved} | "
            f"{c.substituted}/{c.wall_cut} | {c.rerun_resolved} | {c.rerun_resolved_over_hour} | "
            f"{c.rerun_wall_cut_again} | {c.rerun_step_cut} | {len(c.pending)} |"
        )
    lines += ["", "## Resolve rate per rung (per seed, mean ± sd)", ""]
    lines += _header(
        [
            "rung",
            f"board % {' / '.join(map(str, seeds))}",
            "mean",
            f"relaxed % {' / '.join(map(str, seeds))}",
            "mean",
        ]
    )
    for rung in rungs_of(relaxed.rows):
        mine = [c for c in relaxed.cells if c.rung == rung]
        b = [100 * c.board_resolved / c.n for c in mine]
        r = [100 * c.relaxed_resolved / c.n for c in mine]
        lines.append(
            f"| {rung} | {' / '.join(_fmt(x, 0) for x in b)} | {_fmt(sum(b) / len(b))} | "
            f"{' / '.join(_fmt(x, 0) for x in r)} | {_fmt(sum(r) / len(r))} |"
        )
    lines += ["", f"## Paired McNemar vs {REFERENCE_RUNG} on the relaxed board (per seed)", ""]
    lines += _header(["seed", "rung", "n pairs", "only BF16", "only rung", "p", "p (Holm)"])
    for seed, results in per_seed_outcome_mcnemar(relaxed.rows).items():
        for res in results:
            lines.append(
                f"| {seed} | {res.label} | {res.n_pairs} | {res.only_reference_correct} | "
                f"{res.only_comparison_correct} | {res.p_value:.3f} | {_fmt(res.p_value_holm, 3)} |"
            )
    dist = stage_distribution(relaxed.rows)
    rungs = rungs_of(relaxed.rows)
    lines += ["", "## Failure stages on the relaxed board (per seed; mean ± sd)", ""]
    lines += _header(["stage", *rungs])
    for stage in FAILURE_STAGES:
        lines.append(
            f"| {stage.value} | "
            + " | ".join(_summary_cell(dist[r].get(stage), seeds, 1) for r in rungs)
            + " |"
        )
    return "\n".join(lines) + "\n"


TABLES = {
    "board_outcomes.md": board_outcomes_table,
    "failure_stages.md": failure_stages_table,
    "trajectory_features.md": trajectory_features_table,
    "localization.md": localization_table,
    "violations.md": violations_table,
}


def write_tables(output_dir: Path) -> list[Path]:
    all_rows = load_features(output_dir / "features.jsonl")
    rows = rows_of_profile(all_rows, BOARD_PROFILE)
    provenance = output_dir / "provenance.json"
    board = json.loads(provenance.read_text()).get("board") if provenance.exists() else None
    label = board["label"] if board else "SWE-bench Verified shard_00"
    written = []
    for name, build in TABLES.items():
        path = output_dir / name
        text = (
            board_outcomes_table(rows, label=label)
            if build is board_outcomes_table
            else build(rows)
        )
        path.write_text(text)
        written.append(path)
    n_cell = len(rows_of_profile(all_rows, RAISED_WALL_PROFILE))
    if n_cell:
        path = output_dir / "wall_relaxed.md"
        path.write_text(wall_relaxed_table(all_rows))
        written.append(path)
    summary = {
        "n_rows": len(rows),
        "n_raised_wall_rows": n_cell,
        "rungs": rungs_of(rows),
        "seeds": seeds_of(rows),
    }
    (output_dir / "tables_manifest.json").write_text(json.dumps(summary, indent=1) + "\n")
    return written


__all__ = ["TABLES", "wall_relaxed_table", "write_tables"]
