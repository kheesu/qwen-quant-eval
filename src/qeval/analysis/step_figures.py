"""Figures for the final-board step analysis (PNG + PDF, light surface).

Rung identity is a fixed categorical assignment (validated palette slots
1–4, never cycled): BF16 blue, Q8_0 orange, Q4_K_M aqua, IQ2_M yellow. Every
panel plots one measure; seeds appear as individual dots over a mean bar,
never pooled into one error bar. matplotlib is imported lazily.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from qeval.analysis.failure_stage import FailureStage
from qeval.analysis.figures import (
    BASELINE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    SURFACE,
    _save,
    _style_axes,
)
from qeval.analysis.final_board import BOARD_PROFILE, RAISED_WALL_PROFILE
from qeval.analysis.step_pipeline import load_features
from qeval.analysis.step_stats import (
    by_cell,
    paired_feature_deltas,
    relax_board,
    rows_of_profile,
    rungs_of,
    seeds_of,
    violation_rates,
)
from qeval.analysis.trajectory_features import TrajectoryFeatures
from qeval.analysis.trajectory_steps import ActionClass

RUNG_COLORS = {"BF16": "#2a78d6", "Q8_0": "#eb6834", "Q4_K_M": "#1baf7a", "IQ2_M": "#eda100"}
BAR_WIDTH = 0.6
STAGE_ORDER = [
    FailureStage.RESOLVED,
    FailureStage.F2P_FAIL,
    FailureStage.STEP_CUT,
    FailureStage.WALL_CUT_RUNAWAY,
    FailureStage.WALL_CUT_PACE,
    FailureStage.SUBMITTED_EMPTY,
]
STAGE_LABELS = {
    FailureStage.RESOLVED: "resolved",
    FailureStage.F2P_FAIL: "submitted, tests fail",
    FailureStage.STEP_CUT: "75-step limit",
    FailureStage.WALL_CUT_RUNAWAY: "wall: runaway call",
    FailureStage.WALL_CUT_PACE: "wall: pace",
    FailureStage.SUBMITTED_EMPTY: "empty submission",
}
ACTION_GROUPS = {
    "explore": (ActionClass.SEARCH, ActionClass.READ, ActionClass.NAVIGATE),
    "edit": (ActionClass.EDIT,),
    "test / run": (ActionClass.TEST, ActionClass.RUN),
    "scaffold / revert": (ActionClass.SCAFFOLD, ActionClass.REVERT),
}
DELTA_METRICS = [
    "n_steps",
    "completion_median",
    "low_content_fraction",
    "n_edits",
    "n_tests",
    "first_gold_edit_step",
    "violation_total",
]

Rows = Sequence[TrajectoryFeatures]


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _bar_with_seed_dots(
    ax: Any, x: float, per_seed: Sequence[float], color: str, *, width: float = BAR_WIDTH
) -> None:
    if not per_seed:
        return
    ax.bar(x, mean(per_seed), width=width, color=color, zorder=2, linewidth=0)
    offsets = [(-0.12, 0.0, 0.12)[i] if len(per_seed) == 3 else 0.0 for i in range(len(per_seed))]
    ax.scatter(
        [x + o for o in offsets],
        per_seed,
        s=18,
        color=INK_PRIMARY,
        edgecolor=SURFACE,
        linewidth=1.0,
        zorder=3,
    )


def _legend(ax: Any, rungs: Sequence[str]) -> None:
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=RUNG_COLORS[r], label=r) for r in rungs],
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
        fontsize=7,
        labelcolor=INK_SECONDARY,
    )


def failure_stage_figure(
    rows: Rows,
    output: Path,
    *,
    title: str | None = None,
) -> None:
    """One panel per stage; bars = mean count across seeds, dots = seeds."""
    plt = _plt()
    rungs, seeds, cells = rungs_of(rows), seeds_of(rows), by_cell(rows)
    n_tasks = max((len(c) for c in cells.values()), default=0)
    if title is None:
        what = f"mean of {len(seeds)} seeds, dots = seeds" if len(seeds) > 1 else f"seed {seeds[0]}"
        title = f"Where each attempt ended, by rung ({what})"
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), facecolor=SURFACE, sharey=False)
    for ax, stage in zip(axes.flat, STAGE_ORDER, strict=True):
        _style_axes(ax)
        peak = 0.0
        for i, rung in enumerate(rungs):
            per_seed = [
                float(sum(1 for r in cells[(rung, s)].values() if r.failure_stage == stage))
                for s in seeds
                if (rung, s) in cells
            ]
            peak = max([peak, *per_seed])
            _bar_with_seed_dots(ax, i, per_seed, RUNG_COLORS[rung])
        ax.set_xticks(range(len(rungs)), rungs, fontsize=7, rotation=30, ha="right")
        ax.set_title(STAGE_LABELS[stage], color=INK_PRIMARY, fontsize=8, loc="left")
        floor = 36 if stage == FailureStage.RESOLVED else 20
        ax.set_ylim(0, max(floor, peak + 2))
    label = f"instances of {n_tasks} (per seed)"
    axes[0][0].set_ylabel(label, color=INK_SECONDARY, fontsize=8)
    axes[1][0].set_ylabel(label, color=INK_SECONDARY, fontsize=8)
    fig.suptitle(
        title,
        color=INK_PRIMARY,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, output)


def gold_touch_figure(rows: Rows, output: Path) -> None:
    """Median step of first gold-file read and first gold-file edit; share that never did."""
    plt = _plt()
    rungs, seeds, cells = rungs_of(rows), seeds_of(rows), by_cell(rows)
    fig, (ax_view, ax_edit, ax_never) = plt.subplots(1, 3, figsize=(7.2, 2.8), facecolor=SURFACE)
    for ax in (ax_view, ax_edit, ax_never):
        _style_axes(ax)
        ax.set_xticks(range(len(rungs)), rungs, fontsize=7, rotation=30, ha="right")
    for i, rung in enumerate(rungs):
        views, edits, never = [], [], []
        for s in seeds:
            cell = list(cells.get((rung, s), {}).values())
            if not cell:
                continue
            v = [r.first_gold_view_step for r in cell if r.first_gold_view_step is not None]
            e = [r.first_gold_edit_step for r in cell if r.first_gold_edit_step is not None]
            views.append(float(median(v)) if v else 0.0)
            edits.append(float(median(e)) if e else 0.0)
            never.append(100.0 * (len(cell) - len(e)) / len(cell))
        _bar_with_seed_dots(ax_view, i, views, RUNG_COLORS[rung])
        _bar_with_seed_dots(ax_edit, i, edits, RUNG_COLORS[rung])
        _bar_with_seed_dots(ax_never, i, never, RUNG_COLORS[rung])
    ax_view.set_title(
        "median step: first read of a gold file", color=INK_PRIMARY, fontsize=8, loc="left"
    )
    ax_edit.set_title(
        "median step: first edit of a gold file", color=INK_PRIMARY, fontsize=8, loc="left"
    )
    ax_never.set_title("% never edited a gold file", color=INK_PRIMARY, fontsize=8, loc="left")
    ax_view.set_ylabel("step index", color=INK_SECONDARY, fontsize=8)
    ax_never.set_ylabel("% of instances", color=INK_SECONDARY, fontsize=8)
    fig.suptitle(
        "Localization against the reference patch (bar = mean of 3 seeds, dots = seeds)",
        color=INK_PRIMARY,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, output)


def tokens_per_call_figure(rows: Rows, output: Path) -> None:
    """ECDF of per-trajectory max completion tokens per rung; runaway kills as censored marks."""
    plt = _plt()
    rungs = rungs_of(rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.2), facecolor=SURFACE)
    _style_axes(ax)
    ax.set_xscale("log")
    for rung in rungs:
        values = sorted(
            float(r.completion_max) for r in rows if r.rung == rung and r.completion_max > 0
        )
        if not values:
            continue
        ys = [(i + 1) / len(values) for i in range(len(values))]
        ax.step(values, ys, where="post", color=RUNG_COLORS[rung], linewidth=2.0, label=rung)
        kills = [float(r.runaway_tokens) for r in rows if r.rung == rung and r.runaway_tokens]
        if kills:
            ax.scatter(
                kills,
                [1.04] * len(kills),
                marker="|",
                s=60,
                color=RUNG_COLORS[rung],
                linewidth=1.5,
                zorder=3,
            )
    ax.axvline(8192, color=BASELINE, linewidth=1.0, zorder=1)
    ax.text(8192 * 1.1, 0.08, "runaway threshold", fontsize=7, color=INK_MUTED)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(
        "largest completed model call in the trajectory (tokens, log)",
        color=INK_SECONDARY,
        fontsize=8,
    )
    ax.set_ylabel("fraction of trajectories", color=INK_SECONDARY, fontsize=8)
    ax.set_title(
        "Longest single generation per trajectory; ticks above = killed runaway calls "
        "(tokens at the kill)",
        color=INK_PRIMARY,
        fontsize=8,
        loc="left",
    )
    _legend(ax, rungs)
    fig.tight_layout()
    _save(fig, output)


def action_mix_figure(rows: Rows, output: Path) -> None:
    """Share of each action group by trajectory third, one panel per group, lines per rung."""
    plt = _plt()
    rungs = rungs_of(rows)
    groups = list(ACTION_GROUPS)
    fig, axes = plt.subplots(1, len(groups), figsize=(7.4, 2.6), facecolor=SURFACE, sharey=True)
    for ax, group in zip(axes, groups, strict=True):
        _style_axes(ax)
        for rung in rungs:
            per_third = [0.0, 0.0, 0.0]
            n = 0
            for r in rows:
                if r.rung != rung:
                    continue
                n += 1
                for b in range(3):
                    per_third[b] += sum(
                        r.action_fraction_by_third[a.value][b] for a in ACTION_GROUPS[group]
                    )
            if n:
                ys = [v / n for v in per_third]
                ax.plot(
                    [0, 1, 2],
                    ys,
                    color=RUNG_COLORS[rung],
                    linewidth=2.0,
                    marker="o",
                    markersize=5,
                    markeredgecolor=SURFACE,
                    markeredgewidth=1.0,
                    label=rung,
                )
        ax.set_xticks([0, 1, 2], ["first ⅓", "middle ⅓", "last ⅓"], fontsize=7)
        ax.set_title(group, color=INK_PRIMARY, fontsize=8, loc="left")
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("share of steps", color=INK_SECONDARY, fontsize=8)
    _legend(axes[-1], rungs)
    fig.suptitle(
        "What the agent does across the trajectory (mean over all trajectories of a rung)",
        color=INK_PRIMARY,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, output)


def violation_rate_figure(rows: Rows, output: Path) -> None:
    """Dot plot: per check, fraction of trajectories with >=1 violation, per rung (seed dots)."""
    plt = _plt()
    rungs, seeds = rungs_of(rows), seeds_of(rows)
    rates = violation_rates(rows)
    checks = [c for c in rates if any(rates[c][r].mean > 0.005 for r in rungs if r in rates[c])]
    fig, ax = plt.subplots(figsize=(6.4, 0.28 * len(checks) + 1.2), facecolor=SURFACE)
    _style_axes(ax)
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.6)
    ax.grid(axis="y", visible=False)
    for yi, check in enumerate(checks):
        for ri, rung in enumerate(rungs):
            s = rates[check].get(rung)
            if s is None:
                continue
            y = yi + (ri - (len(rungs) - 1) / 2) * 0.18
            ax.plot(
                [s.mean],
                [y],
                marker="o",
                markersize=6,
                color=RUNG_COLORS[rung],
                markeredgecolor=SURFACE,
                markeredgewidth=1.0,
                linestyle="none",
                zorder=3,
            )
            ax.plot(
                [s.per_seed[sd] for sd in seeds if sd in s.per_seed],
                [y] * len([sd for sd in seeds if sd in s.per_seed]),
                marker="|",
                markersize=5,
                color=RUNG_COLORS[rung],
                linestyle="none",
                zorder=2,
            )
    ax.set_yticks(range(len(checks)), [c.replace("_", " ") for c in checks], fontsize=7)
    ax.invert_yaxis()
    peak = max(s.mean for c in checks for s in rates[c].values())
    ax.set_xlim(0, max(0.25, min(1.0, peak * 1.3)))
    ax.set_xlabel(
        "fraction of trajectories with ≥1 violation (dot = mean of seeds, ticks = seeds)",
        color=INK_SECONDARY,
        fontsize=8,
    )
    ax.set_title("Rule-based constraint checks per rung", color=INK_PRIMARY, fontsize=9, loc="left")
    _legend(ax, rungs)
    fig.tight_layout()
    _save(fig, output)


def feature_delta_forest_figure(rows: Rows, output: Path) -> None:
    """Paired per-instance deltas vs BF16, one row per metric, one marker per (rung, seed)."""
    plt = _plt()
    rungs = [r for r in rungs_of(rows) if r != "BF16"]
    seeds = seeds_of(rows)
    fig, axes = plt.subplots(
        1,
        len(DELTA_METRICS),
        figsize=(1.45 * len(DELTA_METRICS), 3.0),
        facecolor=SURFACE,
        sharey=True,
    )
    for ax, metric in zip(axes, DELTA_METRICS, strict=True):
        _style_axes(ax)
        ax.grid(axis="x", color="#e1e0d9", linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=BASELINE, linewidth=1.0, zorder=1)
        deltas = {(d.rung, d.seed): d for d in paired_feature_deltas(rows, metric)}
        for ri, rung in enumerate(rungs):
            for si, seed in enumerate(seeds):
                d = deltas.get((rung, seed))
                if d is None or d.delta is None:
                    continue
                y = ri + (si - (len(seeds) - 1) / 2) * 0.22
                ax.plot(
                    [d.delta.low, d.delta.high],
                    [y, y],
                    color=RUNG_COLORS[rung],
                    linewidth=1.5,
                    zorder=2,
                )
                ax.plot(
                    [d.delta.point],
                    [y],
                    marker="o",
                    markersize=4.5,
                    color=RUNG_COLORS[rung],
                    markeredgecolor=SURFACE,
                    markeredgewidth=0.8,
                    linestyle="none",
                    zorder=3,
                )
        ax.set_yticks(range(len(rungs)), rungs, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(metric.replace("_", " "), color=INK_PRIMARY, fontsize=8, loc="left")
        ax.tick_params(axis="x", labelsize=6)
    fig.suptitle(
        "Per-instance deltas vs BF16 within each seed (mean, 95% bootstrap CI; one row per seed)",
        color=INK_PRIMARY,
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, output)


FIGURES = {
    "failure_stages": failure_stage_figure,
    "gold_touch": gold_touch_figure,
    "tokens_per_call": tokens_per_call_figure,
    "action_mix": action_mix_figure,
    "violation_rates": violation_rate_figure,
    "feature_deltas": feature_delta_forest_figure,
}


def render_step_figures(output_dir: Path) -> list[Path]:
    all_rows = load_features(output_dir / "features.jsonl")
    rows = rows_of_profile(all_rows, BOARD_PROFILE)
    written = []
    for name, render in FIGURES.items():
        path = output_dir / "figures" / name
        render(rows, path)
        written.append(path.with_suffix(".png"))
    if rows_of_profile(all_rows, RAISED_WALL_PROFILE):
        path = output_dir / "figures" / "failure_stages_wall_relaxed"
        failure_stage_figure(
            relax_board(all_rows).rows,
            path,
            title="Where each attempt ended with the wall relaxed to 6 h (wall cuts re-run)",
        )
        written.append(path.with_suffix(".png"))
    return written


__all__ = ["FIGURES", "RUNG_COLORS", "render_step_figures"]
