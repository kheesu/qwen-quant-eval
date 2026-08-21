"""Paper figures, generated from the runs on disk via the shared specs.

Three figures carry the paper's argument:

1. **Accuracy ladder** — the flat-flat-flat-cliff shape: every benchmark holds
   to 3 bits, LiveCodeBench alone breaks at IQ2_M. The saturated benchmarks
   staying flat *is* the finding that they carry no information.
2. **Reasoning-length ratio** — the mechanism. Median completion tokens indexed
   to BF16 (one common base, per the one-axis rule): IQ2_M thinks ~4x less on
   easy problems and ~3x more on hard ones. Calibration, not capability.
3. **At-budget rate** — why IQ2_M's LiveCodeBench score is a floor: the budget
   binds on ~70% of its items against 4-9% everywhere else.

Colors are the first four slots of the validated categorical palette (adjacent
CVD ΔE >= 9.1, normal-vision >= 22.9 on the light surface). Aqua and yellow sit
below 3:1 contrast on light, which obligates the direct end-labels every line
figure here carries; the markdown tables in reports/ are the table view.
matplotlib is imported lazily so the analysis package never requires it unless
figures are actually rendered.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.ladder import (
    at_budget_count,
    load_example_metadata,
    paired_mcnemar,
    pool_metric,
    select_cells,
)
from qeval.analysis.paper_pack import (
    ALL_SPECS,
    BFCL_SPEC,
    REFERENCE_RUNG,
    REPLICATION_SEED,
    RUNGS,
    SWE_AGENT_SPEC,
    SWE_RUNGS,
    LadderSpec,
    filter_bfcl_ast,
    ladder_run_dirs,
    spec_cells,
)
from qeval.analysis.reasoning_length import analyze_responses

# Categorical slots 1-4, fixed order, identity follows the benchmark and never
# its rank. Validated (dataviz six-checks) on the light surface.
SERIES_COLORS = {
    "humaneval-plus": "#2a78d6",  # blue
    "mbpp-plus": "#eb6834",  # orange
    "livecodebench": "#1baf7a",  # aqua
    "bfcl-v4": "#eda100",  # yellow
}
# Categorical slot 5 (magenta), for the SWE-bench agent board — a new entity,
# never a recycled hue. Validated with slots 1-4 on the light surface
# (adjacent-pair CVD and normal-vision gates pass); its sub-3:1 contrast
# obligates the direct value labels the bar figures carry.
SWE_COLOR = "#e87ba4"
# Chart chrome (light surface): recessive grid and axes, text in ink tokens.
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#ffffff"


class BoardData(BaseModel):
    """Everything the figures need for one benchmark, keyed by rung."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    spec: LadderSpec
    accuracy: dict[str, float]
    n_items: dict[str, int]
    median_tokens: dict[str, float | None]
    at_budget_fraction: dict[str, float | None]


def collect_board_data(runs_root: Path, datasets_root: Path = Path("datasets")) -> list[BoardData]:
    """Pool every board once, sharing the exact selection the tables use."""
    run_dirs = ladder_run_dirs(runs_root)
    boards: list[BoardData] = []
    for spec in ALL_SPECS:
        is_bfcl = spec.benchmark_id == BFCL_SPEC.benchmark_id
        metadata = load_example_metadata(spec.benchmark_id, datasets_root) if is_bfcl else {}
        accuracy: dict[str, float] = {}
        n_items: dict[str, int] = {}
        medians: dict[str, float | None] = {}
        at_budget: dict[str, float | None] = {}
        for rung in RUNGS:
            cells = spec_cells(run_dirs, spec, rung)
            if not cells:
                continue
            pooled = pool_metric(cells, spec.metric, binarize_at=spec.binarize_at)
            if is_bfcl and metadata:
                # The published BFCL number is the AST slice; the full pool is
                # dominated by do-not-call items and rewards never calling.
                pooled = filter_bfcl_ast(pooled, metadata)
            if not pooled:
                continue
            accuracy[rung] = sum(pooled.values()) / len(pooled)
            n_items[rung] = len(pooled)
            stats = analyze_responses(
                [c.run_dir for c in cells], reasoning_budget=spec.reasoning_budget
            )
            medians[rung] = stats.median_completion_tokens
            at_budget[rung] = stats.at_budget_fraction
        boards.append(
            BoardData(
                spec=spec,
                accuracy=accuracy,
                n_items=n_items,
                median_tokens=medians,
                at_budget_fraction=at_budget,
            )
        )
    return boards


def _style_axes(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_SECONDARY, labelsize=8)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)


def _spread_labels(positions: list[float], min_gap: float) -> list[float]:
    """Nudge end-label y-positions apart so four converging lines stay legible."""
    order = sorted(range(len(positions)), key=lambda i: positions[i])
    spread = positions[:]
    for prev, cur in zip(order, order[1:], strict=False):
        if spread[cur] - spread[prev] < min_gap:
            spread[cur] = spread[prev] + min_gap
    return spread


def _end_labels(ax: Any, boards: list[BoardData], values: dict[str, float], min_gap: float) -> None:
    labeled = [(b.spec.label, b.spec.benchmark_id, values[b.spec.benchmark_id]) for b in boards]
    ys = _spread_labels([y for _, _, y in labeled], min_gap)
    for (label, _, _), y in zip(labeled, ys, strict=True):
        ax.text(
            len(RUNGS) - 1 + 0.15,
            y,
            label,
            fontsize=8,
            color=INK_SECONDARY,
            va="center",
        )


def _line_series(ax: Any, board: BoardData, values: dict[str, float | None]) -> None:
    xs = [i for i, rung in enumerate(RUNGS) if values.get(rung) is not None]
    ys = [values[RUNGS[i]] for i in xs]
    ax.plot(
        xs,
        ys,
        color=SERIES_COLORS[board.spec.benchmark_id],
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor=SURFACE,  # 2px surface ring where lines cross
        markeredgewidth=1,
        label=board.spec.label,
    )


def accuracy_ladder_figure(boards: list[BoardData], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.0), facecolor=SURFACE)
    _style_axes(ax)
    last: dict[str, float] = {}
    for board in boards:
        _line_series(ax, board, dict(board.accuracy))
        tail = [rung for rung in RUNGS if rung in board.accuracy]
        if tail:
            last[board.spec.benchmark_id] = board.accuracy[tail[-1]]
    _end_labels(ax, [b for b in boards if b.spec.benchmark_id in last], last, min_gap=0.018)
    ax.set_xticks(range(len(RUNGS)), RUNGS)
    ax.set_xlim(-0.3, len(RUNGS) - 1 + 1.15)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("pass@1 / AST accuracy", color=INK_SECONDARY, fontsize=9)
    ax.set_title(
        "Accuracy holds to 3 bits; LiveCodeBench alone breaks at 2",
        color=INK_PRIMARY,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY, loc="lower left")
    fig.tight_layout()
    _save(fig, output)


def length_ratio_figure(boards: list[BoardData], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.0), facecolor=SURFACE)
    _style_axes(ax)
    ax.set_yscale("log", base=2)
    ax.axhline(1.0, color=BASELINE, linewidth=1.0, zorder=1)
    last: dict[str, float] = {}
    for board in boards:
        reference = board.median_tokens.get(REFERENCE_RUNG)
        if not reference:
            continue
        ratios: dict[str, float | None] = {
            rung: (tokens / reference if tokens else None)
            for rung, tokens in board.median_tokens.items()
        }
        _line_series(ax, board, ratios)
        tail = [rung for rung in RUNGS if ratios.get(rung) is not None]
        if tail:
            last[board.spec.benchmark_id] = float(ratios[tail[-1]] or 1.0)
    boards_with_ref = [b for b in boards if b.spec.benchmark_id in last]
    # min_gap in log2 space: work on the log of the values, then back.
    import math

    logs = {k: math.log2(v) for k, v in last.items()}
    spread = _spread_labels([logs[b.spec.benchmark_id] for b in boards_with_ref], 0.22)
    for board, log_y in zip(boards_with_ref, spread, strict=True):
        ax.text(
            len(RUNGS) - 1 + 0.15,
            2**log_y,
            board.spec.label,
            fontsize=8,
            color=INK_SECONDARY,
            va="center",
        )
    ticks = [0.25, 0.5, 1.0, 2.0, 4.0]
    ax.set_yticks(ticks, [f"×{t:g}" for t in ticks])
    ax.set_xticks(range(len(RUNGS)), RUNGS)
    ax.set_xlim(-0.3, len(RUNGS) - 1 + 1.15)
    ax.set_ylabel(f"median completion tokens vs {REFERENCE_RUNG}", color=INK_SECONDARY, fontsize=9)
    ax.set_title(
        "2-bit loses reasoning calibration: shorter on easy, longer on hard",
        color=INK_PRIMARY,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY, loc="upper left")
    fig.tight_layout()
    _save(fig, output)


def at_budget_figure(boards: list[BoardData], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(boards), figsize=(2.1 * len(boards) + 0.8, 3.2), facecolor=SURFACE, sharey=True
    )
    axes = [axes] if len(boards) == 1 else list(axes)
    for ax, board in zip(axes, boards, strict=True):
        _style_axes(ax)
        xs, values = [], []
        for i, rung in enumerate(RUNGS):
            fraction = board.at_budget_fraction.get(rung)
            if fraction is not None:
                xs.append(i)
                values.append(fraction * 100)
        ax.bar(xs, values, width=0.65, color=SERIES_COLORS[board.spec.benchmark_id], zorder=2)
        for x, value in zip(xs, values, strict=True):
            ax.text(
                x,
                value + 2,
                f"{value:.0f}",
                ha="center",
                fontsize=7,
                color=INK_SECONDARY,
            )
        ax.set_xticks(range(len(RUNGS)), RUNGS, rotation=60, ha="right", fontsize=7)
        ax.set_title(board.spec.label, color=INK_PRIMARY, fontsize=9, loc="left")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("% of responses at thinking budget", color=INK_SECONDARY, fontsize=9)
    fig.suptitle(
        "A fixed budget is not a fixed constraint — where the cap binds",
        color=INK_PRIMARY,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, output)


def swe_board_figure(runs_root: Path, output: Path) -> None:
    """The SWE-bench board: outcomes flat to 2 bits, process cost is not.

    Two panels, one measure each (never a dual axis): resolve rate, then
    median model calls with the 75-call step limit drawn as the ceiling the
    2-bit rung is drifting toward.
    """
    import json
    import statistics

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dirs = ladder_run_dirs(runs_root)
    rates: dict[str, float] = {}
    counts: dict[str, tuple[int, int]] = {}
    steps: dict[str, float] = {}
    for rung in SWE_RUNGS:
        cells = spec_cells(run_dirs, SWE_AGENT_SPEC, rung)
        pooled = pool_metric(cells, SWE_AGENT_SPEC.metric, binarize_at=0.5)
        if not pooled:
            continue
        rates[rung] = sum(pooled.values()) / len(pooled)
        counts[rung] = (sum(1 for v in pooled.values() if v >= 1.0), len(pooled))
        calls: list[int] = []
        for cell in cells:
            results = cell.run_dir / "agent_results.jsonl"
            if results.exists():
                for line in results.read_text().splitlines():
                    if line.strip():
                        calls.append(int(json.loads(line).get("model_calls") or 0))
        steps[rung] = statistics.median(calls) if calls else float("nan")
    if not rates:
        return

    rungs = [r for r in SWE_RUNGS if r in rates]
    xs = range(len(rungs))
    fig, (ax_rate, ax_steps) = plt.subplots(1, 2, figsize=(6.5, 3.2), facecolor=SURFACE)
    for ax in (ax_rate, ax_steps):
        _style_axes(ax)
        ax.set_xticks(list(xs), rungs, rotation=30, ha="right", fontsize=8)

    ax_rate.bar(list(xs), [rates[r] for r in rungs], width=0.62, color=SWE_COLOR, zorder=2)
    for x, rung in zip(xs, rungs, strict=True):
        resolved, n = counts[rung]
        ax_rate.text(
            x, rates[rung] + 0.015, f"{resolved}/{n}", ha="center", fontsize=7, color=INK_SECONDARY
        )
    ax_rate.set_ylim(0, 0.75)
    ax_rate.set_ylabel("SWE-bench Lite resolve rate", color=INK_SECONDARY, fontsize=9)
    ax_rate.set_title(
        "Outcomes: flat to 2 bits (all pairs null)", color=INK_PRIMARY, fontsize=9, loc="left"
    )

    limit = 75.0
    ax_steps.axhline(limit, color=BASELINE, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax_steps.text(len(rungs) - 0.55, limit - 6, "75-call limit", fontsize=7, color=INK_MUTED)
    ax_steps.bar(list(xs), [steps[r] for r in rungs], width=0.62, color=SWE_COLOR, zorder=2)
    for x, rung in zip(xs, rungs, strict=True):
        ax_steps.text(
            x, steps[rung] + 1.5, f"{steps[rung]:.0f}", ha="center", fontsize=7, color=INK_SECONDARY
        )
    ax_steps.set_ylim(0, 80)
    ax_steps.set_ylabel("median model calls per instance", color=INK_SECONDARY, fontsize=9)
    ax_steps.set_title(
        "Process: 2 bits pays ~1.5× the steps", color=INK_PRIMARY, fontsize=9, loc="left"
    )
    fig.suptitle(
        "SWE-bench Lite (60 instances): parity in outcomes, a tax in motion",
        color=INK_PRIMARY,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, output)


def seed_stability_figure(runs_root: Path, output: Path) -> None:
    """The replication: the outcome gap moves with the seed; the mechanism
    (at-budget rate) does not. Rung identity: BF16 in ink, IQ2_M in the
    LiveCodeBench series hue — both panels are LiveCodeBench."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lcb = next(s for s in ALL_SPECS if s.benchmark_id == "livecodebench")
    run_dirs = ladder_run_dirs(runs_root)
    seeds = [42, REPLICATION_SEED]
    rung_colors = {"BF16": INK_SECONDARY, "IQ2_M": SERIES_COLORS["livecodebench"]}

    pooled: dict[tuple[int, str], dict[str, float]] = {}
    at_budget: dict[tuple[int, str], tuple[int, int]] = {}
    for seed in seeds:
        for rung in rung_colors:
            cells = select_cells(
                run_dirs,
                benchmark=lcb.benchmark_id,
                seed=seed,
                reasoning_budget=lcb.reasoning_budget,
                subset_contains=lcb.subset_contains,
                quantization=rung,
                context_length=lcb.context_length,
            )
            board = pool_metric(cells, lcb.metric, binarize_at=lcb.binarize_at)
            if not board:
                continue
            pooled[(seed, rung)] = board
            at_budget[(seed, rung)] = (at_budget_count(cells), len(board))
    if len(pooled) < 4:
        return

    fig, (ax_gap, ax_mech) = plt.subplots(1, 2, figsize=(6.5, 3.2), facecolor=SURFACE)
    for ax in (ax_gap, ax_mech):
        _style_axes(ax)

    for rung, color in rung_colors.items():
        ys = [sum(pooled[(s, rung)].values()) / len(pooled[(s, rung)]) for s in seeds]
        ax_gap.plot(
            [0, 1],
            ys,
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=1,
        )
        ax_gap.text(1.06, ys[-1], rung, fontsize=8, color=INK_SECONDARY, va="center")
    for i, seed in enumerate(seeds):
        result = paired_mcnemar(pooled[(seed, "BF16")], pooled[(seed, "IQ2_M")], str(seed))
        ax_gap.text(
            i,
            0.735,
            f"p = {result.p_value:.4f}",
            ha="center",
            fontsize=7,
            color=INK_MUTED,
        )
    ax_gap.set_xticks([0, 1], [f"seed {s}" for s in seeds], fontsize=8)
    ax_gap.set_xlim(-0.25, 1.45)
    ax_gap.set_ylim(0.7, 1.0)
    ax_gap.set_ylabel("LiveCodeBench pass@1", color=INK_SECONDARY, fontsize=9)
    ax_gap.set_title(
        "The outcome gap moves with the seed", color=INK_PRIMARY, fontsize=9, loc="left"
    )

    width = 0.36
    for offset, (rung, color) in zip((-width / 2, width / 2), rung_colors.items(), strict=True):
        values = [100 * at_budget[(s, rung)][0] / at_budget[(s, rung)][1] for s in seeds]
        positions = [i + offset for i in range(len(seeds))]
        ax_mech.bar(positions, values, width=width - 0.03, color=color, zorder=2, label=rung)
        for x, value in zip(positions, values, strict=True):
            ax_mech.text(x, value + 2, f"{value:.0f}", ha="center", fontsize=7, color=INK_SECONDARY)
    ax_mech.set_xticks(range(len(seeds)), [f"seed {s}" for s in seeds], fontsize=8)
    ax_mech.set_ylim(0, 100)
    ax_mech.set_ylabel("% of items at thinking budget", color=INK_SECONDARY, fontsize=9)
    ax_mech.set_title("The mechanism does not", color=INK_PRIMARY, fontsize=9, loc="left")
    ax_mech.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY, loc="upper left")
    fig.suptitle(
        "Seed replication: fragile significance, invariant cause",
        color=INK_PRIMARY,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, output)


def _save(fig: Any, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=200, facecolor=SURFACE)
    fig.savefig(output.with_suffix(".pdf"), facecolor=SURFACE)
    import matplotlib.pyplot as plt

    plt.close(fig)


def render_paper_figures(runs_root: Path, datasets_root: Path, output_dir: Path) -> list[Path]:
    """All paper figures, PNG (200 dpi) + PDF each. Returns the PNG paths."""
    boards = collect_board_data(runs_root, datasets_root)
    plotted = [b for b in boards if b.accuracy]
    outputs = []
    for name, render in (
        ("accuracy_ladder", accuracy_ladder_figure),
        ("reasoning_length_ratio", length_ratio_figure),
        ("at_budget_rate", at_budget_figure),
    ):
        path = output_dir / name
        render(plotted, path)
        outputs.append(path.with_suffix(".png"))
    for name, render_from_runs in (
        ("swe_agent_board", swe_board_figure),
        ("seed_stability", seed_stability_figure),
    ):
        path = output_dir / name
        render_from_runs(runs_root, path)
        if path.with_suffix(".png").exists():
            outputs.append(path.with_suffix(".png"))
    return outputs
