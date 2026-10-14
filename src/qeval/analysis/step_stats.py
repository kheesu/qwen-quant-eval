"""Cross-rung statistics over the feature rows, always per seed.

Every statistic here is computed within one seed (three seeds = three
boards, reported as three values and mean ± sd) and paired by instance
against the reference rung. Nothing pools seeds: a seed replication that
pooled into the board it replicates would double-count instances.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from statistics import mean, median, pstdev

from pydantic import BaseModel, ConfigDict

from qeval.analysis.bootstrap import ConfidenceInterval, bootstrap_ci
from qeval.analysis.failure_stage import FAILURE_STAGES, FailureStage
from qeval.analysis.final_board import FINAL_RUNGS, FINAL_SEEDS, REFERENCE_RUNG
from qeval.analysis.ladder import PairedResult, paired_mcnemar, with_holm
from qeval.analysis.trajectory_features import TrajectoryFeatures

Rows = Sequence[TrajectoryFeatures]


def by_cell(rows: Rows) -> dict[tuple[str, int], dict[str, TrajectoryFeatures]]:
    cells: dict[tuple[str, int], dict[str, TrajectoryFeatures]] = {}
    for row in rows:
        cells.setdefault((row.rung, row.seed), {})[row.instance_id] = row
    return cells


def seeds_of(rows: Rows) -> list[int]:
    return sorted({row.seed for row in rows}) or list(FINAL_SEEDS)


def rungs_of(rows: Rows) -> list[str]:
    present = {row.rung for row in rows}
    return [r for r in FINAL_RUNGS if r in present]


# --------------------------------------------------------------------------- #
# Outcomes: per-seed McNemar vs the reference rung (journal 10-11's plan)
# --------------------------------------------------------------------------- #


def per_seed_outcome_mcnemar(
    rows: Rows, *, reference: str = REFERENCE_RUNG
) -> dict[int, list[PairedResult]]:
    cells = by_cell(rows)
    out: dict[int, list[PairedResult]] = {}
    for seed in seeds_of(rows):
        ref = cells.get((reference, seed), {})
        results = []
        for rung in rungs_of(rows):
            if rung == reference:
                continue
            cmp = cells.get((rung, seed), {})
            if not ref or not cmp:
                continue
            results.append(
                paired_mcnemar(
                    {k: float(v.resolved) for k, v in ref.items()},
                    {k: float(v.resolved) for k, v in cmp.items()},
                    rung,
                )
            )
        out[seed] = with_holm(results)
    return out


# --------------------------------------------------------------------------- #
# Stage distribution and agreement
# --------------------------------------------------------------------------- #


class SeedSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    per_seed: dict[int, float]
    mean: float
    sd: float


def summarize_seeds(values: Mapping[int, float]) -> SeedSummary:
    xs = list(values.values())
    return SeedSummary(
        per_seed=dict(values),
        mean=mean(xs) if xs else float("nan"),
        sd=pstdev(xs) * math.sqrt(len(xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0,
    )


def stage_distribution(rows: Rows) -> dict[str, dict[FailureStage, SeedSummary]]:
    """Per rung, per stage: count per seed and mean ± sd across seeds."""
    cells = by_cell(rows)
    out: dict[str, dict[FailureStage, SeedSummary]] = {}
    for rung in rungs_of(rows):
        out[rung] = {}
        for stage in FAILURE_STAGES:
            counts = {
                seed: float(
                    sum(1 for r in cells.get((rung, seed), {}).values() if r.failure_stage == stage)
                )
                for seed in seeds_of(rows)
                if (rung, seed) in cells
            }
            out[rung][stage] = summarize_seeds(counts)
    return out


def stage_agreement(
    rows: Rows, *, reference: str = REFERENCE_RUNG
) -> dict[tuple[str, int], dict[str, object]]:
    """On instances both rungs failed in the same seed: same stage?"""
    cells = by_cell(rows)
    out: dict[tuple[str, int], dict[str, object]] = {}
    for seed in seeds_of(rows):
        ref = cells.get((reference, seed), {})
        for rung in rungs_of(rows):
            if rung == reference or (rung, seed) not in cells:
                continue
            cmp = cells[(rung, seed)]
            both = [k for k in ref if k in cmp and not ref[k].resolved and not cmp[k].resolved]
            table: dict[str, int] = {}
            same = 0
            for k in both:
                key = f"{ref[k].failure_stage.value}->{cmp[k].failure_stage.value}"
                table[key] = table.get(key, 0) + 1
                same += ref[k].failure_stage == cmp[k].failure_stage
            out[(rung, seed)] = {
                "n_both_failed": len(both),
                "same_stage": same,
                "table": dict(sorted(table.items())),
            }
    return out


# --------------------------------------------------------------------------- #
# Paired feature deltas vs the reference rung
# --------------------------------------------------------------------------- #

Metric = Callable[[TrajectoryFeatures], float | None]

FEATURE_METRICS: dict[str, Metric] = {
    "n_steps": lambda r: float(r.n_steps),
    "completion_median": lambda r: r.completion_median,
    "completion_max": lambda r: float(r.completion_max),
    "reasoning_chars_median": lambda r: r.reasoning_chars_median,
    "low_content_fraction": lambda r: r.low_content_fraction,
    "n_edits": lambda r: float(r.n_edits),
    "n_tests": lambda r: float(r.n_tests),
    "edit_test_cycles": lambda r: float(r.edit_test_cycles),
    "failed_command_rate": lambda r: (r.failed_commands / r.n_commands) if r.n_commands else None,
    "violation_total": lambda r: float(r.violation_total),
    "first_gold_view_step": lambda r: (
        float(r.first_gold_view_step) if r.first_gold_view_step is not None else None
    ),
    "first_gold_edit_step": lambda r: (
        float(r.first_gold_edit_step) if r.first_gold_edit_step is not None else None
    ),
    "latency_median_s": lambda r: r.latency_median_s,
}


class PairedDelta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    rung: str
    seed: int
    n_pairs: int
    reference_median: float
    comparison_median: float
    delta: ConfidenceInterval | None  # mean of per-instance (rung - reference)


def paired_feature_deltas(
    rows: Rows,
    metric: str,
    *,
    reference: str = REFERENCE_RUNG,
    only_resolved_both: bool = False,
    bootstrap_seed: int = 0,
) -> list[PairedDelta]:
    fn = FEATURE_METRICS[metric]
    cells = by_cell(rows)
    out: list[PairedDelta] = []
    for seed in seeds_of(rows):
        ref = cells.get((reference, seed), {})
        for rung in rungs_of(rows):
            if rung == reference or (rung, seed) not in cells:
                continue
            cmp = cells[(rung, seed)]
            pairs: list[tuple[float, float]] = []
            for k in ref:
                if k not in cmp:
                    continue
                if only_resolved_both and not (ref[k].resolved and cmp[k].resolved):
                    continue
                a, b = fn(ref[k]), fn(cmp[k])
                if a is None or b is None:
                    continue
                pairs.append((a, b))
            deltas = [b - a for a, b in pairs]
            out.append(
                PairedDelta(
                    metric=metric,
                    rung=rung,
                    seed=seed,
                    n_pairs=len(pairs),
                    reference_median=median([a for a, _ in pairs]) if pairs else float("nan"),
                    comparison_median=median([b for _, b in pairs]) if pairs else float("nan"),
                    delta=bootstrap_ci(deltas, seed=bootstrap_seed) if deltas else None,
                )
            )
    return out


# --------------------------------------------------------------------------- #
# Violation rates
# --------------------------------------------------------------------------- #


def violation_rates(rows: Rows) -> dict[str, dict[str, SeedSummary]]:
    """check_id -> rung -> fraction of trajectories with >=1 violation (per seed)."""
    cells = by_cell(rows)
    checks = sorted({c for r in rows for c in r.violations_by_check})
    out: dict[str, dict[str, SeedSummary]] = {}
    for check in checks:
        out[check] = {}
        for rung in rungs_of(rows):
            fractions = {}
            for seed in seeds_of(rows):
                cell = cells.get((rung, seed))
                if not cell:
                    continue
                fractions[seed] = sum(
                    1 for r in cell.values() if check in r.violations_by_check
                ) / len(cell)
            out[check][rung] = summarize_seeds(fractions)
    return out


# --------------------------------------------------------------------------- #
# Small stdlib tests used by the per-seed hypothesis blocks
# --------------------------------------------------------------------------- #


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for [[a, b], [c, d]] (sum of tables as or less probable)."""
    n = a + b + c + d
    row1, col1 = a + b, a + c
    if n == 0:
        return 1.0

    def log_p(x: int) -> float:
        return (
            math.lgamma(row1 + 1)
            + math.lgamma(n - row1 + 1)
            + math.lgamma(col1 + 1)
            + math.lgamma(n - col1 + 1)
            - math.lgamma(n + 1)
            - math.lgamma(x + 1)
            - math.lgamma(row1 - x + 1)
            - math.lgamma(col1 - x + 1)
            - math.lgamma(n - row1 - col1 + x + 1)
        )

    low, high = max(0, row1 + col1 - n), min(row1, col1)
    observed = log_p(a)
    total = 0.0
    for x in range(low, high + 1):
        lp = log_p(x)
        if lp <= observed + 1e-9:
            total += math.exp(lp)
    return min(1.0, total)


def permutation_median_diff(
    a: Sequence[float], b: Sequence[float], *, n_resamples: int = 10_000, seed: int = 0
) -> float:
    """Two-sided permutation p for median(b) - median(a)."""
    if not a or not b:
        return 1.0
    rng = random.Random(seed)
    pooled = list(a) + list(b)
    observed = abs(median(b) - median(a))
    hits = 0
    for _ in range(n_resamples):
        rng.shuffle(pooled)
        if abs(median(pooled[len(a) :]) - median(pooled[: len(a)])) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n_resamples + 1)


__all__ = [
    "FEATURE_METRICS",
    "PairedDelta",
    "SeedSummary",
    "by_cell",
    "fisher_exact_2x2",
    "paired_feature_deltas",
    "per_seed_outcome_mcnemar",
    "permutation_median_diff",
    "rungs_of",
    "seeds_of",
    "stage_agreement",
    "stage_distribution",
    "summarize_seeds",
    "violation_rates",
]
