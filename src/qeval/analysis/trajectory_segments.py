"""The explore / delay / post decomposition of the gold-localisation clock.

The registered tables report absolute landmarks (`first_gold_view_step`,
`first_gold_edit_step`). The deck instead reports a three-segment split, which
until now no committed table produced -- so its figures could not be
regenerated like every other number, and tracing one of them back to a
convention cost a day. This module is that table.

    explore = first_gold_view_step                   steps before the right file is seen
    delay   = first_gold_edit_step - view            the "commitment gap"
    post    = n_steps - first_gold_edit_step         steps after committing

The delay segment is **censored**: a run can end without ever editing a gold
file, and that is informative, not missing. Three readings:

(a) ``complete``         drop those runs. The registered convention
                         (`paired_metric_deltas`). Biased toward zero, because
                         the runs that never commit are exactly the worst ones,
                         and 2-bit has the most of them.
(b) ``censored_at_end``  treat the run's end as the edit: delay = n_steps - view.
                         Invents an event that never happened, so it inflates.
(c) ``rmst``             Kaplan-Meier restricted mean delay with "run ended
                         without a gold edit" as the censoring event. Uses the
                         tail as data rather than deleting or inventing it.

(c) is the primary reading. On the final board the three give +4.30 / +6.83 /
+5.62 steps for IQ2_M against BF16, and the deck's +6.9 is (b) -- a ~2.5-step
difference that is pure convention. All three are reported because that choice
is consequential, not because the spread brackets the truth: (a) is bounded
below the others whenever censored durations exceed observed ones, but the
order of (b) and (c) depends on how heavy the censoring is relative to tau.
On this board (21% censored) (c) falls between; at 50% censored it exceeds (b),
because KM carries the survivors out to tau. See
tests/unit/test_trajectory_segments.py.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from qeval.analysis.final_board import REFERENCE_RUNG
from qeval.analysis.step_stats import (
    Metric,
    PairedDelta,
    Rows,
    by_cell,
    paired_metric_deltas,
    rungs_of,
    seeds_of,
)
from qeval.analysis.trajectory_features import TrajectoryFeatures

# Restriction horizon for the RMST, in steps. Inside the board's 75-call budget,
# so the restricted mean is identified without extrapolating past the data.
SEGMENT_TAU = 50.0

DELAY_READINGS = ("complete", "censored_at_end", "rmst")
PRIMARY_DELAY_READING = "rmst"


class Segments(BaseModel):
    """One trajectory's segment split. ``None`` means the landmark never happened."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    explore: float
    delay_complete: float | None
    delay_censored_at_end: float
    post: float | None
    duration: float  # the delay clock, observed or censored
    event: bool  # True = a gold edit was observed, False = censored


def segments_of(row: TrajectoryFeatures) -> Segments | None:
    """None when the run never viewed a gold file: there is no clock to start."""
    view = row.first_gold_view_step
    if view is None:
        return None
    edit = row.first_gold_edit_step
    n = float(row.n_steps)
    if edit is None:
        # censored: all we know is the delay exceeded what we observed
        return Segments(
            explore=float(view),
            delay_complete=None,
            delay_censored_at_end=max(n - view, 0.0),
            post=None,
            duration=max(n - view, 0.0),
            event=False,
        )
    return Segments(
        explore=float(view),
        delay_complete=float(edit - view),
        delay_censored_at_end=float(edit - view),
        post=n - edit,
        duration=float(edit - view),
        event=True,
    )


def _segment_metric(field: str) -> Metric:
    def fn(row: TrajectoryFeatures) -> float | None:
        seg = segments_of(row)
        return None if seg is None else getattr(seg, field)

    return fn


SEGMENT_METRICS: dict[str, Metric] = {
    "explore": _segment_metric("explore"),
    "delay_complete": _segment_metric("delay_complete"),
    "delay_censored_at_end": _segment_metric("delay_censored_at_end"),
    "post": _segment_metric("post"),
}


def paired_segment_deltas(
    rows: Rows,
    segment: str,
    *,
    reference: str = REFERENCE_RUNG,
    bootstrap_seed: int = 0,
) -> list[PairedDelta]:
    """Instance-paired deltas for one segment, per seed, against `reference`.

    Readings (a) and (b) only: a paired per-instance difference is undefined
    under censoring, which is why (c) is computed unpaired by `segment_rmst`.
    """
    return paired_metric_deltas(
        rows,
        segment,
        SEGMENT_METRICS[segment],
        reference=reference,
        bootstrap_seed=bootstrap_seed,
    )


def km_rmst(pairs: Sequence[tuple[float, bool]], tau: float = SEGMENT_TAU) -> float:
    """Kaplan-Meier restricted mean survival time, truncated at `tau`.

    `pairs` are (duration, event_observed). The restricted mean is the area
    under the KM survival curve on [0, tau], which equals the mean duration
    when nothing is censored. Censored observations leave the risk set without
    stepping the curve down, so they raise the estimate exactly as far as the
    data support and no further.
    """
    if not pairs:
        return float("nan")
    ordered = sorted(pairs, key=lambda p: p[0])
    n_at_risk = len(ordered)
    surv = 1.0
    area = 0.0
    prev_t = 0.0
    i = 0
    while i < len(ordered):
        t = ordered[i][0]
        if t > tau:
            break
        tied = []
        j = i
        while j < len(ordered) and ordered[j][0] == t:
            tied.append(ordered[j])
            j += 1
        deaths = sum(1 for _, event in tied if event)
        area += surv * (t - prev_t)
        if n_at_risk > 0 and deaths:
            surv *= 1.0 - deaths / n_at_risk
        prev_t = t
        n_at_risk -= len(tied)
        i = j
    return area + surv * (tau - prev_t)


class SegmentRmst(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rung: str
    seed: int
    tau: float
    rmst: float
    n: int
    n_censored: int


def segment_rmst(rows: Rows, *, tau: float = SEGMENT_TAU) -> list[SegmentRmst]:
    """Restricted mean delay per (rung, seed). Never pools seeds."""
    cells = by_cell(rows)
    out: list[SegmentRmst] = []
    for rung in rungs_of(rows):
        for seed in seeds_of(rows):
            cell = cells.get((rung, seed))
            if not cell:
                continue
            segs = [s for s in (segments_of(r) for r in cell.values()) if s is not None]
            if not segs:
                continue
            out.append(
                SegmentRmst(
                    rung=rung,
                    seed=seed,
                    tau=tau,
                    rmst=km_rmst([(s.duration, s.event) for s in segs], tau),
                    n=len(segs),
                    n_censored=sum(1 for s in segs if not s.event),
                )
            )
    return out


class SegmentRmstDelta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rung: str
    seed: int
    tau: float
    reference_rmst: float
    comparison_rmst: float
    delta: float


def rmst_deltas(
    rows: Rows,
    *,
    tau: float = SEGMENT_TAU,
    reference: str = REFERENCE_RUNG,
) -> list[SegmentRmstDelta]:
    """Per-seed RMST difference against `reference`. Unpaired by construction."""
    table = {(e.rung, e.seed): e for e in segment_rmst(rows, tau=tau)}
    out: list[SegmentRmstDelta] = []
    for (rung, seed), entry in sorted(table.items()):
        if rung == reference:
            continue
        ref = table.get((reference, seed))
        if ref is None:
            continue
        out.append(
            SegmentRmstDelta(
                rung=rung,
                seed=seed,
                tau=tau,
                reference_rmst=ref.rmst,
                comparison_rmst=entry.rmst,
                delta=entry.rmst - ref.rmst,
            )
        )
    return out


def never_edited_gold(rows: Rows) -> dict[tuple[str, int], tuple[int, int]]:
    """(rung, seed) -> (never edited a gold file, n in cell). The censored tail."""
    cells = by_cell(rows)
    return {
        key: (sum(1 for r in cell.values() if r.first_gold_edit_step is None), len(cell))
        for key, cell in cells.items()
    }


class PooledRmstDelta(BaseModel):
    """Cross-seed pooled RMST difference with instance-level cluster bootstrap CI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rung: str
    reference: str
    tau: float
    n_instances: int
    reference_rmst: float
    comparison_rmst: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float


def pooled_rmst_deltas(
    rows: Rows,
    *,
    tau: float = SEGMENT_TAU,
    reference: str = REFERENCE_RUNG,
    iters: int = 4000,
    bootstrap_seed: int = 0,
) -> list[PooledRmstDelta]:
    """Pooled-across-seeds RMST delta against ``reference``, clustered by instance.

    One instance's multiple seeds share a problem and are not independent draws,
    so resampling draws instances with replacement and carries all their seeds.
    """
    by_rung_inst: dict[str, dict[str, list[tuple[float, bool]]]] = {}
    all_insts: set[str] = set()
    for row in rows:
        all_insts.add(row.instance_id)
        seg = segments_of(row)
        if seg is not None:
            by_rung_inst.setdefault(row.rung, {}).setdefault(row.instance_id, []).append(
                (seg.duration, seg.event)
            )
    insts = sorted(all_insts)
    if not insts or reference not in by_rung_inst:
        return []

    ref_map = by_rung_inst[reference]
    out: list[PooledRmstDelta] = []
    for rung in rungs_of(rows):
        if rung == reference or rung not in by_rung_inst:
            continue
        cmp_map = by_rung_inst[rung]
        ref_pairs = [p for i in insts for p in ref_map.get(i, ())]
        cmp_pairs = [p for i in insts for p in cmp_map.get(i, ())]
        ref_rmst = km_rmst(ref_pairs, tau)
        cmp_rmst = km_rmst(cmp_pairs, tau)
        delta = cmp_rmst - ref_rmst

        rng = random.Random(bootstrap_seed)
        boots: list[float] = []
        for _ in range(iters):
            pick = [insts[rng.randrange(len(insts))] for _ in insts]
            rp = [p for i in pick for p in ref_map.get(i, ())]
            cp = [p for i in pick for p in cmp_map.get(i, ())]
            val = km_rmst(cp, tau) - km_rmst(rp, tau)
            if val == val:
                boots.append(val)
        boots.sort()
        if boots:
            ci_low = boots[int(0.025 * len(boots))]
            ci_high = boots[int(0.975 * len(boots))]
            lo_tail = sum(1 for b in boots if b <= 0.0) / len(boots)
            hi_tail = sum(1 for b in boots if b >= 0.0) / len(boots)
            p_val = min(1.0, 2.0 * min(lo_tail, hi_tail))
        else:
            ci_low = ci_high = p_val = float("nan")

        out.append(
            PooledRmstDelta(
                rung=rung,
                reference=reference,
                tau=tau,
                n_instances=len(insts),
                reference_rmst=ref_rmst,
                comparison_rmst=cmp_rmst,
                delta=delta,
                ci_low=ci_low,
                ci_high=ci_high,
                p_value=p_val,
            )
        )
    return out


__all__ = [
    "DELAY_READINGS",
    "PRIMARY_DELAY_READING",
    "SEGMENT_METRICS",
    "SEGMENT_TAU",
    "SegmentRmst",
    "PooledRmstDelta",
    "SegmentRmstDelta",
    "Segments",
    "km_rmst",
    "never_edited_gold",
    "paired_segment_deltas",
    "pooled_rmst_deltas",
    "rmst_deltas",
    "segment_rmst",
    "segments_of",
]
