"""Tests for the explore / delay / post decomposition and its censored delay.

The delay segment is right-censored: a run can end without ever editing a gold
file. These tests pin the three readings against each other and against
analytically known Kaplan-Meier values, because the whole point of the module
is that the choice of reading is worth ~2.5 steps on the final board.
"""

from __future__ import annotations

import pytest

from qeval.analysis.trajectory_segments import (
    SEGMENT_TAU,
    km_rmst,
    never_edited_gold,
    paired_segment_deltas,
    pooled_rmst_deltas,
    rmst_deltas,
    segment_rmst,
    segments_of,
)
from tests.unit.test_final_verified_steps import _row

# --------------------------------------------------------------------------- #
# Kaplan-Meier restricted mean
# --------------------------------------------------------------------------- #


def test_rmst_with_no_censoring_is_the_restricted_mean() -> None:
    """With every event observed, the KM area equals the plain mean."""
    durations = [2.0, 4.0, 6.0, 8.0]
    pairs = [(d, True) for d in durations]
    assert km_rmst(pairs, tau=100.0) == pytest.approx(sum(durations) / len(durations))


def test_rmst_truncates_at_tau() -> None:
    pairs = [(1.0, True), (100.0, True)]
    # survival is 0.5 from t=1 to tau=10, so area = 1*1.0 + 0.5*9 = 5.5
    assert km_rmst(pairs, tau=10.0) == pytest.approx(5.5)


def test_rmst_sits_above_the_complete_case_mean_when_censored() -> None:
    """Censoring means 'at least this long', so deleting it must bias downward."""
    observed = [(2.0, True), (4.0, True)]
    censored = observed + [(9.0, False), (9.0, False)]
    complete_mean = 3.0
    assert km_rmst(observed, tau=20.0) == pytest.approx(complete_mean)
    assert km_rmst(censored, tau=20.0) > complete_mean


def test_rmst_known_curve() -> None:
    """Hand-computed: events at 1 and 3, one censored at 2, tau = 4.

    n=3. t=1: d=1, S -> 2/3. t=2: censored, risk set 1. t=3: d=1, S -> 0.
    area = 1*1 + (2/3)*(3-1) + 0 = 1 + 4/3.
    """
    pairs = [(1.0, True), (2.0, False), (3.0, True)]
    assert km_rmst(pairs, tau=4.0) == pytest.approx(1.0 + 4.0 / 3.0)


def test_rmst_handles_ties_and_empty() -> None:
    assert km_rmst([(5.0, True), (5.0, True)], tau=10.0) == pytest.approx(5.0)
    assert km_rmst([], tau=10.0) != km_rmst([], tau=10.0)  # nan


# --------------------------------------------------------------------------- #
# Segment extraction
# --------------------------------------------------------------------------- #


def _seg(view: int | None, edit: int | None, n_steps: int = 30):  # noqa: ANN202
    row = _row("BF16", 42, "i0", resolved=False).model_copy(  # type: ignore[attr-defined]
        update={
            "first_gold_view_step": view,
            "first_gold_edit_step": edit,
            "n_steps": n_steps,
        }
    )
    return segments_of(row)


def test_no_gold_view_has_no_clock() -> None:
    assert _seg(None, None) is None
    assert _seg(None, 5) is None


def test_complete_case_splits_the_clock() -> None:
    seg = _seg(3, 11, n_steps=30)
    assert seg is not None
    assert (seg.explore, seg.delay_complete, seg.post) == (3.0, 8.0, 19.0)
    assert seg.event is True
    assert seg.duration == 8.0
    assert seg.delay_censored_at_end == 8.0


def test_censored_case_keeps_the_clock_but_not_the_event() -> None:
    seg = _seg(3, None, n_steps=30)
    assert seg is not None
    assert seg.explore == 3.0
    assert seg.delay_complete is None  # dropped by the registered convention
    assert seg.delay_censored_at_end == 27.0  # the inflating convention
    assert seg.post is None
    assert seg.duration == 27.0 and seg.event is False


def test_censored_duration_never_negative() -> None:
    seg = _seg(30, None, n_steps=10)  # a view recorded past the step count
    assert seg is not None and seg.duration == 0.0


# --------------------------------------------------------------------------- #
# The three readings disagree in the documented direction
# --------------------------------------------------------------------------- #


def _board():  # noqa: ANN202
    """BF16 commits promptly; IQ2_M half commits late, half never commits."""
    rows = []
    for seed in (42, 43):
        for i in range(8):
            rows.append(
                _row("BF16", seed, f"i{i}", resolved=True).model_copy(  # type: ignore[attr-defined]
                    update={
                        "first_gold_view_step": 2,
                        "first_gold_edit_step": 6,
                        "n_steps": 30,
                    }
                )
            )
            commits = i < 4
            rows.append(
                _row("IQ2_M", seed, f"i{i}", resolved=False).model_copy(  # type: ignore[attr-defined]
                    update={
                        "first_gold_view_step": 2,
                        "first_gold_edit_step": 14 if commits else None,
                        "n_steps": 30,
                    }
                )
            )
    return rows


def test_complete_case_understates_and_reading_order_is_not_a_law() -> None:
    rows = _board()
    complete = {
        (d.rung, d.seed): d.delta.point
        for d in paired_segment_deltas(rows, "delay_complete")
        if d.delta is not None
    }
    censored = {
        (d.rung, d.seed): d.delta.point
        for d in paired_segment_deltas(rows, "delay_censored_at_end")
        if d.delta is not None
    }
    rmst = {(d.rung, d.seed): d.delta for d in rmst_deltas(rows)}
    assert set(complete) == set(censored) == set(rmst)
    for key in rmst:
        # BF16 delay is 4 throughout. IQ2_M commits at 12 on half its runs and
        # never commits on the other half (censored at 30 - 2 = 28).
        #   complete-case   keeps only the committing half: 12 - 4      = +8
        #   censored-at-end calls the rest a 28-step delay: mean 20 - 4  = +16
        #   RMST            KM area: 12 + 0.5*(28-12) + 0.5*(50-28) = 31 = +27
        assert complete[key] == pytest.approx(8.0)
        assert censored[key] == pytest.approx(16.0)
        assert rmst[key] == pytest.approx(27.0)
        # Deleting the censored runs understates: that direction IS guaranteed,
        # because every censored duration here exceeds every observed one.
        assert complete[key] < rmst[key]
        assert complete[key] < censored[key]
        # But "RMST lands between the other two" is NOT a law. It holds on the
        # final board (+4.30 < +5.62 < +6.83, 21% censored) and fails here,
        # where half the runs are censored and KM carries the survivors out to
        # tau. Anyone reading the three-way spread as a bracket on the truth
        # needs to check the censoring weight first.
        assert rmst[key] > censored[key]


def test_paired_deltas_drop_censored_pairs() -> None:
    """Documents why the registered reading is biased, not just different."""
    rows = _board()
    deltas = paired_segment_deltas(rows, "delay_complete")
    assert deltas and all(d.n_pairs == 4 for d in deltas)  # 8 instances, 4 censored
    censored = paired_segment_deltas(rows, "delay_censored_at_end")
    assert all(d.n_pairs == 8 for d in censored)


def test_segment_rmst_reports_the_tail_and_never_pools_seeds() -> None:
    rows = _board()
    entries = {(e.rung, e.seed): e for e in segment_rmst(rows)}
    assert set(entries) == {("BF16", 42), ("BF16", 43), ("IQ2_M", 42), ("IQ2_M", 43)}
    for (rung, _), e in entries.items():
        assert e.n == 8
        assert e.n_censored == (4 if rung == "IQ2_M" else 0)
        assert e.tau == SEGMENT_TAU
    tail = never_edited_gold(rows)
    assert tail[("IQ2_M", 42)] == (4, 8)
    assert tail[("BF16", 42)] == (0, 8)


def test_pooled_rmst_deltas_cluster_bootstrap() -> None:
    rows = _board()
    pooled = pooled_rmst_deltas(rows, iters=500, bootstrap_seed=0)
    assert len(pooled) == 1
    entry = pooled[0]
    assert entry.rung == "IQ2_M"
    assert entry.n_instances == 8
    assert entry.delta == pytest.approx(27.0)
    assert entry.ci_low > 0.0
    assert entry.ci_low <= entry.delta <= entry.ci_high
    assert entry.p_value < 0.05
