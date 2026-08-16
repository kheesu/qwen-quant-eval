"""Tests for judge-judge agreement.

Guarded: kappa handles chance and degenerate label sets, unjudged sides are
missing data rather than disagreement, numeric codes split fired-at-all from
placement, and the two sheets' sides are matched by pack_id and letter.
"""

from __future__ import annotations

from qeval.judges.agreement import cohens_kappa, compare_sheets


def _row(pack_id: str, **overrides: str) -> dict[str, str]:
    row = {"pack_id": pack_id, "annotator": "j", "date": "2026-08-17"}
    for code in (
        "plan_stated",
        "plan_followed",
        "first_error_kind",
        "correction_lands",
        "rumination",
        "abandoned",
        "answer_matches",
        "answer_discipline",
    ):
        row[f"{code}_a"] = "y" if code != "first_error_kind" else "algorithm"
        row[f"{code}_b"] = "n" if code != "first_error_kind" else "none"
    for code in ("first_error_pos", "repetition_onset"):
        row[f"{code}_a"] = "0.50"
        row[f"{code}_b"] = "none"
    row["self_correction_a"] = "2"
    row["self_correction_b"] = "0"
    row["better_calibrated"] = "reference"
    row["stronger_reasoning"] = "tie"
    row.update(overrides)
    return row


def test_kappa_perfect_and_chance() -> None:
    assert cohens_kappa([("y", "y"), ("n", "n")]) == 1.0
    # Independent coin flips: observed = expected -> kappa 0.
    pairs = [("y", "y"), ("y", "n"), ("n", "y"), ("n", "n")]
    kappa = cohens_kappa(pairs)
    assert kappa is not None and abs(kappa) < 1e-9
    # One label used throughout: chance agreement is 1, kappa undefined.
    assert cohens_kappa([("y", "y"), ("y", "y")]) is None
    assert cohens_kappa([]) is None


def test_identical_sheets_agree_everywhere() -> None:
    rows = [_row("p1"), _row("p2")]
    for result in compare_sheets(rows, rows):
        assert result.percent_agreement == 1.0
        assert result.n_missing == 0


def test_unjudged_is_missing_not_disagreement() -> None:
    rows_a = [_row("p1", rumination_a="unjudged")]
    rows_b = [_row("p1")]
    (rumination,) = [r for r in compare_sheets(rows_a, rows_b) if r.code == "rumination"]
    # Side a is missing; side b still agrees with itself across sheets.
    assert rumination.n == 1 and rumination.n_missing == 1
    assert rumination.percent_agreement == 1.0


def test_numeric_codes_split_fired_from_placement() -> None:
    rows_a = [_row("p1", first_error_pos_a="0.40", first_error_pos_b="0.10")]
    rows_b = [_row("p1", first_error_pos_a="0.60", first_error_pos_b="none")]
    (pos,) = [r for r in compare_sheets(rows_a, rows_b) if r.code == "first_error_pos"]
    # Side a: both valued (0.40 vs 0.60) -> fired agreement + MAD 0.2.
    # Side b: 0.10 vs none -> fired disagreement, no MAD contribution.
    assert pos.n == 2 and pos.n_both_valued == 1
    assert pos.percent_agreement == 0.5
    assert pos.mean_abs_diff is not None and abs(pos.mean_abs_diff - 0.2) < 1e-9


def test_pair_codes_and_disjoint_pack_ids() -> None:
    rows_a = [_row("p1"), _row("only-in-a")]
    rows_b = [_row("p1", better_calibrated="comparison"), _row("only-in-b")]
    (better,) = [r for r in compare_sheets(rows_a, rows_b) if r.code == "better_calibrated"]
    assert better.n == 1  # only the shared pack_id
    assert better.percent_agreement == 0.0
