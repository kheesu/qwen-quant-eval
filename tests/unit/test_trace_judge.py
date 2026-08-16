"""Tests for the trace-pack judge path.

Guarded properties: parsing never repairs (malformed stays None), order
reconciliation maps letters back to rungs correctly under every A/B layout
and refuses disagreement, the exact CI matches known values, and the coding
row is written blind in the rubric's column order.
"""

from __future__ import annotations

import pytest

from qeval.judges.trace_pack import (
    JudgedPair,
    PairVerdict,
    TraceCodes,
    clopper_pearson,
    coding_row,
    csv_columns,
    extract_json_object,
    parse_verdict,
    reconcile,
    render_judge_report,
)

VALID_CODES = {
    "plan_stated": "y",
    "plan_followed": "y",
    "first_error_pos": 0.35,
    "first_error_kind": "implementation",
    "self_correction": 2,
    "correction_lands": "n",
    "rumination": "y",
    "repetition_onset": None,
    "abandoned": "n",
    "answer_matches": "y",
    "answer_discipline": "y",
}


def _codes(**overrides: object) -> TraceCodes:
    return TraceCodes.model_validate({**VALID_CODES, **overrides})


def test_parse_accepts_json_wrapped_in_thinking_and_prose() -> None:
    import json

    content = (
        "<think>let me check the rubric...{not this one}</think>"
        "Here is my verdict:\n```json\n" + json.dumps(VALID_CODES) + "\n```\nDone."
    )
    verdict = parse_verdict(content, TraceCodes)
    assert isinstance(verdict, TraceCodes)
    assert verdict.first_error_pos == 0.35


def test_parse_handles_braces_inside_string_values() -> None:
    verdict = '{"better_calibrated": "A", "stronger_reasoning": "tie", "note": "code {x} loops"}'
    text = f"prefix {verdict} suffix"
    assert extract_json_object(text) == (
        '{"better_calibrated": "A", "stronger_reasoning": "tie", "note": "code {x} loops"}'
    )


def test_parse_never_repairs() -> None:
    assert parse_verdict("no json here", TraceCodes) is None
    assert parse_verdict('{"plan_stated": "maybe"}', TraceCodes) is None
    assert parse_verdict('{"better_calibrated": "C"}', PairVerdict) is None


@pytest.mark.parametrize("reference_is_a", [True, False])
def test_reconcile_maps_consistent_winner_to_the_rung(reference_is_a: bool) -> None:
    # The same underlying trace wins in both orders: reference shown as A in
    # the normal order wins slot A, and after the swap wins the other slot.
    normal_letter = "A" if reference_is_a else "B"
    reversed_letter = "B" if reference_is_a else "A"
    normal = PairVerdict(better_calibrated=normal_letter, stronger_reasoning="tie")
    reversed_ = PairVerdict(better_calibrated=reversed_letter, stronger_reasoning="tie")
    outcome = reconcile(normal, reversed_, reference_is_a=reference_is_a, field="better_calibrated")
    assert outcome == "reference"
    assert (
        reconcile(normal, reversed_, reference_is_a=reference_is_a, field="stronger_reasoning")
        == "tie"
    )


def test_reconcile_flags_position_bias_as_inconsistent() -> None:
    # "A" in both orders is the position-bias signature: different underlying
    # trace each time.
    normal = PairVerdict(better_calibrated="A", stronger_reasoning="A")
    reversed_ = PairVerdict(better_calibrated="A", stronger_reasoning="tie")
    assert (
        reconcile(normal, reversed_, reference_is_a=True, field="better_calibrated")
        == "inconsistent"
    )
    # Tie against a definite winner is also disagreement, per pairwise semantics.
    assert (
        reconcile(normal, reversed_, reference_is_a=True, field="stronger_reasoning")
        == "inconsistent"
    )


def test_reconcile_missing_order_is_unjudged_not_tie() -> None:
    normal = PairVerdict(better_calibrated="A", stronger_reasoning="A")
    assert reconcile(normal, None, reference_is_a=True, field="better_calibrated") == "unjudged"


def test_clopper_pearson_matches_known_values() -> None:
    low, high = clopper_pearson(0, 10)
    assert low == 0.0 and abs(high - 0.3085) < 0.001
    low, high = clopper_pearson(5, 10)
    assert abs(low - 0.1871) < 0.001 and abs(high - 0.8129) < 0.001
    assert clopper_pearson(0, 0) == (0.0, 1.0)


def test_coding_row_is_blind_and_ordered() -> None:
    from qeval.analysis.trace_pairs import Trace, TracePair

    def _trace(rung: str) -> Trace:
        return Trace(
            example_id="e0",
            rung=rung,
            passed=rung == "BF16",
            reasoning_text="r",
            answer_text="a",
            completion_tokens=10,
            finish_reason="stop",
            latency_seconds=1.0,
            at_budget=False,
            reasoning_duplication=0.0,
            answer_duplication=0.0,
        )

    pair = TracePair(
        pack_id="abc123",
        benchmark="livecodebench",
        example_id="e0",
        category="only_reference",
        prompt="task",
        reference=_trace("BF16"),
        comparison=_trace("IQ2_M"),
        reference_is_a=False,
    )
    row = coding_row(
        pair, _codes(), None, "reference", "tie", annotator="judge:test", date="2026-08-16"
    )
    assert list(row) == csv_columns()
    assert row["first_error_pos_a"] == "0.35" and row["repetition_onset_a"] == "none"
    assert row["plan_stated_b"] == "unjudged"
    for value in row.values():
        assert "BF16" not in value and "IQ2_M" not in value  # rows stay blind


def test_report_places_codes_on_the_failing_side() -> None:
    # only_reference => the comparison rung failed; its rumination must land
    # in the failing column.
    pair = JudgedPair(
        pack_id="p1",
        comparison="BF16-vs-IQ2_M",
        category="only_reference",
        reference_passed=True,
        comparison_passed=False,
        reference_codes=_codes(rumination="n"),
        comparison_codes=_codes(rumination="y", abandoned="y"),
        better_calibrated="reference",
        stronger_reasoning="reference",
    )
    report = render_judge_report(
        [pair], target_comparison="BF16-vs-IQ2_M", judge_identity="judge:test"
    )
    lines = [line for line in report.splitlines() if line.startswith("| rumination")]
    assert lines[0] == "| rumination | 1/1 | 0/1 |"  # target block first
    assert "| BF16-vs-IQ2_M | discordant | 1 | 0 | 0 | 0 | 0 |" in report


def test_report_counts_missing_sides_instead_of_dropping_them() -> None:
    pair = JudgedPair(
        pack_id="p2",
        comparison="BF16-vs-Q8_0",
        category="both_pass",
        reference_passed=True,
        comparison_passed=True,
        reference_codes=None,
        comparison_codes=_codes(),
        better_calibrated="unjudged",
        stronger_reasoning="unjudged",
    )
    report = render_judge_report(
        [pair], target_comparison="BF16-vs-IQ2_M", judge_identity="judge:test"
    )
    assert "per-trace verdicts missing (malformed/error): 1" in report
