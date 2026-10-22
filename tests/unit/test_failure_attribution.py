# ruff: noqa: E501
"""Tests for the failure-attribution pack, judge module, statistics, and agreement."""

from __future__ import annotations

import json

from qeval.analysis.failure_pack import (
    CutInfo,
    EvalReport,
    PackItem,
    assert_no_leak,
    assign_sets,
    cut_notice,
    pack_id_of,
    pack_key,
    render_step_transcript,
)
from qeval.analysis.failure_stage import FailureStage
from qeval.analysis.final_board import FINAL_RUNGS
from qeval.judges.failure_agreement import (
    calibration_metrics,
    compare_failure_sheets,
    step_agreement,
)
from qeval.judges.failure_attribution import (
    FailureVerdict,
    JudgedItem,
    bisect_item,
    bisect_prompt,
    enumerate_calls,
    failure_prompt,
    judge_pack,
    parse_failure_verdict,
    sheet_columns,
    sheet_rows,
)
from qeval.judges.failure_stats import (
    blind_validity,
    class_share_contrasts,
    cmh_stratified,
    permutation_chi_square,
    position_contrasts,
    same_instance_agreement,
    spearman,
    unblind,
)

# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _native(n_steps: int, *, with_exit: bool = True) -> dict:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "issue"}]
    for i in range(1, n_steps + 1):
        messages.append(
            {
                "role": "assistant",
                "content": f"THOUGHT: step {i}",
                "reasoning_content": "think " * 200,
                "extra": {
                    "actions": [{"command": f"echo {i}"}],
                    "timestamp": 1700000000.0 + i,
                    "response": {
                        "model": "qwen-IQ2_M-leak",
                        "timings": {"predicted_per_second": 12.4, "predicted_n": 10},
                        "usage": {"completion_tokens": 10},
                    },
                },
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": f"out {i}",
                "extra": {"returncode": 0, "raw_output": f"out {i} " * 100, "timestamp": 1.0},
            }
        )
    if with_exit:
        messages.append({"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}})
    return {"messages": messages, "info": {}}


def test_transcript_keeps_every_step_and_leaks_nothing() -> None:
    text, n, tier = render_step_transcript(_native(40))
    assert n == 40 and tier == 0
    assert text.count("### Step ") == 40
    assert "REASONING (1200 chars)" in text and "[…]" in text
    assert_no_leak(text)  # no model name, timings, timestamps


def test_transcript_shrinks_by_tier_instead_of_dropping_steps() -> None:
    text, n, tier = render_step_transcript(_native(80), budget_chars=20_000)
    assert n == 80 and tier > 0
    assert text.count("### Step ") == 80


def test_cut_notices() -> None:
    runaway = CutInfo(kind="wall_runaway", cut_after_step=9, killed_call_decoded_tokens=103658)
    text, n, _ = render_step_transcript(_native(9, with_exit=False), cut=runaway)
    assert "### Step 10 — CALL NEVER RETURNED" in text and "103,658 tokens" in text
    assert "75-step limit" in cut_notice(
        CutInfo(kind="step", cut_after_step=75, killed_call_decoded_tokens=None)
    )
    assert (
        cut_notice(CutInfo(kind="none", cut_after_step=None, killed_call_decoded_tokens=None)) == ""
    )


def test_pack_id_hides_identity_but_is_deterministic() -> None:
    a = pack_id_of("IQ2_M", 43, "x__y-1")
    assert a == pack_id_of("IQ2_M", 43, "x__y-1")
    assert a != pack_id_of("BF16", 43, "x__y-1") and a != pack_id_of("IQ2_M", 42, "x__y-1")
    assert "IQ2" not in a and len(a) == 10


def _item(
    pack_id: str,
    rung: str,
    seed: int,
    iid: str,
    *,
    resolved: bool,
    stage: FailureStage,
    n_steps: int = 20,
) -> PackItem:
    text, n, tier = render_step_transcript(_native(n_steps))
    return PackItem(
        pack_id=pack_id,
        rung=rung,
        seed=seed,
        instance_id=iid,
        run_id="run",
        resolved=resolved,
        stage=stage,
        cut=CutInfo(kind="none", cut_after_step=None, killed_call_decoded_tokens=None),
        n_steps=n,
        transcript=text,
        clip_tier=tier,
        problem_statement="f returns 1",
        patch="diff --git a/pkg/mod.py b/pkg/mod.py",
        gold_patch="diff --git a/pkg/mod.py b/pkg/mod.py",
        gold_files=["pkg/mod.py"],
        difficulty="<15 min fix",
        report=None
        if stage == FailureStage.STEP_CUT
        else EvalReport(patch_applied=True, f2p_failed=["t::a"], f2p_passed=[], p2p_failed=[]),
        violations=[
            {"step": 3, "check_id": "C02_repeated_command", "severity": "medium", "evidence": "3x"},
            {"step": 5, "check_id": "C12_patch_misses_gold", "severity": "high", "evidence": "x"},
        ],
        gold_hints={
            "first_mention_step": 1,
            "first_view_step": 2,
            "first_edit_step": 4,
            "patch_touches_gold": True,
        },
        sets=[],
        model_calls=n_steps,
        generated_tokens=100,
        wall_time_seconds=10.0,
    )


def _board() -> list[PackItem]:
    items = []
    k = 0
    for rung in ("BF16", "Q8_0", "Q4_K_M", "IQ2_M"):
        for seed in (42, 43):
            for i in range(12):
                k += 1
                if i < 4:
                    stage, resolved = FailureStage.RESOLVED, True
                elif i < 8:
                    stage, resolved = FailureStage.F2P_FAIL, False
                else:
                    stage, resolved = FailureStage.STEP_CUT, False
                items.append(
                    _item(
                        pack_id_of(rung, seed, f"i{i}"),
                        rung,
                        seed,
                        f"i{i}",
                        resolved=resolved,
                        stage=stage,
                    )
                )
    return items


def test_assign_sets_follows_the_registered_rule() -> None:
    items = assign_sets(_board())
    main = [it for it in items if "main" in it.sets]
    assert all(not it.resolved for it in main) and len(main) == 64
    blind = [it for it in items if "blind" in it.sets]
    assert sum(it.resolved for it in blind) == 32  # 10 per rung capped by 8 available -> 8*4
    ablation = [it for it in items if "nolog" in it.sets]
    assert all(it.stage == FailureStage.F2P_FAIL for it in ablation)
    assert {"nolog", "bisect", "retest"} <= set(ablation[0].sets)
    calibration = [it for it in items if "calibration" in it.sets]
    assert sum(it.stage == FailureStage.STEP_CUT for it in calibration) == 16
    assert sum(it.stage == FailureStage.F2P_FAIL for it in calibration) == 16
    assert sum(it.resolved for it in calibration) == 4
    assert sorted(it.rung for it in calibration if it.resolved) == sorted(FINAL_RUNGS)
    key = pack_key(items)
    assert key[items[0].pack_id]["rung"] == items[0].rung and "sets" in key[items[0].pack_id]


# --------------------------------------------------------------------------- #
# Prompts and parsing
# --------------------------------------------------------------------------- #


def test_prompt_conditions_show_and_withhold_the_right_sections() -> None:
    item = assign_sets(_board())[5]
    main = failure_prompt(item, condition="main")
    blind = failure_prompt(item, condition="blind")
    nolog = failure_prompt(item, condition="nolog")
    assert "## Outcome" in main and "## Reference fix" in main and "C02_repeated_command" in main
    assert "## Outcome" not in blind and "## Reference fix" not in blind
    assert "C02_repeated_command" in blind and "C12_patch_misses_gold" not in blind
    assert "reference-file hints" not in blind
    assert "## Automatic checks" not in nolog and "## Outcome" in nolog
    assert "outcome_guess" in blind
    for text in (main, blind, nolog):
        assert_no_leak(text.replace("qwen", ""))  # taxonomy/schema text must not name rungs either


VERDICT = {
    "critical_step": 4,
    "root_cause": "wrong_fix",
    "evidence": "sed -i",
    "rationale": "x",
    "secondary_errors": [{"step": 3, "code": "repeat_loop", "impact": "low", "evidence": "3x"}],
    "recoverable_at_cut": "na",
    "localization_reached": "y",
    "confidence": "high",
    "outcome_guess": "na",
}


def test_parse_failure_verdict_rejects_rule_violations() -> None:
    ok = parse_failure_verdict(
        "```json\n" + json.dumps(VERDICT) + "\n```", n_steps=20, condition="main"
    )
    assert ok is not None and ok.root_cause == "wrong_fix"
    assert (
        parse_failure_verdict(
            json.dumps({**VERDICT, "critical_step": 22}), n_steps=20, condition="main"
        )
        is None
    )
    assert (
        parse_failure_verdict(
            json.dumps({**VERDICT, "critical_step": 0}), n_steps=20, condition="main"
        )
        is None
    )
    assert (
        parse_failure_verdict(
            json.dumps({**VERDICT, "critical_step": 0, "root_cause": "no_model_error"}),
            n_steps=20,
            condition="blind",
        )
        is not None
    )
    assert (
        parse_failure_verdict(json.dumps({**VERDICT, "extra": 1}), n_steps=20, condition="main")
        is None
    )
    assert parse_failure_verdict("not json", n_steps=20, condition="main") is None


def test_judge_pack_rows_and_bisect_converge() -> None:
    items = assign_sets(_board())
    subset = [it for it in items if "bisect" in it.sets][:2]
    seen: list[str] = []

    def complete(cid: str, prompt: str) -> str | None:
        seen.append(cid)
        if cid.startswith("bisect:"):
            k = int(cid.rsplit("k", 1)[1])
            assert f"steps 1–{k}" in prompt
            return json.dumps(
                {
                    "decisive_error_in_prefix": "y" if k >= 7 else "n",
                    "step": 7 if k >= 7 else None,
                    "code": "wrong_fix" if k >= 7 else None,
                }
            )
        return json.dumps(VERDICT)

    judged = judge_pack(subset, complete, conditions=["main", "blind", "nolog", "retest", "bisect"])
    assert all(set(j.verdicts) == {"main", "blind", "nolog", "retest"} for j in judged)
    assert all(
        j.bisect is not None and j.bisect.critical_step == 7 and j.bisect.calls <= 6 for j in judged
    )
    rows = sheet_rows(judged, annotator="t", date="d")
    assert len(rows) == 2 * 5 and set(rows[0]) == set(sheet_columns())
    calls = enumerate_calls(subset, conditions=["main", "bisect"])
    assert len(calls) == 2 and all(c.startswith("failure:") for c in calls)
    assert "steps 1–7" in bisect_prompt(subset[0], 7)


def test_bisect_unjudged_on_malformed() -> None:
    item = assign_sets(_board())[5]
    result = bisect_item(item, lambda cid, prompt: "garbage")
    assert result.unjudged and result.critical_step is None


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def _judged(items: list[PackItem], leaf_for: dict[str, str]) -> list[JudgedItem]:
    out = []
    for it in items:
        verdicts = {}
        for cond in ("main", "blind"):
            if cond in it.sets:
                leaf = leaf_for.get(it.rung, "wrong_fix")
                if cond == "blind" and it.resolved:
                    v = FailureVerdict(
                        **{
                            **VERDICT,
                            "critical_step": 0,
                            "root_cause": "no_model_error",
                            "outcome_guess": "resolved",
                        }
                    )
                else:
                    v = FailureVerdict(
                        **{
                            **VERDICT,
                            "root_cause": leaf,
                            "critical_step": 4 if it.rung == "BF16" else 2,
                            "outcome_guess": "failed" if cond == "blind" else "na",
                        }
                    )
                verdicts[cond] = v
        out.append(
            JudgedItem(
                pack_id=it.pack_id, n_steps=it.n_steps, sets=it.sets, verdicts=verdicts, bisect=None
            )
        )
    return out


def test_pre_registered_blocks_compute_per_seed() -> None:
    items = assign_sets(_board())
    judged = _judged(
        items,
        {"BF16": "wrong_fix", "IQ2_M": "repeat_loop", "Q8_0": "wrong_fix", "Q4_K_M": "wrong_fix"},
    )
    rows = unblind(judged, pack_key(items))
    contrasts = class_share_contrasts(rows, failure_class="process")
    iq2 = next(c for c in contrasts if c.rung == "IQ2_M")
    assert set(iq2.per_seed) == {42, 43} and iq2.same_direction_seeds == 2 and iq2.cmh_p < 0.01
    q8 = next(c for c in contrasts if c.rung == "Q8_0")
    assert q8.cmh_p == 1.0 and q8.cmh_p_holm is not None
    positions = position_contrasts(rows)
    assert all(c.comparison_median < c.reference_median for c in positions)
    agreement = same_instance_agreement(rows)
    assert next(a for a in agreement if a.rung == "IQ2_M").same_leaf == 0
    assert next(a for a in agreement if a.rung == "Q8_0").same_leaf == 8
    validity = blind_validity(rows)
    assert validity.false_attribution == 0 and validity.detection == validity.n_failed
    assert validity.outcome_guess_correct == validity.outcome_guess_n


def test_cmh_and_permutation_and_spearman() -> None:
    stat, p = cmh_stratified([(10, 5, 2, 13), (9, 6, 3, 12)])
    assert stat > 8 and p < 0.01
    assert cmh_stratified([(5, 5, 5, 5)])[1] == 1.0
    assert permutation_chi_square([[10, 0], [0, 10]], n_resamples=500) < 0.05
    assert permutation_chi_square([[5, 5], [5, 5]], n_resamples=500) > 0.5
    assert spearman([1, 2, 3, 4], [2, 4, 6, 8]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0


# --------------------------------------------------------------------------- #
# Agreement / calibration
# --------------------------------------------------------------------------- #


def test_step_agreement_and_sheet_comparison() -> None:
    s = step_agreement([(5, 5), (5, 6), (5, 9), (5, 20)])
    assert s.exact == 0.25 and s.acc1 == 0.5 and s.acc3 == 0.5 and s.acc5 == 0.75
    a = [
        {
            "pack_id": "p1",
            "condition": "main",
            "critical_step": "5",
            "root_cause": "wrong_fix",
            "recoverable_at_cut": "na",
            "localization_reached": "y",
        },
        {
            "pack_id": "p2",
            "condition": "main",
            "critical_step": "7",
            "root_cause": "repeat_loop",
            "recoverable_at_cut": "n",
            "localization_reached": "n",
        },
    ]
    b = [
        {
            "pack_id": "p1",
            "condition": "retest",
            "critical_step": "6",
            "root_cause": "wrong_fix",
            "recoverable_at_cut": "na",
            "localization_reached": "y",
        },
        {
            "pack_id": "p2",
            "condition": "retest",
            "critical_step": "7",
            "root_cause": "dither_drift",
            "recoverable_at_cut": "n",
            "localization_reached": "n",
        },
    ]
    c = compare_failure_sheets(a, b, n_steps={"p1": 20, "p2": 20})
    assert c.n == 2 and c.root_cause_agreement == 0.5 and c.class_agreement == 1.0
    assert c.steps.exact == 0.5 and c.steps.acc1 == 1.0


def test_calibration_metrics() -> None:
    human = [
        {
            "pack_id": "p1",
            "critical_step": "5",
            "root_cause": "wrong_fix",
            "secondary": "3:repeat_loop:low",
        },
        {"pack_id": "p2", "critical_step": "7", "root_cause": "repeat_loop", "secondary": ""},
    ]
    judge = [
        {
            "pack_id": "p1",
            "condition": "main",
            "critical_step": "5",
            "root_cause": "wrong_fix",
            "secondary": "4:repeat_loop:low|9:dither_drift:low",
        },
        {
            "pack_id": "p2",
            "condition": "main",
            "critical_step": "9",
            "root_cause": "wrong_fix",
            "secondary": "",
        },
    ]
    m = calibration_metrics(human, judge)
    assert m.n == 2 and m.location_accuracy == 0.5 and m.joint_accuracy == 0.5
    assert m.span_precision == 0.5 and m.span_recall == 1.0
    assert 0 < m.leaf_macro_f1 < 1
