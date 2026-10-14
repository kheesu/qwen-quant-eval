"""LLM-judge failure attribution over the blinded failure pack, against the
pre-registered rubric notes/failure_attribution_rubric.md (2026-10-14).

One trajectory per call. Conditions: ``main`` (AgentRx checklist + the
rule-based validation log, outcome-informed), ``blind`` (no outcome, no
reference patch, no gold-derived hints; asks for an outcome guess),
``nolog`` (main without the log), ``retest`` (main repeated), and ``bisect``
(Who&When binary search over transcript prefixes). Malformed output stays
None and is counted, never repaired.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from qeval.analysis.failure_pack import PackItem
from qeval.analysis.failure_stage import CUT_STAGES
from qeval.analysis.trace_pairs import clip
from qeval.judges.trace_pack import extract_json_object

RUBRIC_VERSION = "failure-attribution-rubric-v1 (notes/failure_attribution_rubric.md, 2026-10-14)"

Leaf = Literal[
    "wrong_localization",
    "wrong_fix",
    "misread_output",
    "hallucinated_reference",
    "malformed_action",
    "repeat_loop",
    "dither_drift",
    "runaway_generation",
    "unverified_or_abandoned",
    "no_model_error",
]
LEAVES: tuple[str, ...] = Leaf.__args__  # type: ignore[attr-defined]
CLASS_OF: dict[str, str] = {
    "wrong_localization": "capability",
    "wrong_fix": "capability",
    "misread_output": "capability",
    "hallucinated_reference": "capability",
    "malformed_action": "capability",
    "repeat_loop": "process",
    "dither_drift": "process",
    "runaway_generation": "process",
    "unverified_or_abandoned": "process",
    "no_model_error": "harness",
}
Condition = Literal["main", "blind", "nolog", "retest"]
CONDITIONS: tuple[str, ...] = ("main", "blind", "nolog", "retest", "bisect")
BISECT_MAX_CALLS = 6

TAXONOMY_DEFINITIONS = """\
CAPABILITY errors (the agent could not do the engineering):
- wrong_localization: never reads or edits the file/function the fix must touch, or \
commits to editing a different one.
- wrong_fix: right location, wrong change — incorrect semantics, incomplete coverage of \
the issue, or a change that breaks previously passing tests.
- misread_output: acts contrary to what a tool output showed (a failing test read as \
passing, a traceback or grep result misread, a non-zero return code ignored) and the \
subsequent plan rests on that misreading.
- hallucinated_reference: invents a path, module, API, flag, or test name that does not \
exist and builds on it (a typo corrected in the next step does not count).
- malformed_action: emits a command the shell cannot run as intended (broken heredoc, \
sed or quoting; no command; format non-compliance) at the decisive point.
PROCESS errors (the agent could have done it but did not get there):
- repeat_loop: three or more consecutive attempts at the same operation with the same \
result and no change of approach, consuming the budget.
- dither_drift: low-content wandering (ls/cat/echo/re-reads, broad searches, unrelated \
files) with no edit or no convergence; goal deviation without a loop.
- runaway_generation: a single model call that never terminated (killed at the wall) or \
an outsized thinking step that left no budget.
- unverified_or_abandoned: submits without running any test or reproduction after the \
edit, submits despite visible failing output, submits an empty or trivial patch, or \
gives up.
HARNESS (no decisive model error):
- no_model_error: pace was reasonable and the work was on track; the step or wall limit \
(or an environment failure) is what ended it."""

DECISION_RULES = """\
Decision rules:
1. A run that was cut by a limit gets no_model_error ONLY if the work up to the cut was \
on track (recoverable_at_cut = y). Otherwise name the error that made recovery impossible.
2. runaway_generation is reserved for the call that never returned (the step after the \
last recorded one) or a visibly enormous thinking step; wandering that ends in a step \
cut is dither_drift.
3. When a capability error causes a process symptom (loops caused by a hallucinated path, \
re-reads caused by a misread output), name the capability error.
4. critical_step = 0 means "no decisive model error" and is legal only with \
no_model_error."""


class SecondaryError(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int
    code: Leaf
    impact: Literal["low", "medium", "high"]
    evidence: str


class FailureVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    critical_step: int
    root_cause: Leaf
    evidence: str
    rationale: str
    secondary_errors: list[SecondaryError]
    recoverable_at_cut: Literal["y", "n", "na"]
    localization_reached: Literal["y", "n", "na"]
    confidence: Literal["low", "medium", "high"]
    outcome_guess: Literal["resolved", "failed", "na"]


class BisectVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decisive_error_in_prefix: Literal["y", "n"]
    step: int | None
    code: Leaf | None


def _schema_of(model_cls: type[BaseModel]) -> str:
    return json.dumps(model_cls.model_json_schema(), sort_keys=True)


# --------------------------------------------------------------------------- #
# Prompt sections
# --------------------------------------------------------------------------- #


def _outcome_section(item: PackItem) -> str:
    if item.stage in CUT_STAGES:
        return (
            f"Stage: {item.stage.value}. The run was stopped by a limit before any "
            "submission (see the final notice in the transcript)."
        )
    if item.report is None:
        return f"Stage: {item.stage.value}. No patch was evaluated."
    r = item.report
    f2p_total = len(r.f2p_failed) + len(r.f2p_passed)
    lines = [
        f"Stage: {item.stage.value}. Patch "
        + ("applied cleanly." if r.patch_applied else "did NOT apply."),
        f"Failing FAIL_TO_PASS tests ({len(r.f2p_failed)} of {f2p_total}): "
        + (", ".join(r.f2p_failed[:8]) if r.f2p_failed else "none"),
        "PASS_TO_PASS regressions: " + (", ".join(r.p2p_failed[:8]) if r.p2p_failed else "none"),
    ]
    return "\n".join(lines)


def _checks_section(item: PackItem, *, withhold_gold: bool) -> str:
    rows = []
    for v in item.violations:
        if withhold_gold and (
            "gold" in str(v.get("check_id", "")) or v.get("check_id") == "C12_patch_misses_gold"
        ):
            continue
        evidence = clip(str(v.get("evidence", "")), 200)
        rows.append(f"- step {v.get('step')} [{v.get('severity')}] {v.get('check_id')}: {evidence}")
    if not withhold_gold:
        hints = item.gold_hints
        rows.append(
            "- reference-file hints: first read of a file the reference fix touches at step "
            f"{hints.get('first_view_step')}, first edit of one at step "
            f"{hints.get('first_edit_step')}, submitted patch touches one: "
            f"{hints.get('patch_touches_gold')}"
        )
    if not rows:
        return "(no automatic checks fired for this run)"
    return "\n".join(rows)


def _task_block(condition: str) -> str:
    if condition == "blind":
        return (
            "## Your task\n"
            "You are NOT told whether this run succeeded. Decide whether it contains a decisive "
            "error — the earliest step after which, given what the agent then did, failure "
            "became unavoidable (the first mistake never recovered from, not the first mistake). "
            "If you find none, set critical_step to 0 and root_cause to no_model_error. In every "
            "case set outcome_guess to your best guess ('resolved' or 'failed'). Then name ONE "
            "root cause from the taxonomy, list up to 5 secondary errors, and quote evidence "
            "VERBATIM from the decisive step."
        )
    return (
        "## Your task\n"
        "1. Find the DECISIVE STEP: the earliest step after which, given what the agent then "
        "did, the failure became unavoidable. Not the first mistake — the first mistake that "
        "was never recovered from. If the run was cut by a limit and the work up to the cut "
        "was on track with no such mistake, the decisive step is the cut notice (the step "
        "after the last recorded step) and the root cause is no_model_error.\n"
        "2. Name ONE root cause from the taxonomy. Apply the definitions and decision rules "
        "exactly.\n"
        "3. List up to 5 secondary errors (any step, any code, impact low/medium/high).\n"
        "4. Quote evidence VERBATIM from the decisive step.\n"
        "Set outcome_guess to 'na'."
    )


def failure_prompt(item: PackItem, *, condition: str, max_chars: int = 6000) -> str:
    """The all-at-once attribution prompt for one trajectory."""
    informed = condition in ("main", "nolog", "retest")
    header = (
        "You are attributing the outcome of ONE software-engineering agent run to its decisive "
        "step. The agent worked in a bash shell on a repository to fix the issue below. The "
        "transcript lists its steps in order: REASONING (its private thinking, clipped), "
        "THOUGHT (what it said), $ the command it ran, and -> the clipped output with its "
        "return code. Clipping is marked […]. Step numbers are what you must cite."
    )
    sections = [
        header,
        "",
        _task_block(condition),
        "",
        "## Taxonomy",
        TAXONOMY_DEFINITIONS,
        "",
        DECISION_RULES,
        "",
        "## Issue given to the agent",
        clip(item.problem_statement, max_chars) or "(empty)",
        "",
        f"## Transcript ({item.n_steps} recorded steps)",
        item.transcript or "(empty)",
        "",
        "## Submitted patch",
        clip(item.patch, max_chars) or "(no patch was submitted)",
    ]
    if informed:
        sections += [
            "",
            "## Outcome",
            _outcome_section(item),
            "",
            "## Reference fix (the maintainers' patch; the agent never saw it)",
            "Files: " + (", ".join(item.gold_files) or "(unknown)"),
            clip(item.gold_patch, max_chars) or "(unavailable)",
        ]
    if condition != "nolog":
        sections += [
            "",
            "## Automatic checks (rule-based, may be incomplete; use as hints, not verdicts)",
            _checks_section(item, withhold_gold=not informed),
        ]
    sections += [
        "",
        "Respond with ONLY a JSON object matching this schema (no markdown fence, no "
        f"commentary): {_schema_of(FailureVerdict)}",
    ]
    return "\n".join(sections)


def _prefix_transcript(item: PackItem, k: int) -> str:
    """Steps 1..k of the rendered transcript."""
    marker = f"\n### Step {k + 1}"
    text = item.transcript
    idx = text.find(marker)
    if idx == -1:
        idx = text.find(f"\n### Step {k + 1} ")
    return text if idx == -1 else text[:idx]


def bisect_prompt(item: PackItem, k: int, *, max_chars: int = 6000) -> str:
    return "\n".join(
        [
            "You are checking a PREFIX of one software-engineering agent run. The agent worked in "
            "a bash shell on a repository to fix the issue below. You see only steps 1 to "
            f"{k} of {item.n_steps}; the run later FAILED.",
            "",
            "Question: does this prefix ALREADY contain the decisive error — the earliest step "
            "after which, given what the agent then did, failure became unavoidable? If yes, "
            "name the step and the root cause from the taxonomy; if the prefix is still on "
            "track, answer n.",
            "",
            "## Taxonomy",
            TAXONOMY_DEFINITIONS,
            "",
            "## Issue given to the agent",
            clip(item.problem_statement, max_chars) or "(empty)",
            "",
            f"## Transcript prefix (steps 1–{k})",
            _prefix_transcript(item, k) or "(empty)",
            "",
            "Respond with ONLY a JSON object matching this schema (no markdown fence, no "
            f"commentary): {_schema_of(BisectVerdict)}",
        ]
    )


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def parse_failure_verdict(content: str, *, n_steps: int, condition: str) -> FailureVerdict | None:
    candidate = extract_json_object(content)
    if candidate is None:
        return None
    try:
        verdict = FailureVerdict.model_validate_json(candidate)
    except ValueError:
        return None
    if verdict.critical_step < 0 or verdict.critical_step > n_steps + 1:
        return None
    if verdict.critical_step == 0 and verdict.root_cause != "no_model_error":
        return None
    if any(s.step < 0 or s.step > n_steps + 1 for s in verdict.secondary_errors):
        return None
    if len(verdict.secondary_errors) > 5:
        return None
    return verdict


def parse_bisect_verdict(content: str, *, k: int) -> BisectVerdict | None:
    candidate = extract_json_object(content)
    if candidate is None:
        return None
    try:
        verdict = BisectVerdict.model_validate_json(candidate)
    except ValueError:
        return None
    if verdict.decisive_error_in_prefix == "y" and (verdict.step is None or verdict.step > k):
        return None
    return verdict


# --------------------------------------------------------------------------- #
# Call enumeration and assembly
# --------------------------------------------------------------------------- #

JudgeCall = Callable[[str, str], "str | None"]


def call_id(pack_id: str, condition: str, *, k: int | None = None) -> str:
    if condition == "bisect":
        return f"bisect:{pack_id}:k{k}"
    return f"failure:{pack_id}:{condition}"


def enumerate_calls(items: Sequence[PackItem], *, conditions: Sequence[str]) -> dict[str, str]:
    """All-at-once prompts (bisect is sequential and enumerated by the driver)."""
    calls: dict[str, str] = {}
    for item in items:
        for condition in conditions:
            if condition == "bisect" or condition not in item.sets:
                continue
            calls[call_id(item.pack_id, condition)] = failure_prompt(item, condition=condition)
    return calls


class BisectResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    critical_step: int | None  # smallest k whose prefix contains the error
    code: str | None
    calls: int
    unjudged: bool


def bisect_item(item: PackItem, complete: JudgeCall) -> BisectResult:
    """Lower-bound search for the smallest prefix that contains the decisive error."""
    lo, hi = 1, item.n_steps + 1  # hi = "the whole run (incl. cut notice)"
    code: str | None = None
    calls = 0
    unjudged = False
    while lo < hi and calls < BISECT_MAX_CALLS:
        mid = (lo + hi) // 2
        content = complete(call_id(item.pack_id, "bisect", k=mid), bisect_prompt(item, mid))
        calls += 1
        verdict = parse_bisect_verdict(content, k=mid) if content else None
        if verdict is None:
            unjudged = True
            break
        if verdict.decisive_error_in_prefix == "y":
            hi = verdict.step if verdict.step is not None else mid
            code = verdict.code
        else:
            lo = mid + 1
    step = hi if not unjudged and lo >= hi else None
    return BisectResult(
        pack_id=item.pack_id, critical_step=step, code=code, calls=calls, unjudged=unjudged
    )


class JudgedItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    n_steps: int
    sets: list[str]
    verdicts: dict[str, FailureVerdict | None]
    bisect: BisectResult | None


def judge_pack(
    items: Sequence[PackItem],
    complete: JudgeCall,
    *,
    conditions: Sequence[str],
) -> list[JudgedItem]:
    judged: list[JudgedItem] = []
    for item in items:
        verdicts: dict[str, FailureVerdict | None] = {}
        for condition in conditions:
            if condition == "bisect" or condition not in item.sets:
                continue
            content = complete(
                call_id(item.pack_id, condition), failure_prompt(item, condition=condition)
            )
            verdicts[condition] = (
                parse_failure_verdict(content, n_steps=item.n_steps, condition=condition)
                if content
                else None
            )
        bisect = (
            bisect_item(item, complete)
            if "bisect" in conditions and "bisect" in item.sets
            else None
        )
        judged.append(
            JudgedItem(
                pack_id=item.pack_id,
                n_steps=item.n_steps,
                sets=item.sets,
                verdicts=verdicts,
                bisect=bisect,
            )
        )
    return judged


SHEET_FIELDS = [
    "critical_step",
    "root_cause",
    "recoverable_at_cut",
    "localization_reached",
    "confidence",
    "outcome_guess",
    "evidence",
]


def sheet_rows(judged: Sequence[JudgedItem], *, annotator: str, date: str) -> list[dict[str, str]]:
    """One CSV row per (pack_id, condition) with the verdict's scalar fields."""
    rows: list[dict[str, str]] = []
    for j in judged:
        for condition, verdict in j.verdicts.items():
            row = {
                "pack_id": j.pack_id,
                "condition": condition,
                "annotator": annotator,
                "date": date,
            }
            for field in SHEET_FIELDS:
                row[field] = str(getattr(verdict, field)) if verdict is not None else "unjudged"
            row["secondary"] = (
                "|".join(f"{s.step}:{s.code}:{s.impact}" for s in verdict.secondary_errors)
                if verdict is not None
                else ""
            )
            rows.append(row)
        if j.bisect is not None:
            rows.append(
                {
                    "pack_id": j.pack_id,
                    "condition": "bisect",
                    "annotator": annotator,
                    "date": date,
                    "critical_step": str(j.bisect.critical_step)
                    if j.bisect.critical_step
                    else "unjudged",
                    "root_cause": j.bisect.code or "unjudged",
                    "recoverable_at_cut": "",
                    "localization_reached": "",
                    "confidence": "",
                    "outcome_guess": "",
                    "evidence": f"calls={j.bisect.calls}",
                    "secondary": "",
                }
            )
    return rows


def sheet_columns() -> list[str]:
    return ["pack_id", "condition", "annotator", "date", *SHEET_FIELDS, "secondary"]


def failure_class_of(leaf: str) -> str:
    return CLASS_OF.get(leaf, "unjudged")


def load_raw_contents(path: Any) -> dict[str, str | None]:
    contents: dict[str, str | None] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            contents[row["call_id"]] = row.get("content")
    return contents


__all__ = [
    "BISECT_MAX_CALLS",
    "CLASS_OF",
    "CONDITIONS",
    "LEAVES",
    "RUBRIC_VERSION",
    "BisectResult",
    "BisectVerdict",
    "FailureVerdict",
    "JudgedItem",
    "SecondaryError",
    "bisect_item",
    "bisect_prompt",
    "call_id",
    "enumerate_calls",
    "failure_class_of",
    "failure_prompt",
    "judge_pack",
    "load_raw_contents",
    "parse_bisect_verdict",
    "parse_failure_verdict",
    "sheet_columns",
    "sheet_rows",
]
