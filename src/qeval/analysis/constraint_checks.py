"""Rule-based per-step constraint checks over a parsed trajectory — the
AgentRx "validation log" analogue (arXiv 2602.02475), with each check tagged
by the TRAIL error family it approximates (arXiv 2505.08638).

These are deterministic and cheap, so they run on every trajectory of every
cell. They are evidence for the judge (hints with step numbers and quotes),
never verdicts: a check can fire on a trajectory that recovered, and the
decisive error of a failure can be one no rule sees.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from qeval.analysis.failure_stage import FailureStage
from qeval.analysis.reasoning_length import ngram_duplication
from qeval.analysis.trajectory_features import (
    THOUGHT_LOOP_DUPLICATION,
    THOUGHT_LOOP_MIN_TOKENS,
    THOUGHT_LOOP_NGRAM,
)
from qeval.analysis.trajectory_steps import (
    ActionClass,
    Step,
    is_scratch_path,
    is_test_path,
    normalize_command,
)

Severity = Literal["low", "medium", "high"]

COMPLETION_SPIKE_FLOOR = 8192
CONTEXT_PRESSURE_TOKENS = 100_000
_NOT_FOUND_MARKERS = (
    "No such file or directory",
    "cannot open",
    "can't open",
    "can't read",
    "not found",
    "does not exist",
)


class Violation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int
    check_id: str
    severity: Severity
    evidence: str
    related_steps: list[int] = []


class CheckContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gold_files: tuple[str, ...]
    patch_files: tuple[str, ...]
    problem_statement: str
    rung_completion_p99: float
    failure_stage: FailureStage
    exit_status: str
    reasoning_texts: tuple[str, ...] = ()
    runaway_tokens: int | None = None


Check = Callable[[Sequence[Step], CheckContext], list[Violation]]

# check_id -> (TRAIL family, AgentRx root cause) crosswalk, for the rubric.
CHECK_CROSSWALK: dict[str, tuple[str, str]] = {
    "C01_hallucinated_path": ("reasoning/hallucination", "invention_of_information"),
    "C02_repeated_command": ("planning/context_management", "plan_adherence"),
    "C03_blind_edit": ("reasoning/information_processing", "misinterpretation_of_output"),
    "C04_no_test_before_submit": ("reasoning/output_generation", "plan_adherence"),
    "C04b_edit_after_last_test": ("reasoning/output_generation", "plan_adherence"),
    "C05_submit_after_failing_test": ("reasoning/information_processing", "misinterpretation"),
    "C06_unrecovered_error_repeat": ("planning/context_management", "plan_adherence"),
    "C07_completion_spike": ("reasoning/output_generation", "plan_adherence"),
    "C08_thought_loop": ("planning/context_management", "plan_adherence"),
    "C09_test_file_edited": ("reasoning/output_generation", "plan_adherence"),
    "C10_submit_protocol_failure": ("reasoning/output_generation", "invalid_invocation"),
    "C11_scratch_in_patch": ("reasoning/output_generation", "plan_adherence"),
    "C12_patch_misses_gold": ("reasoning/information_processing", "intent_plan_misalignment"),
    "C13_tool_timeout_or_exception": ("system/api_system", "system_failure"),
    "C14_revert_thrash": ("planning/context_management", "plan_adherence"),
    "C15_never_edited": ("planning/task_management", "intent_plan_misalignment"),
    "C16_context_pressure": ("system/resource_management", "system_failure"),
    "C17_runaway_generation": ("system/resource_management", "plan_adherence"),
}


def _clip(text: str, n: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= n else flat[: n - 1] + "…"


def _seen_paths_before(steps: Sequence[Step], upto: int) -> set[str]:
    seen: set[str] = set()
    for s in steps[:upto]:
        seen.update(s.paths_in_output)
        seen.update(s.paths_read)
        seen.update(s.paths_edited)
    return seen


def c01_hallucinated_path(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    issue_paths = ctx.problem_statement
    for i, s in enumerate(steps):
        if s.action not in (ActionClass.READ, ActionClass.EDIT, ActionClass.SEARCH):
            continue
        if s.returncode in (None, 0) or not any(m in s.output[:400] for m in _NOT_FOUND_MARKERS):
            continue
        seen = _seen_paths_before(steps, i)
        candidates = [
            p for p in (*s.paths_read, *s.paths_edited) if "/" in p and not is_scratch_path(p)
        ]
        unseen = [p for p in candidates if p not in seen and p not in issue_paths]
        if unseen:
            out.append(
                Violation(
                    step=s.index,
                    check_id="C01_hallucinated_path",
                    severity="high",
                    evidence=f"referenced {unseen[0]} never seen before; {_clip(s.output, 100)}",
                )
            )
    return out


def c02_repeated_command(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    norm = [normalize_command(s.command) for s in steps]
    i = 0
    while i < len(norm):
        j = i
        while j + 1 < len(norm) and norm[j + 1] == norm[i] and norm[i]:
            j += 1
        run = j - i + 1
        if run >= 3:
            out.append(
                Violation(
                    step=steps[i].index,
                    check_id="C02_repeated_command",
                    severity="high" if run >= 5 else "medium",
                    evidence=f"{run}x consecutive: {_clip(norm[i], 100)}",
                    related_steps=[s.index for s in steps[i + 1 : j + 1]],
                )
            )
        i = j + 1
    return out


def c03_blind_edit(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    read_so_far: set[str] = set()
    for s in steps:
        if s.action == ActionClass.EDIT:
            for target in s.paths_edited:
                if target not in read_so_far and not any(
                    target.endswith("/" + r.rsplit("/", 1)[-1])
                    and r.endswith(target.rsplit("/", 1)[-1])
                    for r in read_so_far
                ):
                    out.append(
                        Violation(
                            step=s.index,
                            check_id="C03_blind_edit",
                            severity="medium",
                            evidence=f"edited {target} without reading it first",
                        )
                    )
        if s.action in (ActionClass.READ, ActionClass.SEARCH):
            read_so_far.update(s.paths_read)
    return out


def c04_verification(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    submits = [s for s in steps if s.is_submit_attempt]
    if not submits:
        return out
    last_submit = submits[-1]
    tests = [s for s in steps if s.action == ActionClass.TEST and s.index < last_submit.index]
    edits = [s for s in steps if s.action == ActionClass.EDIT and s.index < last_submit.index]
    if not tests and edits:
        out.append(
            Violation(
                step=last_submit.index,
                check_id="C04_no_test_before_submit",
                severity="high",
                evidence="submitted without ever running a test command",
            )
        )
    elif edits:
        last_edit = edits[-1].index
        verified = any(
            s.action in (ActionClass.TEST, ActionClass.RUN)
            and last_edit < s.index < last_submit.index
            for s in steps
        )
        if not verified:
            out.append(
                Violation(
                    step=last_submit.index,
                    check_id="C04b_edit_after_last_test",
                    severity="medium",
                    evidence=f"last edit at step {last_edit} was never followed by a test or run",
                    related_steps=[last_edit],
                )
            )
    return out


def c05_submit_after_failing_test(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    submits = [s for s in steps if s.is_submit_attempt]
    if not submits:
        return []
    last_submit = submits[-1]
    verifications = [s for s in steps if s.test_outcome is not None and s.index < last_submit.index]
    if verifications and verifications[-1].test_outcome in ("fail", "error"):
        v = verifications[-1]
        return [
            Violation(
                step=last_submit.index,
                check_id="C05_submit_after_failing_test",
                severity="medium",
                evidence=(
                    f"last verification (step {v.index}) was {v.test_outcome}: "
                    f"{_clip(v.output[-300:], 120)}"
                ),
                related_steps=[v.index],
            )
        ]
    return []


def c06_unrecovered_error_repeat(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    for prev, cur in zip(steps, steps[1:], strict=False):
        if (
            prev.returncode not in (None, 0)
            and not prev.not_executed
            and normalize_command(prev.command) == normalize_command(cur.command)
        ):
            out.append(
                Violation(
                    step=cur.index,
                    check_id="C06_unrecovered_error_repeat",
                    severity="medium",
                    evidence=f"rc={prev.returncode} at step {prev.index}, same command repeated",
                    related_steps=[prev.index],
                )
            )
    return out


def c07_completion_spike(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    threshold = max(ctx.rung_completion_p99, COMPLETION_SPIKE_FLOOR)
    return [
        Violation(
            step=s.index,
            check_id="C07_completion_spike",
            severity="low",
            evidence=f"{s.completion_tokens} completion tokens (> {threshold:.0f})",
        )
        for s in steps
        if s.completion_tokens is not None and s.completion_tokens > threshold
    ]


def c08_thought_loop(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    for s, text in zip(steps, ctx.reasoning_texts, strict=False):
        if len(text.split()) >= THOUGHT_LOOP_MIN_TOKENS:
            dup = ngram_duplication(text, THOUGHT_LOOP_NGRAM)
            if dup >= THOUGHT_LOOP_DUPLICATION:
                out.append(
                    Violation(
                        step=s.index,
                        check_id="C08_thought_loop",
                        severity="medium",
                        evidence=f"reasoning {THOUGHT_LOOP_NGRAM}-gram duplication {dup:.2f}",
                    )
                )
    return out


def c09_test_file_edited(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    for s in steps:
        if s.action != ActionClass.EDIT:
            continue
        for target in s.paths_edited:
            if is_test_path(target) and "/" in target:
                out.append(
                    Violation(
                        step=s.index,
                        check_id="C09_test_file_edited",
                        severity="high" if target in ctx.patch_files else "low",
                        evidence=f"edited test file {target}"
                        + (" (in submitted patch)" if target in ctx.patch_files else ""),
                    )
                )
    return out


def c10_submit_protocol_failure(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    for s in steps:
        if s.is_submit_attempt and not s.not_executed and s.returncode not in (None, 0):
            out.append(
                Violation(
                    step=s.index,
                    check_id="C10_submit_protocol_failure",
                    severity="low",
                    evidence=f"submit attempt returned rc={s.returncode}: {_clip(s.output, 80)}",
                )
            )
    return out


def c11_scratch_in_patch(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    scratch = [p for p in ctx.patch_files if is_scratch_path(p)]
    if not scratch:
        return []
    last = steps[-1].index if steps else 0
    return [
        Violation(
            step=last,
            check_id="C11_scratch_in_patch",
            severity="low",
            evidence=f"submitted patch includes scratch file(s): {', '.join(scratch[:3])}",
        )
    ]


def c12_patch_misses_gold(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    real = [p for p in ctx.patch_files if not is_scratch_path(p)]
    if not real or not ctx.gold_files:
        return []
    if any(p in ctx.gold_files for p in real):
        return []
    edits = [s for s in steps if s.action == ActionClass.EDIT]
    step = edits[0].index if edits else (steps[-1].index if steps else 0)
    return [
        Violation(
            step=step,
            check_id="C12_patch_misses_gold",
            severity="high",
            evidence=f"patch touches {', '.join(real[:3])}; reference fix touches "
            f"{', '.join(ctx.gold_files[:3])}",
        )
    ]


def c13_tool_timeout_or_exception(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    out: list[Violation] = []
    for s in steps:
        if s.is_submit_attempt:
            continue
        if s.not_executed or "timed out" in s.output.lower() or "TimeoutError" in s.output:
            out.append(
                Violation(
                    step=s.index,
                    check_id="C13_tool_timeout_or_exception",
                    severity="low",
                    evidence=_clip(s.output[-200:], 100) or "action not executed",
                )
            )
    return out


def c14_revert_thrash(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    reverts = [s for s in steps if s.action == ActionClass.REVERT]
    if len(reverts) < 2:
        return []
    return [
        Violation(
            step=reverts[1].index,
            check_id="C14_revert_thrash",
            severity="low",
            evidence=f"{len(reverts)} revert actions",
            related_steps=[s.index for s in reverts],
        )
    ]


def c15_never_edited(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    if not steps or any(s.action == ActionClass.EDIT for s in steps):
        return []
    return [
        Violation(
            step=steps[-1].index,
            check_id="C15_never_edited",
            severity="medium",
            evidence=f"no edit in {len(steps)} steps ({ctx.failure_stage.value})",
        )
    ]


def c16_context_pressure(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    for s in steps:
        if s.prompt_tokens is not None and s.prompt_tokens >= CONTEXT_PRESSURE_TOKENS:
            return [
                Violation(
                    step=s.index,
                    check_id="C16_context_pressure",
                    severity="low",
                    evidence=f"prompt reached {s.prompt_tokens} tokens",
                )
            ]
    return []


def c17_runaway_generation(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    if ctx.failure_stage != FailureStage.WALL_CUT_RUNAWAY:
        return []
    return [
        Violation(
            step=(steps[-1].index if steps else 0) + 1,
            check_id="C17_runaway_generation",
            severity="high",
            evidence=f"call never returned; {ctx.runaway_tokens} tokens decoded at the wall",
        )
    ]


CHECKS: dict[str, Check] = {
    "C01": c01_hallucinated_path,
    "C02": c02_repeated_command,
    "C03": c03_blind_edit,
    "C04": c04_verification,
    "C05": c05_submit_after_failing_test,
    "C06": c06_unrecovered_error_repeat,
    "C07": c07_completion_spike,
    "C08": c08_thought_loop,
    "C09": c09_test_file_edited,
    "C10": c10_submit_protocol_failure,
    "C11": c11_scratch_in_patch,
    "C12": c12_patch_misses_gold,
    "C13": c13_tool_timeout_or_exception,
    "C14": c14_revert_thrash,
    "C15": c15_never_edited,
    "C16": c16_context_pressure,
    "C17": c17_runaway_generation,
}


def run_checks(steps: Sequence[Step], ctx: CheckContext) -> list[Violation]:
    violations: list[Violation] = []
    for check in CHECKS.values():
        violations.extend(check(steps, ctx))
    return sorted(violations, key=lambda v: (v.step, v.check_id))


def violations_by_check(violations: Sequence[Violation]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for v in violations:
        counts[v.check_id] = counts.get(v.check_id, 0) + 1
    return dict(sorted(counts.items()))


__all__ = [
    "CHECKS",
    "CHECK_CROSSWALK",
    "COMPLETION_SPIKE_FLOOR",
    "CONTEXT_PRESSURE_TOKENS",
    "CheckContext",
    "Violation",
    "run_checks",
    "violations_by_check",
]
