"""One feature row per (rung, seed, instance): step telemetry, the failure
stage, and gold-patch-grounded localization signals.

Gold grounding: SWE-bench Verified ships the maintainers' patch, so "did the
agent find the right place" is checkable without a judge — the first step
that *mentions* a gold file (in a command or an observation), the first step
that *reads* one, the first step that *edits* one, and whether the submitted
patch touches one (localization recall) or only other files.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.failure_stage import (
    FailureStage,
    f2p_pass_fraction,
    p2p_fail_count,
)
from qeval.analysis.reasoning_length import ngram_duplication
from qeval.analysis.trajectory_steps import (
    ActionClass,
    Step,
    is_scratch_path,
    is_test_path,
    normalize_command,
)

THOUGHT_LOOP_NGRAM = 12
THOUGHT_LOOP_MIN_TOKENS = 200
THOUGHT_LOOP_DUPLICATION = 0.5

_DIFF_FILE_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.M)


class Instance(BaseModel):
    """What the analysis needs from one SWE-bench Verified instance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instance_id: str
    repo: str
    problem_statement: str
    gold_patch: str
    gold_files: tuple[str, ...]
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    difficulty: str


def patch_files(patch: str) -> tuple[str, ...]:
    return tuple(sorted({match.group(2) for match in _DIFF_FILE_RE.finditer(patch)}))


def _json_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return (value,)
    return tuple(str(x) for x in (value or []))


def load_instances(
    datasets_root: Path, benchmark: str = "swe-bench-verified"
) -> dict[str, Instance]:
    path = datasets_root / "prepared" / benchmark / "instances.jsonl"
    instances: dict[str, Instance] = {}
    # Split on "\n" only: str.splitlines() also breaks on U+2028/U+2029 and the
    # ASCII separators, which occur inside MultiLang problem statements
    # (journal 10-19).
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        gold = str(row.get("patch") or "")
        instances[str(row["instance_id"])] = Instance(
            instance_id=str(row["instance_id"]),
            repo=str(row.get("repo") or ""),
            problem_statement=str(row.get("problem_statement") or ""),
            gold_patch=gold,
            gold_files=patch_files(gold),
            fail_to_pass=_json_list(row.get("FAIL_TO_PASS")),
            pass_to_pass=_json_list(row.get("PASS_TO_PASS")),
            difficulty=str(row.get("difficulty") or ""),
        )
    return instances


class TrajectoryFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rung: str
    seed: int
    instance_id: str
    run_id: str
    profile: str
    # outcome
    exit_status: str
    termination_reason: str
    resolved: bool
    failure_stage: FailureStage
    # counts
    n_steps: int
    model_calls: int
    n_commands: int
    failed_commands: int
    wall_time_s: float
    generated_tokens: int
    # token / reasoning / latency distributions
    completion_median: float
    completion_p90: float
    completion_max: int
    completion_total: int
    reasoning_chars_median: float
    reasoning_chars_max: int
    latency_median_s: float | None
    latency_max_s: float | None
    prompt_tokens_last: int | None
    # actions
    action_counts: dict[str, int]
    action_fraction_by_third: dict[str, list[float]]
    low_content_fraction: float
    repeated_identical_runs: int
    longest_identical_run: int
    thought_loop_steps: int
    # edit / test structure
    first_edit_step: int | None
    first_test_step: int | None
    n_edits: int
    n_tests: int
    n_reverts: int
    edit_test_cycles: int
    any_edit: bool
    test_after_last_edit: bool
    last_test_outcome: str | None
    submit_attempts: int
    submitted: bool
    # gold grounding
    gold_files: list[str]
    patch_files: list[str]
    first_gold_mention_step: int | None
    first_gold_view_step: int | None
    first_gold_edit_step: int | None
    edited_files: list[str]
    edit_confirmed_by_patch: bool
    patch_touches_gold: bool
    patch_gold_recall: float | None
    patch_nongold_files: int
    patch_test_files: int
    f2p_pass_fraction: float | None
    p2p_fail_count: int | None
    difficulty: str
    # runaway
    runaway_tokens: int | None
    runaway_match: str | None
    # constraint summary (filled by the validation log builder)
    violations_by_check: dict[str, int]
    violation_total: int


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def _median(values: Sequence[float]) -> float | None:
    return percentile(values, 0.5)


def _matches_gold(path: str, gold: Sequence[str]) -> bool:
    """Exact repo-relative match, or a parent-qualified basename (tolerates `cd`)."""
    if path in gold:
        return True
    for g in gold:
        parts = g.split("/")
        if len(parts) >= 2 and path.endswith("/".join(parts[-2:])):
            return True
    return False


def _identical_runs(commands: Sequence[str]) -> tuple[int, int]:
    """(number of runs of >=3 identical consecutive commands, longest run)."""
    runs = 0
    longest = 1
    current = 1
    for prev, cur in zip(commands, commands[1:], strict=False):
        if cur and cur == prev:
            current += 1
        else:
            if current >= 3:
                runs += 1
            longest = max(longest, current)
            current = 1
    if current >= 3:
        runs += 1
    longest = max(longest, current)
    return runs, longest


def thought_loops(reasoning_texts: Sequence[str]) -> int:
    count = 0
    for text in reasoning_texts:
        if len(text.split()) >= THOUGHT_LOOP_MIN_TOKENS and (
            ngram_duplication(text, THOUGHT_LOOP_NGRAM) >= THOUGHT_LOOP_DUPLICATION
        ):
            count += 1
    return count


def extract_features(
    steps: Sequence[Step],
    *,
    rung: str,
    seed: int,
    run_id: str,
    profile: str,
    exit_status: str,
    result_row: Mapping[str, Any],
    instance: Instance | None,
    patch_text: str,
    report: Mapping[str, Any] | None,
    failure_stage: FailureStage,
    runaway_tokens: int | None,
    runaway_match: str | None,
    reasoning_texts: Sequence[str] = (),
    violations_by_check: Mapping[str, int] | None = None,
) -> TrajectoryFeatures:
    n = len(steps)
    gold = list(instance.gold_files) if instance else []
    submitted_files = list(patch_files(patch_text))
    completions = [float(s.completion_tokens) for s in steps if s.completion_tokens is not None]
    reasoning = [float(s.reasoning_chars) for s in steps]
    latencies = [s.latency_s for s in steps if s.latency_s is not None and s.latency_s >= 0]
    executed = [s for s in steps if not s.not_executed and s.returncode is not None]

    counts = {a.value: 0 for a in ActionClass}
    for s in steps:
        counts[s.action.value] += 1
    thirds: dict[str, list[float]] = {a.value: [0.0, 0.0, 0.0] for a in ActionClass}
    if n:
        for s in steps:
            bucket = min(2, (3 * (s.index - 1)) // n)
            thirds[s.action.value][bucket] += 1
        for a in thirds:
            for b in range(3):
                size = len([s for s in steps if min(2, (3 * (s.index - 1)) // n) == b])
                thirds[a][b] = thirds[a][b] / size if size else 0.0
    low_content = sum(1 for s in steps if s.action in (ActionClass.NAVIGATE, ActionClass.MISC))

    normalized = [normalize_command(s.command) for s in steps]
    runs, longest = _identical_runs(normalized)

    edits = [s for s in steps if s.action == ActionClass.EDIT]
    tests = [s for s in steps if s.action == ActionClass.TEST]
    reverts = [s for s in steps if s.action == ActionClass.REVERT]
    cycles = 0
    seen_edit = False
    for s in steps:
        if s.action == ActionClass.EDIT:
            seen_edit = True
        elif s.action == ActionClass.TEST and seen_edit:
            cycles += 1
            seen_edit = False
    last_edit = edits[-1].index if edits else None
    verification_after_last_edit = (
        any(s.index > last_edit and s.action in (ActionClass.TEST, ActionClass.RUN) for s in steps)
        if last_edit is not None
        else False
    )
    last_test = next((s for s in reversed(steps) if s.test_outcome is not None), None)

    first_mention = next(
        (
            s.index
            for s in steps
            if any(_matches_gold(p, gold) for p in (*s.paths_read, *s.paths_in_output))
            or any(g in s.command for g in gold)
        ),
        None,
    )
    first_view = next(
        (
            s.index
            for s in steps
            if s.action in (ActionClass.READ, ActionClass.SEARCH)
            and any(_matches_gold(p, gold) for p in s.paths_read)
        ),
        None,
    )
    first_gold_edit = next(
        (s.index for s in edits if any(_matches_gold(p, gold) for p in s.paths_edited)), None
    )
    edited_files = sorted({p for s in edits for p in s.paths_edited})
    non_scratch_patch = [p for p in submitted_files if not is_scratch_path(p)]
    gold_hits = [p for p in non_scratch_patch if _matches_gold(p, gold)]

    return TrajectoryFeatures(
        rung=rung,
        seed=seed,
        instance_id=str(result_row.get("task_id") or (instance.instance_id if instance else "")),
        run_id=run_id,
        profile=profile,
        exit_status=exit_status,
        termination_reason=str(result_row.get("termination_reason") or ""),
        resolved=failure_stage == FailureStage.RESOLVED,
        failure_stage=failure_stage,
        n_steps=n,
        model_calls=int(result_row.get("model_calls") or 0),
        n_commands=len(executed),
        failed_commands=sum(1 for s in executed if s.returncode != 0),
        wall_time_s=float(result_row.get("wall_time_seconds") or 0.0),
        generated_tokens=int(result_row.get("generated_tokens") or 0),
        completion_median=_median(completions) or 0.0,
        completion_p90=percentile(completions, 0.9) or 0.0,
        completion_max=int(max(completions)) if completions else 0,
        completion_total=int(sum(completions)),
        reasoning_chars_median=_median(reasoning) or 0.0,
        reasoning_chars_max=int(max(reasoning)) if reasoning else 0,
        latency_median_s=_median(latencies),
        latency_max_s=max(latencies) if latencies else None,
        prompt_tokens_last=steps[-1].prompt_tokens if steps else None,
        action_counts=counts,
        action_fraction_by_third=thirds,
        low_content_fraction=low_content / n if n else 0.0,
        repeated_identical_runs=runs,
        longest_identical_run=longest,
        thought_loop_steps=thought_loops(reasoning_texts),
        first_edit_step=edits[0].index if edits else None,
        first_test_step=tests[0].index if tests else None,
        n_edits=len(edits),
        n_tests=len(tests),
        n_reverts=len(reverts),
        edit_test_cycles=cycles,
        any_edit=bool(edits),
        test_after_last_edit=verification_after_last_edit,
        last_test_outcome=last_test.test_outcome if last_test else None,
        submit_attempts=sum(1 for s in steps if s.is_submit_attempt),
        submitted=exit_status == "Submitted",
        gold_files=gold,
        patch_files=submitted_files,
        first_gold_mention_step=first_mention,
        first_gold_view_step=first_view,
        first_gold_edit_step=first_gold_edit,
        edited_files=edited_files,
        edit_confirmed_by_patch=bool(set(edited_files) & set(non_scratch_patch)),
        patch_touches_gold=bool(gold_hits),
        patch_gold_recall=(len(gold_hits) / len(gold)) if gold and non_scratch_patch else None,
        patch_nongold_files=len([p for p in non_scratch_patch if p not in gold_hits]),
        patch_test_files=len([p for p in non_scratch_patch if is_test_path(p)]),
        f2p_pass_fraction=f2p_pass_fraction(report),
        p2p_fail_count=p2p_fail_count(report),
        difficulty=instance.difficulty if instance else "",
        runaway_tokens=runaway_tokens,
        runaway_match=runaway_match,
        violations_by_check=dict(violations_by_check or {}),
        violation_total=sum((violations_by_check or {}).values()),
    )


__all__ = [
    "Instance",
    "TrajectoryFeatures",
    "extract_features",
    "load_instances",
    "patch_files",
    "percentile",
    "thought_loops",
]
