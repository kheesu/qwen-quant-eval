"""Where each task's attempt ended: the deterministic failure funnel, and the
runaway-generation matcher that reads the engine log.

The funnel (journal 10-14 §1, 10-12 §3) separates outcomes that different
limits produce — a wall cut inside one runaway model call, a wall cut between
steps, the 75-step limit, a submitted-but-empty patch, a patch that did not
apply, failing FAIL_TO_PASS tests, a PASS_TO_PASS regression — from a resolved
task. Those are the strata every later per-step statistic is reported within.

Runaway matching: llama-server runs with ``--parallel 1`` and the harness with
``concurrency: 1``, so ``engine_stderr.log`` is a strictly sequential request
stream. Each completed request prints ``eval time = … / N tokens`` where N is
exactly the trajectory's ``timings.predicted_n``; a request the adapter's
backstop killed prints ``cancel task`` after its last ``n_decoded`` progress
line. The log has no epoch, so matching is by sequence accounting: walk the
expected calls (every assistant message of every task, in ``agent_results``
order, plus one placeholder per backstop-killed task) against the engine
stream with a bounded skip for requests mini discarded (``model_calls`` runs
one or two above the recorded messages on some tasks).
"""

from __future__ import annotations

import glob
import json
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.final_board import STEP_LIMIT


class FailureStage(StrEnum):
    WALL_CUT_RUNAWAY = "wall_cut_runaway"
    WALL_CUT_PACE = "wall_cut_pace"
    STEP_CUT = "step_cut"
    SUBMITTED_EMPTY = "submitted_empty"
    PATCH_APPLY_FAILED = "patch_apply_failed"
    F2P_FAIL = "f2p_fail"
    P2P_REGRESSION = "p2p_regression"
    RESOLVED = "resolved"
    EVAL_MISSING = "eval_missing"


FAILURE_STAGES: tuple[FailureStage, ...] = tuple(FailureStage)
CUT_STAGES = frozenset(
    {FailureStage.WALL_CUT_RUNAWAY, FailureStage.WALL_CUT_PACE, FailureStage.STEP_CUT}
)
SUBMITTED_FAILED_STAGES = frozenset(
    {
        FailureStage.SUBMITTED_EMPTY,
        FailureStage.PATCH_APPLY_FAILED,
        FailureStage.F2P_FAIL,
        FailureStage.P2P_REGRESSION,
    }
)

# A killed call is a *runaway* above this many decoded tokens. Observed
# runaways on the board are 25k–104k tokens; the few calls killed early were
# 840–2,690 tokens (a pace cut that happened to land mid-call); no completed
# step on any rung exceeds ~8k. Recorded in provenance.json.
RUNAWAY_MIN_TOKENS = 8192
# Requests mini discarded (parse retries, a preflight completion) that may sit
# between two expected calls before alignment is declared lost for the task.
MAX_SKIP_PER_CALL = 4
# When a task loses alignment, the next task's first call may search further.
MAX_RESYNC_WINDOW = 400


class EngineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    engine_task_id: int
    predicted_n: int | None
    last_n_decoded: int | None
    cancelled: bool


class RunawayMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    engine_task_id: int | None
    n_decoded_last: int | None
    method: str  # "sequence" | "unmatched"


class MatchAccounting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    n_engine_requests: int
    n_cancelled_engine: int
    n_backstop_tasks: int
    n_expected_calls: int
    n_matched_calls: int
    n_skipped_requests: int
    unmatched_tasks: list[str]


_LAUNCH_RE = re.compile(r"launch_slot_: id\s+\d+ \| task (\d+) \|")
_DECODED_RE = re.compile(r"print_timing: id\s+\d+ \| task (\d+) \| n_decoded =\s+(\d+)")
_EVAL_RE = re.compile(
    r"print_timing: id\s+\d+ \| task (\d+) \|\s+eval time =\s+[\d.]+ ms /\s+(\d+) tokens"
)
_CANCEL_RE = re.compile(r"cancel task, id_task = (\d+)")


def parse_engine_requests(text: str) -> list[EngineRequest]:
    """The sequential request stream of one llama-server log."""
    order: list[int] = []
    predicted: dict[int, int] = {}
    decoded: dict[int, int] = {}
    cancelled: set[int] = set()
    for line in text.splitlines():
        if "prompt eval time" in line:
            continue
        match = _LAUNCH_RE.search(line)
        if match:
            task = int(match.group(1))
            if task not in predicted and task not in decoded and task not in order:
                order.append(task)
            continue
        match = _DECODED_RE.search(line)
        if match:
            decoded[int(match.group(1))] = int(match.group(2))
            continue
        match = _EVAL_RE.search(line)
        if match:
            predicted[int(match.group(1))] = int(match.group(2))
            continue
        match = _CANCEL_RE.search(line)
        if match:
            cancelled.add(int(match.group(1)))
    return [
        EngineRequest(
            engine_task_id=task,
            predicted_n=predicted.get(task),
            last_n_decoded=decoded.get(task),
            cancelled=task in cancelled,
        )
        for task in order
    ]


class ExpectedCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    step: int  # 1-based; the placeholder is n_steps + 1
    predicted_n: int | None  # None = the killed call placeholder


def expected_calls(
    task_order: Sequence[str],
    predicted_by_task: Mapping[str, Sequence[int]],
    backstop_tasks: set[str],
) -> list[ExpectedCall]:
    calls: list[ExpectedCall] = []
    for task_id in task_order:
        tokens = predicted_by_task.get(task_id, ())
        for step, n in enumerate(tokens, start=1):
            calls.append(ExpectedCall(task_id=task_id, step=step, predicted_n=int(n)))
        if task_id in backstop_tasks:
            calls.append(ExpectedCall(task_id=task_id, step=len(tokens) + 1, predicted_n=None))
    return calls


def match_runaways(
    requests: Sequence[EngineRequest],
    calls: Sequence[ExpectedCall],
    backstop_tasks: set[str],
) -> tuple[dict[str, RunawayMatch], MatchAccounting]:
    """Align expected calls to the engine stream; return the killed call per backstop task."""
    matches: dict[str, RunawayMatch] = {}
    unmatched: set[str] = set()
    pointer = 0
    skipped = 0
    matched = 0
    previous_task: str | None = None
    lost = False
    for call in calls:
        if call.task_id in unmatched:
            continue
        first_of_task = call.task_id != previous_task
        previous_task = call.task_id
        window = MAX_RESYNC_WINDOW if (lost and first_of_task) else MAX_SKIP_PER_CALL
        found = None
        for k in range(pointer, min(len(requests), pointer + window + 1)):
            request = requests[k]
            if call.predicted_n is None:
                if request.cancelled:
                    found = k
                    break
            elif not request.cancelled and request.predicted_n == call.predicted_n:
                found = k
                break
        if found is None:
            unmatched.add(call.task_id)
            lost = True
            continue
        skipped += found - pointer
        pointer = found + 1
        matched += 1
        lost = False
        if call.predicted_n is None:
            request = requests[found]
            matches[call.task_id] = RunawayMatch(
                task_id=call.task_id,
                engine_task_id=request.engine_task_id,
                n_decoded_last=request.last_n_decoded,
                method="sequence",
            )
    for task_id in sorted(backstop_tasks):
        if task_id not in matches:
            matches[task_id] = RunawayMatch(
                task_id=task_id, engine_task_id=None, n_decoded_last=None, method="unmatched"
            )
    accounting = MatchAccounting(
        n_engine_requests=len(requests),
        n_cancelled_engine=sum(r.cancelled for r in requests),
        n_backstop_tasks=len(backstop_tasks),
        n_expected_calls=len(calls),
        n_matched_calls=matched,
        n_skipped_requests=skipped,
        unmatched_tasks=sorted(unmatched),
    )
    return matches, accounting


# --------------------------------------------------------------------------- #
# Official report and the funnel
# --------------------------------------------------------------------------- #


def load_report(run_dir: Path, task_id: str) -> dict[str, Any] | None:
    """The official SWE-bench report.json entry for one task, if it was evaluated."""
    pattern = str(
        run_dir
        / f"harness_artifacts_{task_id}"
        / "swebench_eval"
        / "logs"
        / "run_evaluation"
        / "*"
        / "*"
        / task_id
        / "report.json"
    )
    paths = sorted(glob.glob(pattern))
    if not paths:
        return load_live_report(run_dir, task_id)
    loaded = json.loads(Path(paths[-1]).read_text())
    entry = loaded.get(task_id) if isinstance(loaded, dict) else None
    return entry if isinstance(entry, dict) else None


def load_live_report(run_dir: Path, task_id: str) -> dict[str, Any] | None:
    """A SWE-bench-Live evaluation, normalised to the SWE-bench report shape.

    Live writes ``logs/<id>/report.json`` with top-level FAIL_TO_PASS /
    PASS_TO_PASS and ``logs/results.json`` with success/failure/error ids. A
    patch that does not apply lands in ``error_ids`` with no report; scored
    tasks (success or failure) had their patch applied.
    """
    logs = run_dir / f"harness_artifacts_{task_id}" / "swebench_live_eval" / "logs"
    results_path = logs / "results.json"
    if not results_path.exists():
        return None
    results = json.loads(results_path.read_text())
    scored = set(results.get("success_ids") or []) | set(results.get("failure_ids") or [])
    report_path = logs / task_id / "report.json"
    if task_id in scored and report_path.exists():
        report = json.loads(report_path.read_text())
        return {
            "resolved": bool(report.get("resolved")),
            "patch_successfully_applied": True,
            "tests_status": {
                key: report.get(key) or {"success": [], "failure": []}
                for key in ("FAIL_TO_PASS", "PASS_TO_PASS")
            },
            "source": "swe-bench-live",
        }
    if task_id in set(results.get("error_ids") or []):
        return {
            "resolved": False,
            "patch_successfully_applied": False,
            "tests_status": {},
            "source": "swe-bench-live",
        }
    return None


def load_patch(run_dir: Path, task_id: str, *, fallback: str = "") -> str:
    path = run_dir / f"harness_artifacts_{task_id}" / "model_patch.diff"
    if path.exists():
        return path.read_text()
    return fallback


def _tests(report: Mapping[str, Any], key: str, which: str) -> list[str]:
    status = report.get("tests_status") or {}
    block = status.get(key) or {}
    return [str(x) for x in (block.get(which) or [])]


def classify_failure_stage(
    *,
    exit_status: str,
    termination_reason: str,
    model_calls: int,
    patch_text: str,
    report: Mapping[str, Any] | None,
    runaway_tokens: int | None,
    runaway_matched: bool,
) -> FailureStage:
    if report is not None and bool(report.get("resolved")):
        return FailureStage.RESOLVED
    if termination_reason == "budget_exhausted":
        if exit_status == "LimitsExceeded":
            return FailureStage.STEP_CUT
        if exit_status == "TimeExceeded":
            return FailureStage.WALL_CUT_PACE
        if exit_status == "":
            if runaway_tokens is not None and runaway_tokens >= RUNAWAY_MIN_TOKENS:
                return FailureStage.WALL_CUT_RUNAWAY
            return FailureStage.WALL_CUT_PACE
        return FailureStage.STEP_CUT if model_calls >= STEP_LIMIT else FailureStage.WALL_CUT_PACE
    if not patch_text.strip():
        return FailureStage.SUBMITTED_EMPTY
    if report is None:
        return FailureStage.EVAL_MISSING
    if not bool(report.get("patch_successfully_applied")):
        return FailureStage.PATCH_APPLY_FAILED
    if _tests(report, "FAIL_TO_PASS", "failure"):
        return FailureStage.F2P_FAIL
    if _tests(report, "PASS_TO_PASS", "failure"):
        return FailureStage.P2P_REGRESSION
    return FailureStage.F2P_FAIL


def f2p_pass_fraction(report: Mapping[str, Any] | None) -> float | None:
    if report is None:
        return None
    passed = len(_tests(report, "FAIL_TO_PASS", "success"))
    failed = len(_tests(report, "FAIL_TO_PASS", "failure"))
    return passed / (passed + failed) if passed + failed else None


def p2p_fail_count(report: Mapping[str, Any] | None) -> int | None:
    return None if report is None else len(_tests(report, "PASS_TO_PASS", "failure"))


__all__ = [
    "CUT_STAGES",
    "FAILURE_STAGES",
    "MAX_SKIP_PER_CALL",
    "RUNAWAY_MIN_TOKENS",
    "SUBMITTED_FAILED_STAGES",
    "EngineRequest",
    "ExpectedCall",
    "FailureStage",
    "MatchAccounting",
    "RunawayMatch",
    "classify_failure_stage",
    "expected_calls",
    "f2p_pass_fraction",
    "load_patch",
    "load_report",
    "match_runaways",
    "p2p_fail_count",
    "parse_engine_requests",
]
