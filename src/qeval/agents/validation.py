"""Scoring for agent tasks: run a task's validator in its sandbox and turn the
result into ``passed`` / ``validator_score``.

Deliberately harness-agnostic and owned by the CLI rather than by any adapter.
A harness's job is to launch an agent and observe what it did; deciding whether
the task was *solved* is a separate question with one answer for every harness.
That split is also what lets mini-SWE-agent be scored at all: it reports no
notion of success, only that its process exited.

Until this existed, ``agent run`` produced trajectories and no metric —
``validator_score=None``, ``passed=None`` — so a six-rung ladder would have
yielded artifacts nothing could compare (notes/journal/2026-08-15.md).
"""

from __future__ import annotations

import json
import resource
import subprocess
import time
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.agents.base import ARTIFACTS_DIRNAME, AgentTask
from qeval.agents.sandbox import restore_paths
from qeval.external.base import ExternalToolUnavailable

VALIDATOR_INFRA_DIR = Path("infra/task_validator")
SWEBENCH_INFRA_DIR = Path("infra/swe_bench")

# The model name recorded in SWE-bench predictions. Constant on purpose: the
# harness derives log paths and the report filename from it, and the *qeval*
# run directory already carries the real model identity — encoding it here too
# would just make the report filename vary per rung.
_SWEBENCH_PREDICTION_MODEL = "qeval-agent"

# Wall-clock grace the outer subprocess allows beyond the harness's own
# per-instance test timeout (container start, patch application, log parsing).
_SWEBENCH_OUTER_GRACE_SECONDS = 600.0

# Roomier than scoring/code_execution.py's 5s/2GiB pair: that one runs a single
# candidate function, this one starts pytest, which imports a whole test suite
# before it does any work. Still bounded — a validator that hangs must not hold
# a GPU-backed ladder cell open.
_VALIDATOR_CPU_SECONDS = 60
_VALIDATOR_MEMORY_BYTES = 2 * 1024 * 1024 * 1024

# Pin thread pools to one thread each, matching the single-shot code sandbox.
# Unlike that sandbox the environment is otherwise inherited rather than
# emptied: `uv run` needs HOME and its cache directory to resolve the pinned
# environment at all.
_VALIDATOR_ENV_OVERRIDES = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}

# pytest's documented exit codes. 0/1 are ordinary outcomes; 2-5 mean the run
# never really happened (interrupted, internal error, bad usage, nothing
# collected). Those score 0 like a failure but are flagged, because a task
# whose tests do not exist is a broken fixture, not a model that failed.
_PYTEST_ANOMALOUS_EXITS = {2, 3, 4, 5}


class ValidatorOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    executed: bool
    exit_code: int | None = None
    passed: bool | None = None
    validator_score: float | None = None
    timed_out: bool = False
    duration_seconds: float = 0.0
    stdout: str = ""
    stderr: str = ""
    detail: str = ""
    restored_paths: list[str] = []


def _limit_resources() -> None:  # pragma: no cover - runs in the child process
    resource.setrlimit(resource.RLIMIT_CPU, (_VALIDATOR_CPU_SECONDS, _VALIDATOR_CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (_VALIDATOR_MEMORY_BYTES, _VALIDATOR_MEMORY_BYTES))


def validator_launch_command(
    command: list[str], infra_dir: Path = VALIDATOR_INFRA_DIR
) -> list[str]:
    """Wrap a task's validator command so it runs in the pinned validator env.

    Tasks write plain commands (``["python", "-m", "pytest", "-q", "tests"]``);
    `uv run` resolves ``python`` to this environment's interpreter, so a task
    never names an interpreter path and never picks up the system one.
    """
    return ["uv", "run", "--project", str(infra_dir.resolve()), "--", *command]


def run_task_validator(
    task: AgentTask,
    sandbox_root: Path,
    *,
    infra_dir: Path = VALIDATOR_INFRA_DIR,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    termination_reason: str | None = None,
) -> ValidatorOutcome:
    """Execute ``task.validator_command`` in the sandbox and score the result.

    Must be called before the sandbox is cleaned up — the workspace the agent
    edited *is* the artifact being scored. Tasks whose ``metadata.validator``
    is ``"swe-bench"`` are scored by the official SWE-bench harness instead of
    a local command; ``termination_reason`` lets that path tell "the agent ran
    and submitted nothing" (a failure) apart from "the harness never ran"
    (unscored).
    """
    import os

    if task.metadata.get("validator") == "swe-bench":
        return run_swebench_validator(
            task,
            sandbox_root,
            repo_root=repo_root,
            env=env,
            termination_reason=termination_reason,
        )
    if task.metadata.get("validator") in ("swe-bench-live", "swe-rebench"):
        # The post-release cells (2026-10-18): same decision tree, different
        # official harness. Imported lazily — that module imports this one.
        from qeval.agents.swe_live_validators import (
            run_swebench_live_validator,
            run_swerebench_validator,
        )

        runner = (
            run_swebench_live_validator
            if task.metadata["validator"] == "swe-bench-live"
            else run_swerebench_validator
        )
        return runner(
            task,
            sandbox_root,
            repo_root=repo_root,
            env=env,
            termination_reason=termination_reason,
        )
    if task.metadata.get("validator") == "harbor":
        # Harbor runs the task's own verifier inside `harbor run`; the adapter
        # has already written the verdict into the artifacts directory. Pure
        # data module, not the harness (validation never imports harnesses).
        return run_harbor_validator(sandbox_root, termination_reason=termination_reason)
    if task.validator_command is None:
        return ValidatorOutcome(
            executed=False,
            detail="task has no validator_command; run is unscored, not failed",
        )
    if not (infra_dir / ".venv").exists():
        # Fail the whole run rather than score every task zero. A missing
        # scoring environment that quietly produced zeros is exactly the
        # failure shape this project has hit four times.
        raise ExternalToolUnavailable(
            f"validator environment not synced at {infra_dir}/.venv. Run "
            f"`cd {infra_dir} && uv sync --locked` first."
        )

    restored: list[str] = []
    if task.validator_protected_paths:
        if task.workspace_dir is None:
            raise ValueError(
                f"task {task.id!r} sets validator_protected_paths but no workspace_dir; "
                "there is nothing to restore the protected paths from"
            )
        workspace = (repo_root or Path.cwd()) / task.workspace_dir
        restored = restore_paths(workspace, sandbox_root, task.validator_protected_paths)

    command = validator_launch_command(task.validator_command, infra_dir)
    child_env = {**(env if env is not None else os.environ), **_VALIDATOR_ENV_OVERRIDES}
    start = time.perf_counter()
    try:
        proc = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            text=True,
            timeout=task.validator_timeout_seconds,
            cwd=str(sandbox_root),
            env=child_env,
            preexec_fn=_limit_resources,  # noqa: PLW1509
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return ValidatorOutcome(
            executed=True,
            exit_code=None,
            passed=False,
            validator_score=0.0,
            timed_out=True,
            duration_seconds=time.perf_counter() - start,
            stdout=_as_text(exc.stdout),
            stderr=_as_text(exc.stderr),
            detail=f"validator timed out after {task.validator_timeout_seconds}s",
            restored_paths=restored,
        )

    duration = time.perf_counter() - start
    detail = ""
    if proc.returncode in _PYTEST_ANOMALOUS_EXITS:
        detail = (
            f"validator anomaly: exit {proc.returncode} (tests did not run to completion — "
            "usage error, collection error, or no tests collected)"
        )
    return ValidatorOutcome(
        executed=True,
        exit_code=proc.returncode,
        passed=proc.returncode == 0,
        validator_score=1.0 if proc.returncode == 0 else 0.0,
        duration_seconds=duration,
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
        detail=detail,
        restored_paths=restored,
    )


def swebench_eval_command(
    *,
    instances_path: Path,
    instance_id: str,
    predictions_filename: str,
    test_timeout_seconds: int,
    infra_dir: Path = SWEBENCH_INFRA_DIR,
    eval_run_id: str = "qeval",
) -> list[str]:
    """The exact official-harness invocation, returned before it is executed
    (same contract as ExternalRunner.official_command).

    ``--namespace swebench`` runs against the prebuilt per-instance images —
    the same images the agent worked in — rather than rebuilding environments
    locally. ``--cache_level instance`` stops the harness's post-run cleanup
    from deleting those images between tasks; they were pulled and digest-
    pinned explicitly and must survive the whole ladder.

    ``eval_run_id`` must be unique per concurrent evaluation of the same
    instance: the harness names its eval container ``<instance>.<run_id>``,
    so two rungs running in parallel with the same id collide and the
    latecomer's evaluation errors out — exactly what unscored 8 cells across
    the first ladder60 board (journal 08-18).
    """
    return [
        "uv",
        "run",
        "--project",
        str(infra_dir.resolve()),
        "--",
        "python",
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        str(instances_path.resolve()),
        "--split",
        "test",
        "--instance_ids",
        instance_id,
        "--predictions_path",
        predictions_filename,
        "--run_id",
        eval_run_id,
        "--max_workers",
        "1",
        "--namespace",
        "swebench",
        "--cache_level",
        "instance",
        "--timeout",
        str(test_timeout_seconds),
    ]


def run_swebench_validator(
    task: AgentTask,
    sandbox_root: Path,
    *,
    infra_dir: Path = SWEBENCH_INFRA_DIR,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    termination_reason: str | None = None,
) -> ValidatorOutcome:
    """Score a SWE-bench task by running the official evaluation harness on the
    patch the agent submitted.

    The patch is read from the sandbox's artifacts directory (the adapter wrote
    ``model_patch.diff`` from the trajectory's submission). Everything the
    harness produces — predictions, per-instance logs, the report — is written
    under that same artifacts directory, so it is archived into the run
    directory with the trajectory.

    Outcome semantics, in the order they are decided:
    - scoring environment or instance data missing → raise (fail the run, not
      score zeros — the four-times-hit failure shape);
    - harness_error termination and no patch → unscored (the agent never really
      ran; a zero here would read as a model failure);
    - agent ran but submitted no patch → failed, score 0 (SWE-bench's own
      semantics: an empty prediction is unresolved);
    - otherwise the official report decides: resolved → 1.0, unresolved → 0.0,
      and an instance the harness itself errored on → unscored with detail.
    """
    import os

    if not (infra_dir / ".venv").exists():
        raise ExternalToolUnavailable(
            f"SWE-bench evaluation environment not synced at {infra_dir}/.venv. Run "
            f"`cd {infra_dir} && uv sync --locked` first."
        )
    instances_rel = str(task.metadata.get("instances_path") or "")
    if not instances_rel:
        raise ValueError(f"task {task.id!r} uses the swe-bench validator but no instances_path")
    instances_path = (repo_root or Path.cwd()) / instances_rel
    if not instances_path.exists():
        raise ExternalToolUnavailable(
            f"SWE-bench instance data not found at {instances_path}. Run "
            "`scripts/prepare_swe_bench_lite.py fetch` first."
        )

    patch_path = sandbox_root / ARTIFACTS_DIRNAME / "model_patch.diff"
    patch = patch_path.read_text() if patch_path.exists() else ""
    if not patch.strip():
        if termination_reason == "harness_error":
            return ValidatorOutcome(
                executed=False,
                detail=(
                    "harness_error and no submitted patch — the agent never really ran, "
                    "so this task is unscored rather than failed"
                ),
            )
        return ValidatorOutcome(
            executed=True,
            exit_code=None,
            passed=False,
            validator_score=0.0,
            detail="agent submitted no patch; unresolved by SWE-bench semantics",
        )

    eval_dir = sandbox_root / ARTIFACTS_DIRNAME / "swebench_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    predictions_filename = "preds.jsonl"
    (eval_dir / predictions_filename).write_text(
        json.dumps(
            {
                "instance_id": task.id,
                "model_name_or_path": _SWEBENCH_PREDICTION_MODEL,
                "model_patch": patch,
            }
        )
        + "\n"
    )

    # Unique per invocation: concurrent rungs evaluating the same instance
    # under one shared id collide on the harness's container name.
    eval_run_id = f"qeval-{uuid.uuid4().hex[:8]}"
    command = swebench_eval_command(
        instances_path=instances_path,
        instance_id=task.id,
        predictions_filename=predictions_filename,
        test_timeout_seconds=int(task.validator_timeout_seconds),
        infra_dir=infra_dir,
        eval_run_id=eval_run_id,
    )
    child_env = {**(env if env is not None else os.environ), **_VALIDATOR_ENV_OVERRIDES}
    start = time.perf_counter()
    try:
        # No RLIMIT preexec here, unlike the local pytest validator: this
        # process orchestrates docker, and a 60s CPU / 2GiB address-space cap
        # would kill legitimate evaluations. The container bounds the tests;
        # the timeout bounds the orchestration.
        proc = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            text=True,
            timeout=task.validator_timeout_seconds + _SWEBENCH_OUTER_GRACE_SECONDS,
            cwd=str(eval_dir),
            env=child_env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return ValidatorOutcome(
            executed=True,
            exit_code=None,
            passed=False,
            validator_score=0.0,
            timed_out=True,
            duration_seconds=time.perf_counter() - start,
            stdout=_as_text(exc.stdout),
            stderr=_as_text(exc.stderr),
            detail=(
                "SWE-bench evaluation timed out after "
                f"{task.validator_timeout_seconds + _SWEBENCH_OUTER_GRACE_SECONDS:.0f}s"
            ),
        )
    duration = time.perf_counter() - start

    report_path = eval_dir / f"{_SWEBENCH_PREDICTION_MODEL}.{eval_run_id}.json"
    if proc.returncode != 0 or not report_path.exists():
        return ValidatorOutcome(
            executed=False,
            exit_code=proc.returncode,
            duration_seconds=duration,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            detail=(
                f"SWE-bench harness exited {proc.returncode} "
                f"{'without writing a report' if not report_path.exists() else ''}"
                "— evaluation infrastructure failure, task unscored"
            ),
        )
    report = json.loads(report_path.read_text())
    resolved = task.id in set(report.get("resolved_ids") or [])
    unresolved = task.id in set(report.get("unresolved_ids") or [])
    errored = task.id in set(report.get("error_ids") or [])
    if errored or not (resolved or unresolved):
        return ValidatorOutcome(
            executed=False,
            exit_code=proc.returncode,
            duration_seconds=duration,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            detail=(
                f"SWE-bench harness reported instance {task.id} as errored/unevaluated "
                "— unscored, not failed"
            ),
        )
    return ValidatorOutcome(
        executed=True,
        exit_code=proc.returncode,
        passed=resolved,
        validator_score=1.0 if resolved else 0.0,
        duration_seconds=duration,
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
        detail="scored by the official SWE-bench evaluation harness",
    )


def run_harbor_validator(
    sandbox_root: Path, *, termination_reason: str | None = None
) -> ValidatorOutcome:
    """Apply the verdict ``qeval.agents.harbor`` wrote for a Harbor task.

    Harbor already ran the task's verifier; ``harbor_verdict.json`` holds the
    reward and the fail-closed decision (``qeval.agents.harbor_results``).
    No verdict file at all means the adapter never got as far as reading a
    trial — unscored, with the termination reason as the only explanation.
    """
    from qeval.agents.harbor_results import HARBOR_VERDICT_FILENAME, read_verdict

    verdict = read_verdict(sandbox_root / ARTIFACTS_DIRNAME)
    if verdict is None:
        return ValidatorOutcome(
            executed=False,
            detail=(
                f"no {HARBOR_VERDICT_FILENAME} in the artifacts directory "
                f"(termination {termination_reason}); unscored, not failed"
            ),
        )
    if not verdict.scored:
        return ValidatorOutcome(executed=False, detail=verdict.detail)
    return ValidatorOutcome(
        executed=True,
        exit_code=None,
        passed=verdict.passed,
        validator_score=verdict.validator_score,
        detail=verdict.detail,
    )


def _as_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode(errors="replace")
    return str(raw)


def format_validator_log(task_id: str, outcome: ValidatorOutcome) -> str:
    """The per-task validator log written into the run directory.

    Kept out of the frozen result model on purpose: full pytest output belongs
    in a file next to the trajectory, not in every row of agent_results.jsonl.
    """
    return (
        f"# task: {task_id}\n"
        f"# executed: {outcome.executed}\n"
        f"# exit_code: {outcome.exit_code}\n"
        f"# passed: {outcome.passed}\n"
        f"# timed_out: {outcome.timed_out}\n"
        f"# duration_seconds: {outcome.duration_seconds:.3f}\n"
        f"# restored_paths: {', '.join(outcome.restored_paths) or 'none'}\n"
        f"# detail: {outcome.detail or 'none'}\n"
        f"\n## stdout\n{outcome.stdout}\n\n## stderr\n{outcome.stderr}\n"
    )


def summarize_agent_results(results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count agent outcomes for summary.json.

    Outcome (``passed``) and termination (``termination_reason``) are reported
    as independent axes. That is deliberate and is what the agent ladder needs:
    "IQ2_M failed because it ran out of budget" and "IQ2_M failed because it
    reasoned wrongly" are different findings, and the LiveCodeBench result
    predicts the first — so the counts must be able to tell them apart.

    ``passed is None`` counts as *unscored*, never as failed. The old summary
    used truthiness, so an unscored mini-SWE task that actually solved its task
    was reported as a failure and exited 1.
    """
    rows = list(results)
    return {
        "tasks_requested": len(rows),
        "tasks_passed": sum(1 for r in rows if r.get("passed") is True),
        "tasks_failed": sum(1 for r in rows if r.get("passed") is False),
        "tasks_unscored": sum(1 for r in rows if r.get("passed") is None),
        "tasks_budget_exhausted": sum(
            1 for r in rows if r.get("termination_reason") == "budget_exhausted"
        ),
        "tasks_harness_error": sum(
            1 for r in rows if r.get("termination_reason") == "harness_error"
        ),
    }
