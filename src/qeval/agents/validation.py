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

import resource
import subprocess
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.agents.base import AgentTask
from qeval.agents.sandbox import restore_paths
from qeval.external.base import ExternalToolUnavailable

VALIDATOR_INFRA_DIR = Path("infra/task_validator")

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
) -> ValidatorOutcome:
    """Execute ``task.validator_command`` in the sandbox and score the result.

    Must be called before the sandbox is cleaned up — the workspace the agent
    edited *is* the artifact being scored.
    """
    import os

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
