"""Official-harness scoring for the two post-release cells:

- ``swe-bench-live``: microsoft/SWE-bench-Live's ``evaluation.evaluation``
  script (vendored at ``.vendor/swe-bench-live``, env ``infra/swe_bench_live``).
  A fork of the SWE-bench protocol that takes per-instance ``rebuild_cmds`` /
  ``test_cmds`` / ``print_cmds`` / ``log_parser`` from the dataset row instead
  of a repo→version constants table, which is what makes eight languages
  scorable from one script.
- ``swe-rebench``: Nebius's SWE-bench fork (``.vendor/swe-rebench-fork``, env
  ``infra/swe_rebench``), the ordinary ``swebench.harness.run_evaluation`` CLI
  with install/test constants sourced from each row's ``install_config``.

Both follow ``qeval.agents.validation.run_swebench_validator`` to the letter
on the decisions that matter (AGENTS.md: unscored ≠ 0):

- scoring environment, vendored checkout or instance data missing → raise, so
  the run fails instead of scoring a rung of zeros;
- ``harness_error`` termination with no patch → unscored;
- the agent ran and submitted nothing → failed, score 0 (SWE-bench semantics);
- otherwise the official report decides; an instance the harness errored on
  or never finished → unscored with the output kept.

One deliberate difference from the Verified path: the harness is given a
ONE-ROW dataset file written next to the predictions, in which the image
column (``docker_image`` for Live, ``image_name`` for SWE-rebench) is replaced
by the task's digest-pinned image. Both harnesses otherwise resolve the
floating ``:latest`` tag themselves (and pull it if absent), which would score
the agent's work in a container that may differ from the one it worked in.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from qeval.agents.base import ARTIFACTS_DIRNAME, AgentTask
from qeval.agents.validation import ValidatorOutcome, _as_text
from qeval.external.base import ExternalToolUnavailable

SWEBENCH_LIVE_INFRA_DIR = Path("infra/swe_bench_live")
SWEBENCH_LIVE_VENDOR_DIR = Path(".vendor/swe-bench-live")
SWEREBENCH_INFRA_DIR = Path("infra/swe_rebench")
SWEREBENCH_VENDOR_DIR = Path(".vendor/swe-rebench-fork")

# Same constants as the Verified validator, restated rather than imported so a
# future change there is a deliberate change here too.
_PREDICTION_MODEL = "qeval-agent"
_OUTER_GRACE_SECONDS = 600.0
_ENV_OVERRIDES = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


# --------------------------------------------------------------------------- #
# shared pieces
# --------------------------------------------------------------------------- #
def _require_env(infra_dir: Path, label: str) -> None:
    if not (infra_dir / ".venv").exists():
        raise ExternalToolUnavailable(
            f"{label} evaluation environment not synced at {infra_dir}/.venv. Run "
            f"`cd {infra_dir} && uv sync --locked` first."
        )


def _load_instance_row(task: AgentTask, repo_root: Path | None, fetch_hint: str) -> dict[str, Any]:
    instances_rel = str(task.metadata.get("instances_path") or "")
    if not instances_rel:
        raise ValueError(
            f"task {task.id!r} uses validator {task.metadata.get('validator')!r} "
            "but no instances_path"
        )
    instances_path = (repo_root or Path.cwd()) / instances_rel
    if not instances_path.exists():
        raise ExternalToolUnavailable(
            f"instance data not found at {instances_path}. Run `{fetch_hint}` first."
        )
    with instances_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("instance_id") == task.id:
                return dict(row)
    raise ExternalToolUnavailable(
        f"instance {task.id!r} not present in {instances_path}; the task file and the "
        "instance data were prepared from different revisions"
    )


def _submitted_patch(
    sandbox_root: Path, termination_reason: str | None
) -> tuple[str, ValidatorOutcome | None]:
    patch_path = sandbox_root / ARTIFACTS_DIRNAME / "model_patch.diff"
    patch = patch_path.read_text() if patch_path.exists() else ""
    if patch.strip():
        return patch, None
    if termination_reason == "harness_error":
        return "", ValidatorOutcome(
            executed=False,
            detail=(
                "harness_error and no submitted patch — the agent never really ran, "
                "so this task is unscored rather than failed"
            ),
        )
    return "", ValidatorOutcome(
        executed=True,
        exit_code=None,
        passed=False,
        validator_score=0.0,
        detail="agent submitted no patch; unresolved by SWE-bench semantics",
    )


def _run(
    command: list[str], *, cwd: Path, env: Mapping[str, str] | None, timeout: float, label: str
) -> tuple[subprocess.CompletedProcess[str] | None, ValidatorOutcome | None, float]:
    child_env = {**(env if env is not None else os.environ), **_ENV_OVERRIDES}
    start = time.perf_counter()
    try:
        # No RLIMIT preexec (as for the Verified validator): this process
        # orchestrates docker; the container bounds the tests, the timeout
        # bounds the orchestration.
        proc = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd),
            env=child_env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.perf_counter() - start
        return (
            None,
            ValidatorOutcome(
                executed=True,
                exit_code=None,
                passed=False,
                validator_score=0.0,
                timed_out=True,
                duration_seconds=duration,
                stdout=_as_text(exc.stdout),
                stderr=_as_text(exc.stderr),
                detail=f"{label} evaluation timed out after {timeout:.0f}s",
            ),
            duration,
        )
    return proc, None, time.perf_counter() - start


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


# --------------------------------------------------------------------------- #
# SWE-bench-Live (MultiLang)
# --------------------------------------------------------------------------- #
def swebench_live_eval_command(
    *,
    instance_path: Path,
    predictions_path: Path,
    instance_id: str,
    output_dir: Path,
    infra_dir: Path = SWEBENCH_LIVE_INFRA_DIR,
) -> list[str]:
    """The exact upstream invocation (evaluation/README.md in the vendored
    checkout), returned before it is executed. Must run with cwd set to the
    vendored checkout: ``evaluation.evaluation`` is a top-level package there
    and it inserts ``<cwd>/launch`` (the RepoLaunch submodule) on sys.path.

    All paths are absolute for that reason. ``--workers 1`` because one task
    is scored at a time; ``--overwrite 1`` so a retried task never reads a
    stale report; ``--platform linux`` (the Windows split is out of scope).
    """
    return [
        "uv",
        "run",
        "--project",
        str(infra_dir.resolve()),
        "--",
        "python",
        "-m",
        "evaluation.evaluation",
        "--dataset",
        str(instance_path.resolve()),
        "--patch_dir",
        str(predictions_path.resolve()),
        "--platform",
        "linux",
        "--workers",
        "1",
        "--output_dir",
        str(output_dir.resolve()),
        "--overwrite",
        "1",
        "--instance_ids",
        instance_id,
    ]


def swebench_live_checkout_problem(vendor_dir: Path = SWEBENCH_LIVE_VENDOR_DIR) -> str:
    """Empty when the vendored SWE-bench-Live checkout is usable, else why not.
    The evaluation script lives in the repo root and imports the RepoLaunch
    *submodule* — a plain clone without `git submodule update --init launch`
    imports nothing and fails on every task."""
    if not (vendor_dir / ".git").exists():
        return (
            f"SWE-bench-Live not vendored at {vendor_dir}. Run "
            "`scripts/evaluations/prepare_final_live_cells.sh envs live` first."
        )
    if not (vendor_dir / "evaluation" / "evaluation.py").exists():
        return f"{vendor_dir} has no evaluation/evaluation.py — wrong checkout or commit"
    if not (vendor_dir / "launch" / "launch" / "core" / "runtime.py").exists():
        return (
            f"{vendor_dir}/launch (RepoLaunch submodule) is not initialised. Run "
            "`scripts/evaluations/prepare_final_live_cells.sh envs live` first."
        )
    return ""


def run_swebench_live_validator(
    task: AgentTask,
    sandbox_root: Path,
    *,
    infra_dir: Path = SWEBENCH_LIVE_INFRA_DIR,
    vendor_dir: Path = SWEBENCH_LIVE_VENDOR_DIR,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    termination_reason: str | None = None,
) -> ValidatorOutcome:
    """Score a SWE-bench-Live task with the upstream evaluation script.

    Report layout (evaluation/evaluation.py): ``<output_dir>/results.json``
    with ``success_ids`` / ``failure_ids`` / ``error_ids`` / ``incomplete_ids``
    / ``empty_patch_ids``, plus ``<output_dir>/<instance_id>/report.json``
    with ``resolved`` and the per-test FAIL_TO_PASS / PASS_TO_PASS split.
    """
    _require_env(infra_dir, "SWE-bench-Live")
    problem = swebench_live_checkout_problem(vendor_dir)
    if problem:
        raise ExternalToolUnavailable(problem)
    row = _load_instance_row(task, repo_root, "scripts/prepare_swe_bench_live.py fetch")

    patch, early = _submitted_patch(sandbox_root, termination_reason)
    if early is not None:
        return early

    eval_dir = sandbox_root / ARTIFACTS_DIRNAME / "swebench_live_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    # The one-row dataset the harness scores, with the image column pinned to
    # the digest the agent actually worked in (see module docstring).
    row["docker_image"] = str(task.metadata.get("image") or row.get("docker_image") or "")
    instance_path = eval_dir / "instance.jsonl"
    _write_jsonl(instance_path, [row])
    predictions_path = eval_dir / "preds.json"
    predictions_path.write_text(
        json.dumps({task.id: {"model_patch": patch, "model_name_or_path": _PREDICTION_MODEL}})
        + "\n"
    )
    output_dir = eval_dir / "logs"
    command = swebench_live_eval_command(
        instance_path=instance_path,
        predictions_path=predictions_path,
        instance_id=task.id,
        output_dir=output_dir,
        infra_dir=infra_dir,
    )
    (eval_dir / "eval_command.json").write_text(json.dumps(command, indent=2) + "\n")
    proc, timed_out, duration = _run(
        command,
        cwd=vendor_dir.resolve(),
        env=env,
        timeout=task.validator_timeout_seconds + _OUTER_GRACE_SECONDS,
        label="SWE-bench-Live",
    )
    if timed_out is not None:
        return timed_out
    assert proc is not None  # noqa: S101 - _run returns exactly one of the two

    results_path = output_dir / "results.json"
    report_path = output_dir / task.id / "report.json"
    if proc.returncode != 0 or not results_path.exists():
        return ValidatorOutcome(
            executed=False,
            exit_code=proc.returncode,
            duration_seconds=duration,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            detail=(
                f"SWE-bench-Live evaluation exited {proc.returncode}"
                f"{' without writing results.json' if not results_path.exists() else ''} "
                "— evaluation infrastructure failure, task unscored"
            ),
        )
    results = json.loads(results_path.read_text())
    success = task.id in set(results.get("success_ids") or [])
    failure = task.id in set(results.get("failure_ids") or [])
    if success == failure or not report_path.exists():
        # errored, incomplete, listed on both sides, or on neither: the
        # harness did not deliver a verdict for this instance.
        return ValidatorOutcome(
            executed=False,
            exit_code=proc.returncode,
            duration_seconds=duration,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            detail=(
                f"SWE-bench-Live reported instance {task.id} as errored/incomplete "
                "(no success/failure verdict) — unscored, not failed"
            ),
        )
    report = json.loads(report_path.read_text())
    resolved = bool(report.get("resolved"))
    if resolved != success:
        return ValidatorOutcome(
            executed=False,
            exit_code=proc.returncode,
            duration_seconds=duration,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            detail=(
                f"SWE-bench-Live results.json and {task.id}/report.json disagree "
                f"(success_ids={success}, resolved={resolved}) — unscored"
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
        detail="scored by the SWE-bench-Live evaluation script (microsoft/SWE-bench-Live)",
    )


# --------------------------------------------------------------------------- #
# SWE-rebench (Nebius fork of the SWE-bench harness)
# --------------------------------------------------------------------------- #
def swerebench_eval_command(
    *,
    instance_path: Path,
    instance_id: str,
    predictions_filename: str,
    test_timeout_seconds: int,
    infra_dir: Path = SWEREBENCH_INFRA_DIR,
    eval_run_id: str = "qeval",
) -> list[str]:
    """The fork's README invocation, adapted the way the Verified one is:
    local one-row dataset, one instance, one worker, ``--cache_level
    instance`` so the prebuilt image is never deleted, a per-invocation
    ``--run_id`` so parallel rungs never collide on the eval container name,
    and ``--namespace swerebench`` as the fork documents (the row's own
    ``image_name`` wins anyway)."""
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
        str(instance_path.resolve()),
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
        "swerebench",
        "--cache_level",
        "instance",
        "--timeout",
        str(test_timeout_seconds),
    ]


def run_swerebench_validator(
    task: AgentTask,
    sandbox_root: Path,
    *,
    infra_dir: Path = SWEREBENCH_INFRA_DIR,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    termination_reason: str | None = None,
) -> ValidatorOutcome:
    """Score a SWE-rebench task with Nebius's harness fork. Report semantics
    are the standard SWE-bench ones (``resolved_ids`` / ``unresolved_ids`` /
    ``error_ids`` in ``<model>.<run_id>.json``)."""
    _require_env(infra_dir, "SWE-rebench")
    row = _load_instance_row(task, repo_root, "scripts/prepare_swe_rebench.py fetch")

    patch, early = _submitted_patch(sandbox_root, termination_reason)
    if early is not None:
        return early

    eval_dir = sandbox_root / ARTIFACTS_DIRNAME / "swerebench_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pinned = str(task.metadata.get("image") or row.get("image_name") or "")
    # The fork reads `image_name` (test_spec.instance_image_key); keep the
    # sibling column consistent so nothing downstream sees two images.
    row["image_name"] = pinned
    row["docker_image"] = pinned
    instance_path = eval_dir / "instance.jsonl"
    _write_jsonl(instance_path, [row])
    predictions_filename = "preds.jsonl"
    (eval_dir / predictions_filename).write_text(
        json.dumps(
            {
                "instance_id": task.id,
                "model_name_or_path": _PREDICTION_MODEL,
                "model_patch": patch,
            }
        )
        + "\n"
    )
    eval_run_id = f"qeval-{uuid.uuid4().hex[:8]}"
    command = swerebench_eval_command(
        instance_path=instance_path,
        instance_id=task.id,
        predictions_filename=predictions_filename,
        test_timeout_seconds=int(task.validator_timeout_seconds),
        infra_dir=infra_dir,
        eval_run_id=eval_run_id,
    )
    (eval_dir / "eval_command.json").write_text(json.dumps(command, indent=2) + "\n")
    proc, timed_out, duration = _run(
        command,
        cwd=eval_dir,
        env=env,
        timeout=task.validator_timeout_seconds + _OUTER_GRACE_SECONDS,
        label="SWE-rebench",
    )
    if timed_out is not None:
        return timed_out
    assert proc is not None  # noqa: S101

    report_path = eval_dir / f"{_PREDICTION_MODEL}.{eval_run_id}.json"
    if proc.returncode != 0 or not report_path.exists():
        return ValidatorOutcome(
            executed=False,
            exit_code=proc.returncode,
            duration_seconds=duration,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            detail=(
                f"SWE-rebench harness exited {proc.returncode}"
                f"{' without writing a report' if not report_path.exists() else ''} "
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
                f"SWE-rebench harness reported instance {task.id} as errored/unevaluated "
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
        detail="scored by the SWE-rebench harness fork (SWE-rebench/SWE-bench-fork)",
    )
