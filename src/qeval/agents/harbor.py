"""Harbor harness adapter: Harbor-format benchmarks (SWE-rebench-07-2026,
DeepSWE 1.1, later Terminal-Bench) through qeval's experiment/condition
machinery, with mini-swe-agent as the scaffold.

How a task runs (harbor 0.24.0, pinned in infra/harbor/):

    uv run --project infra/harbor harbor run -c <job.yaml> -y

Harbor builds the task's image from its Dockerfile (base image must already be
local — pulls are an explicit prepare step), installs mini-swe-agent INSIDE the
task container (``uv tool install mini-swe-agent==<pin>``), runs it, then runs
the task's own verifier and writes ``reward``. This adapter writes the job
config, enforces an outer process-group backstop (journal 10-08 §6), then
reads the trial back (``qeval.agents.harbor_results``).

Model routing (``harbor.agents.installed.mini_swe_agent.MiniSweAgent``):
``model_name: openai/<api_model>`` selects litellm's openai provider; Harbor
resolves ``OPENAI_BASE_URL``/``OPENAI_API_BASE`` + ``OPENAI_API_KEY`` from the
agent's env and passes them through to mini in the container. The URL must be
reachable FROM THE CONTAINER, so ``127.0.0.1`` is refused here (fail closed):
the engine listens on ``0.0.0.0`` and the container is given either the docker
bridge gateway IP or ``host.docker.internal`` (compose overlay with
``host-gateway``).

Sampler forwarding: the same ``sampler_model_kwargs`` block the validated
mini-swe adapter sends (temperature/top_p/seed/max_tokens top-level;
top_k/min_p/repeat_penalty in ``extra_body`` because of ``drop_params``) is
written to a mini config file and handed to Harbor as the ``config_file``
agent kwarg. Harbor copies it into the container and passes it as the LAST
``-c`` layer (``-c mini -c model.model_kwargs.timeout=3600 -c <ours>``); mini
``recursive_merge``s the layers, so every key we set wins, including the
litellm timeout. Verified against the vendored mini 2.4.5 and Harbor's
MiniSweAgent in tests/unit/test_harbor_harness.py.

Honesty: no model run has gone through this adapter. The oracle/solution path
(no LLM) was run end to end on one swe-rebench task; see notes/journal.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml

from qeval.agents.base import (
    ARTIFACTS_DIRNAME,
    AgentRunResult,
    AgentTask,
    HarnessInspection,
    ValidationResult,
)
from qeval.agents.budgets import AgentBudget
from qeval.agents.harbor_results import (
    MINI_TRAJECTORY_FILENAME,
    BudgetLimit,
    HarborTrialReading,
    HarborVerdict,
    decide_verdict,
    find_trial_dirs,
    read_trial,
    write_verdict,
)
from qeval.agents.mini_swe import (
    _EXIT_STATUS_TO_TERMINATION,
    MiniSWEAgentHarness,
    _docker_image_problem,
    _run_agent_process,
    sampler_model_kwargs,
)
from qeval.agents.sandbox import Sandbox
from qeval.agents.trajectory import AgentTrajectory, TerminationReason, TrajectoryStep
from qeval.external.base import ExternalToolUnavailable
from qeval.run import utc_now_iso
from qeval.schemas import EngineSection, GenerationSection

HARNESS_ID = "harbor-mini-swe-agent"
INFRA_DIR = Path("infra/harbor")
MINI_INFRA_DIR = Path("infra/mini_swe_agent")

# The mini-swe-agent release Harbor installs inside each task container. Must
# equal the pin in infra/mini_swe_agent/pyproject.toml so a Harbor cell and a
# native mini cell run the same scaffold code (asserted by a unit test).
MINI_SWE_AGENT_VERSION = "2.4.5"

# Harbor's own agent timeout sits ABOVE mini's wall_time_limit_seconds, which
# is the limit meant to bite (mini then writes a trajectory saying
# TimeExceeded). Harbor's fires only when mini is stuck inside one model call
# past the wall; it then records AgentTimeoutError and still runs the verifier.
_HARBOR_AGENT_TIMEOUT_GRACE_SECONDS = 300
# Image build from local layers, mini install from PyPI, verifier container
# start: budget for everything outside the agent's own clock.
_HARBOR_SETUP_ALLOWANCE_SECONDS = 1800
# Grace above (agent + verifier + setup) before the process-group backstop.
_OUTER_TIMEOUT_GRACE_SECONDS = 120.0

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_HOST_GATEWAY_NAME = "host.docker.internal"
# Harbor's main compose service (harbor.constants.MAIN_SERVICE_NAME).
_HARBOR_MAIN_SERVICE = "main"
# Container-facing host override. Not an evaluation knob (the endpoint is not
# a condition dimension); it is recorded in the archived job config.
MODEL_HOST_ENV = "QEVAL_HARBOR_MODEL_HOST"


def harbor_pinned_version(infra_dir: Path = INFRA_DIR) -> str | None:
    """The ``harbor==X`` pin from infra/harbor/pyproject.toml."""
    pyproject = infra_dir / "pyproject.toml"
    if not pyproject.exists():
        return None
    match = re.search(r'"harbor==([^"]+)"', pyproject.read_text())
    return match.group(1) if match else None


def harbor_task_dir(task: AgentTask | None) -> Path | None:
    if task is None:
        return None
    raw = task.metadata.get("harbor_task_dir")
    return Path(str(raw)) if raw else None


def container_model_base_url(endpoint: str, host_override: str | None = None) -> str:
    """The model URL as seen from inside the task container.

    - loopback → refused: the container has its own loopback;
    - ``0.0.0.0`` (the engine listening on all interfaces) → ``host_override``
      if given, else ``host.docker.internal`` (mapped by the compose overlay);
    - any other host (a LAN or docker-bridge IP) → unchanged, or the override.
    """
    parts = urlsplit(endpoint)
    host = parts.hostname or ""
    if host in _LOOPBACK_HOSTS:
        raise ExternalToolUnavailable(
            f"engine endpoint {endpoint} is loopback-bound; Harbor runs the agent inside a "
            "docker container, where 127.0.0.1 is the container itself. Launch the engine "
            "on 0.0.0.0 (--set engine.endpoint=http://0.0.0.0:<port>) or on the docker "
            f"bridge IP, optionally naming the container-facing host via ${MODEL_HOST_ENV}."
        )
    new_host = host_override or (_HOST_GATEWAY_NAME if host == "0.0.0.0" else host)
    netloc = f"{new_host}:{parts.port}" if parts.port else new_host
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def compose_overlay() -> dict[str, Any]:
    """Docker-compose overlay giving the main service a ``host.docker.internal``
    entry for the host (Harbor's docker environment adds none itself)."""
    return {
        "services": {_HARBOR_MAIN_SERVICE: {"extra_hosts": [f"{_HOST_GATEWAY_NAME}:host-gateway"]}}
    }


class HarborHarness:
    harness_id = HARNESS_ID

    def __init__(self, infra_dir: Path = INFRA_DIR, mini_infra_dir: Path = MINI_INFRA_DIR) -> None:
        self._infra_dir = infra_dir
        self._mini_infra_dir = mini_infra_dir

    # -- preparation state -------------------------------------------------- #
    def _is_installed(self) -> bool:
        return (self._infra_dir / ".venv").exists()

    # -- budgets → mini / Harbor limits ------------------------------------ #
    def build_mini_overrides(
        self,
        budget: AgentBudget,
        generation: GenerationSection | None,
        model_endpoint: EngineSection | None = None,
    ) -> dict[str, Any]:
        """mini-swe-agent config layered LAST by Harbor (see module docstring).

        step_limit ← max_model_calls, wall_time_limit_seconds ← wall_time_seconds,
        cost_limit 0 (local GGUF has no litellm price). ``max_tool_calls`` has no
        mini counterpart (one action per step) and is observed, not enforced —
        same as the native mini profile. No ``environment``/``model_name``:
        inside the container mini's local environment is right, and Harbor
        passes ``--model`` itself (CLI outranks config in mini).
        """
        overrides: dict[str, Any] = {
            "agent": {
                "step_limit": budget.max_model_calls,
                "wall_time_limit_seconds": int(budget.wall_time_seconds),
                "cost_limit": 0,
            }
        }
        if generation is not None:
            overrides["model"] = {"model_kwargs": sampler_model_kwargs(generation, model_endpoint)}
        return overrides

    def harbor_agent_timeout_seconds(self, budget: AgentBudget) -> int:
        return int(budget.wall_time_seconds) + _HARBOR_AGENT_TIMEOUT_GRACE_SECONDS

    def outer_timeout_seconds(self, task: AgentTask, budget: AgentBudget) -> float:
        return (
            self.harbor_agent_timeout_seconds(budget)
            + task.validator_timeout_seconds
            + _HARBOR_SETUP_ALLOWANCE_SECONDS
            + _OUTER_TIMEOUT_GRACE_SECONDS
        )

    # -- Harbor job config -------------------------------------------------- #
    def build_job_config(
        self,
        task: AgentTask,
        budget: AgentBudget,
        model_endpoint: EngineSection,
        *,
        jobs_dir: Path,
        job_name: str,
        overrides_path: Path,
        overlay_path: Path,
        model_host_override: str | None = None,
    ) -> dict[str, Any]:
        """A ``harbor.models.job.config.JobConfig`` document (validated against
        Harbor's own schema in the unit tests)."""
        task_dir = harbor_task_dir(task)
        if task_dir is None:
            raise ValueError(f"task {task.id!r} has no metadata.harbor_task_dir")
        base_url = container_model_base_url(model_endpoint.endpoint, model_host_override)
        container_host = urlsplit(base_url).hostname or ""
        return {
            "job_name": job_name,
            "jobs_dir": str(jobs_dir.resolve()),
            "n_attempts": 1,
            "n_concurrent_trials": 1,
            "quiet": True,
            "retry": {"max_retries": 0},
            "environment": {
                "type": "docker",
                "delete": True,
                "force_build": False,
                "extra_docker_compose": [str(overlay_path.resolve())],
            },
            # The task's own verifier timeout (task.toml) is copied into the
            # task row at prepare time; restating it here means the number that
            # ran is the number in tasks.jsonl.
            "verifier": {"override_timeout_sec": float(task.validator_timeout_seconds)},
            "agents": [
                {
                    "name": "mini-swe-agent",
                    "model_name": f"openai/{model_endpoint.api_model}",
                    "override_timeout_sec": float(self.harbor_agent_timeout_seconds(budget)),
                    # For tasks whose agent phase is no-network (DeepSWE) this
                    # turns the policy into an allowlist with just the engine
                    # host; for public tasks Harbor warns and ignores it.
                    "extra_allowed_hosts": [container_host],
                    "kwargs": {
                        "version": MINI_SWE_AGENT_VERSION,
                        "config_file": str(overrides_path.resolve()),
                    },
                    "env": {
                        "OPENAI_BASE_URL": base_url,
                        "OPENAI_API_BASE": base_url,
                        "OPENAI_API_KEY": "sk-qeval-local",  # local endpoint, value unused
                        "MSWEA_SILENT_STARTUP": "true",
                    },
                }
            ],
            "tasks": [{"path": str(task_dir.resolve())}],
        }

    def launch_command(self, job_config_path: Path) -> list[str]:
        return [
            "uv",
            "run",
            "--project",
            str(self._infra_dir.resolve()),
            "harbor",
            "run",
            "-c",
            str(job_config_path),
            "-y",
        ]

    # -- AgentHarnessAdapter contract --------------------------------------- #
    def inspect(self) -> HarnessInspection:
        unavailable = [] if self._is_installed() else ["launch_command"]
        return HarnessInspection(
            harness_id=self.harness_id,
            version_or_commit=harbor_pinned_version(self._infra_dir),
            launch_command=None,
            unavailable_fields=unavailable,
        )

    def validate(self, task: AgentTask) -> ValidationResult:
        if not self._is_installed():
            return ValidationResult(
                ok=False,
                detail=(
                    f"Harbor env not synced at {self._infra_dir}/.venv. Run "
                    f"`cd {self._infra_dir} && uv sync --locked`."
                ),
            )
        task_dir = harbor_task_dir(task)
        if task.id != "validation-probe":
            if task_dir is None:
                return ValidationResult(ok=False, detail=f"task {task.id} has no harbor_task_dir")
            if not (task_dir / "task.toml").exists():
                return ValidationResult(
                    ok=False,
                    detail=(
                        f"Harbor task directory missing: {task_dir} "
                        "(scripts/prepare_harbor_dataset.py download)"
                    ),
                )
            image = task.metadata.get("image")
            if image:
                problem = _docker_image_problem(str(image))
                if problem:
                    return ValidationResult(ok=False, detail=problem)
        return ValidationResult(ok=True, detail="prepared (no model run validated yet)")

    # -- results ------------------------------------------------------------ #
    @staticmethod
    def termination_from(
        reading: HarborTrialReading, *, timed_out: bool, returncode: int
    ) -> tuple[TerminationReason, BudgetLimit | None, list[str]]:
        """Map what Harbor + mini recorded onto the shared vocabulary.

        Order: mini's own exit status (it ran to a conclusion) > Harbor's
        agent timeout (it ran out of wall clock mid-call) > Harbor's other
        exceptions (engine vs harness) > the backstop.
        """
        notes: list[str] = []
        native = reading.mini_trajectory or {}
        exit_status = str(((native.get("info") or {}).get("exit_status")) or "")
        mapped = _EXIT_STATUS_TO_TERMINATION.get(exit_status)
        if mapped is not None:
            limit: BudgetLimit | None = None
            if exit_status == "LimitsExceeded":
                limit = "step"
            elif exit_status == "TimeExceeded":
                limit = "wall"
            if limit:
                notes.append(f"budget_limit={limit} (mini exit_status {exit_status})")
            return mapped, limit, notes
        if reading.exception_type == "AgentTimeoutError":
            notes.append(
                "budget_limit=wall (Harbor AgentTimeoutError: mini did not stop at its own "
                "wall_time_limit_seconds, so it was inside one model call)"
            )
            return "budget_exhausted", "wall", notes
        if reading.exception_type:
            from qeval.agents.harbor_results import ENGINE_ERROR_EXCEPTIONS

            if reading.exception_type in ENGINE_ERROR_EXCEPTIONS:
                notes.append(f"Harbor {reading.exception_type}: {reading.exception_message}")
                return "engine_error", None, notes
            notes.append(f"Harbor {reading.exception_type}: {reading.exception_message}")
            return "harness_error", None, notes
        if timed_out:
            notes.append("outer process-group backstop fired; Harbor never finished the trial")
            return "harness_error", None, notes
        if not reading.result_found:
            notes.append(f"harbor run exited {returncode} without a trial result")
            return "harness_error", None, notes
        if exit_status:
            notes.append(f"unrecognised mini-swe-agent exit_status {exit_status!r}")
            return "harness_error", None, notes
        if not native:
            notes.append("no mini-swe-agent trajectory in the trial")
            return "harness_error", None, notes
        return "success", None, notes

    def _map_trajectory(
        self, task_id: str, native: dict[str, Any], reason: TerminationReason
    ) -> AgentTrajectory:
        steps = [
            TrajectoryStep(
                turn=i,
                timestamp=utc_now_iso(),
                role="model" if msg.get("role") == "assistant" else str(msg.get("role", "system")),
                content=str(msg.get("content", "")),
            )
            for i, msg in enumerate(native.get("messages", []))
        ]
        return AgentTrajectory(
            task_id=task_id,
            harness_id=self.harness_id,
            steps=steps,
            termination_reason=reason,
            native_trajectory=native,
            unavailable_fields=["valid_call", "tool_name", "tool_arguments"],
        )

    def read_results(
        self,
        task: AgentTask,
        job_dir: Path,
        *,
        timed_out: bool,
        returncode: int,
        wall_time_seconds: float,
        limitations: list[str],
    ) -> tuple[AgentRunResult, AgentTrajectory, HarborVerdict, HarborTrialReading]:
        """Everything qeval records for one task, from Harbor's job directory.
        Used by run() and by the oracle validation path; pure except for reads."""
        trial_dirs = find_trial_dirs(job_dir)
        if len(trial_dirs) > 1:
            limitations.append(f"{len(trial_dirs)} trial dirs under {job_dir}; reading the first")
        reading = (
            read_trial(trial_dirs[0])
            if trial_dirs
            else HarborTrialReading(trial_dir=str(job_dir), result_found=False)
        )
        termination, limit, notes = self.termination_from(
            reading, timed_out=timed_out, returncode=returncode
        )
        limitations = [*limitations, *notes]
        verdict = decide_verdict(
            task.id,
            reading,
            termination_reason=termination,
            budget_limit=limit,
            limitations=limitations,
        )
        native = reading.mini_trajectory or {}
        model_calls, tool_calls, generated_tokens = MiniSWEAgentHarness._derive_counters(native)
        if not generated_tokens and reading.n_output_tokens:
            generated_tokens = int(reading.n_output_tokens)
        trajectory = self._map_trajectory(task.id, native, termination)
        traj_path = (
            Path(reading.trial_dir) / "agent" / MINI_TRAJECTORY_FILENAME
            if reading.result_found
            else job_dir / MINI_TRAJECTORY_FILENAME
        )
        result = AgentRunResult(
            task_id=task.id,
            harness_id=self.harness_id,
            # The validator step (qeval.agents.validation → harbor_results)
            # applies the verdict; the harness only reports what happened.
            validator_score=None,
            passed=None,
            model_calls=model_calls,
            tool_calls=tool_calls,
            generated_tokens=generated_tokens,
            wall_time_seconds=wall_time_seconds,
            termination_reason=termination,
            final_artifact_path=None,
            trajectory_path=str(traj_path),
            observability_limitations=list(verdict.limitations),
        )
        return result, trajectory, verdict, reading

    # -- run ---------------------------------------------------------------- #
    def run(
        self,
        task: AgentTask,
        model_endpoint: EngineSection,
        budget: AgentBudget,
        sandbox: Sandbox,
        generation: GenerationSection | None = None,
    ) -> tuple[AgentRunResult, AgentTrajectory]:
        if not self._is_installed():
            raise ExternalToolUnavailable(
                f"Harbor is not prepared: `cd {self._infra_dir} && uv sync --locked` first "
                "(never triggered implicitly)."
            )
        validation = self.validate(task)
        if not validation.ok:
            # Fail the run, not the task: a missing image or task dir would
            # otherwise surface as a harness_error zero on every task.
            raise ExternalToolUnavailable(validation.detail)
        model_host_override = os.environ.get(MODEL_HOST_ENV) or None
        # Raises on a loopback endpoint before anything is launched.
        container_model_base_url(model_endpoint.endpoint, model_host_override)

        sandbox_root = Path(sandbox.root) if hasattr(sandbox, "root") else Path.cwd()
        sandbox_root.mkdir(parents=True, exist_ok=True)
        artifacts_dir = sandbox_root / ARTIFACTS_DIRNAME
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        config_dir = sandbox_root / "harbor-config"
        config_dir.mkdir(parents=True, exist_ok=True)
        jobs_dir = sandbox_root / "harbor-jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)

        overrides_path = config_dir / "qeval_overrides.yaml"
        overrides_path.write_text(
            yaml.safe_dump(
                self.build_mini_overrides(budget, generation, model_endpoint), sort_keys=True
            )
        )
        overlay_path = config_dir / "qeval_compose_overlay.yaml"
        overlay_path.write_text(yaml.safe_dump(compose_overlay(), sort_keys=True))
        job_name = f"qeval-{re.sub(r'[^A-Za-z0-9_.-]+', '-', task.id)}"
        job_config = self.build_job_config(
            task,
            budget,
            model_endpoint,
            jobs_dir=jobs_dir,
            job_name=job_name,
            overrides_path=overrides_path,
            overlay_path=overlay_path,
            model_host_override=model_host_override,
        )
        job_config_path = config_dir / "harbor_job.yaml"
        job_config_path.write_text(yaml.safe_dump(job_config, sort_keys=False))
        # Archive every eval-affecting input next to the outputs.
        for path in (overrides_path, overlay_path, job_config_path):
            shutil.copy2(path, artifacts_dir / path.name)
        cmd = self.launch_command(job_config_path)
        (artifacts_dir / "launch_command.json").write_text(json.dumps(cmd, indent=2) + "\n")

        limitations = ["no model run has been validated through the Harbor adapter yet"]
        timeout = self.outer_timeout_seconds(task, budget)
        start = time.perf_counter()
        returncode, stdout, stderr, timed_out = _run_agent_process(
            cmd, env={**os.environ}, cwd=str(sandbox_root), timeout=timeout
        )
        wall = time.perf_counter() - start
        (artifacts_dir / "harbor_stdout.log").write_text(stdout)
        (artifacts_dir / "harbor_stderr.log").write_text(stderr)
        if timed_out:
            limitations.append(f"outer wall-clock backstop fired at {timeout:.0f}s")
        if returncode != 0 and not timed_out:
            tail = (stderr or stdout).strip().splitlines()[-3:]
            limitations.append(f"harbor run exited {returncode}: {' | '.join(tail) or 'no output'}")

        job_dir = jobs_dir / job_name
        result, trajectory, verdict, reading = self.read_results(
            task,
            job_dir,
            timed_out=timed_out,
            returncode=returncode,
            wall_time_seconds=wall,
            limitations=limitations,
        )
        # Keep Harbor's whole trial (trajectories, verifier logs, trial.log):
        # it is small text and it is the only record of why a verdict is what
        # it is. Container-side artifacts (DeepSWE's model.patch) live in it too.
        if reading.result_found:
            with contextlib.suppress(OSError):
                shutil.copytree(
                    Path(reading.trial_dir), artifacts_dir / "harbor_trial", dirs_exist_ok=True
                )
        job_result = job_dir / "result.json"
        if job_result.exists():
            shutil.copy2(job_result, artifacts_dir / "harbor_job_result.json")
        write_verdict(artifacts_dir, verdict)
        return result, trajectory


def docker_image_present(image: str) -> bool:
    """True when ``image`` is in the local docker store (no pull)."""
    try:
        proc = subprocess.run(  # noqa: S603, S607
            ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0
