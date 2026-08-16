"""mini-SWE-agent harness adapter (project map 8.2).

Unlike the still-stubbed external harnesses, this is a real adapter: it detects
whether the tool has been prepared (`qeval agent prepare`), reports the pinned
commit, and constructs the concrete launch command against an OpenAI-compatible
endpoint. It conforms to AgentHarnessAdapter and maps mini-SWE-agent's own
trajectory output into the canonical AgentTrajectory.

Honesty (AGENTS.md): the live launch has NOT been validated against a real
mini-SWE-agent install — configs/harnesses/mini_swe_agent.yaml keeps
`validated: false`, and run() records an explicit observability limitation
saying so. Until the tool + its pinned uv env (infra/mini_swe_agent) are
prepared, run() raises ExternalToolUnavailable rather than fabricating a run.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from qeval.agents.base import AgentRunResult, AgentTask, HarnessInspection, ValidationResult
from qeval.agents.budgets import AgentBudget
from qeval.agents.sandbox import Sandbox
from qeval.agents.trajectory import AgentTrajectory, TerminationReason, TrajectoryStep
from qeval.external.base import ExternalToolUnavailable, load_external_source_manifest
from qeval.run import utc_now_iso
from qeval.schemas import EngineSection, GenerationSection

MANIFEST_SOURCE_ID = "mini-swe-agent"
VENDOR_DIR = Path(".vendor/mini-swe-agent")
INFRA_DIR = Path("infra/mini_swe_agent")

# Subdirectory of the sandbox that the CLI copies into the run directory before
# the sandbox is destroyed. Anything a harness wants to keep goes here; the
# Sandbox protocol stays a read/write file API with no notion of artifacts.
ARTIFACTS_DIRNAME = "qeval-artifacts"

# mini-SWE-agent's own exit statuses, mapped onto the shared vocabulary. Both
# limit statuses collapse to budget_exhausted: from the ladder's point of view
# "hit the step limit" and "hit the wall clock" are the same finding, and it is
# a different finding from reasoning wrongly.
_EXIT_STATUS_TO_TERMINATION: dict[str, TerminationReason] = {
    "Submitted": "success",
    "LimitsExceeded": "budget_exhausted",
    "TimeExceeded": "budget_exhausted",
    "RepeatedFormatError": "repeated_invalid_calls",
}

# Grace above the agent's own wall-clock limit. mini enforces
# wall_time_limit_seconds itself and still writes a trajectory when it fires;
# this outer timeout is only a backstop for a wedged process, so it must not be
# the limit that normally bites.
_OUTER_TIMEOUT_GRACE_SECONDS = 60.0


class MiniSWEAgentHarness:
    harness_id = "mini-swe-agent"
    manifest_source_id = MANIFEST_SOURCE_ID

    def __init__(self, vendor_dir: Path = VENDOR_DIR, infra_dir: Path = INFRA_DIR) -> None:
        self._vendor_dir = vendor_dir
        self._infra_dir = infra_dir

    # -- preparation state -------------------------------------------------- #
    def _pinned_commit(self) -> str | None:
        try:
            manifest = load_external_source_manifest(
                Path("manifests/harness_sources.yaml"), self.manifest_source_id
            )
        except Exception:  # noqa: BLE001 - manifest absence is just "unknown version"
            return None
        return manifest.commit

    def _is_vendored(self) -> bool:
        return (self._vendor_dir / ".git").exists()

    def _is_installed(self) -> bool:
        return (self._infra_dir / ".venv").exists()

    def _is_prepared(self) -> bool:
        return self._is_vendored() and self._is_installed()

    # -- launch command ----------------------------------------------------- #
    def build_overrides(
        self, budget: AgentBudget, generation: GenerationSection | None
    ) -> dict[str, Any]:
        """mini-SWE-agent config overrides carrying our budgets into its own
        limits, so budget exhaustion is enforced by the agent (which then writes
        a trajectory saying so) rather than by killing the process from outside.

        The reasoning budget is the load-bearing one for the ladder: the harness
        budget's 100k generated-token allowance is smaller than IQ2_M's median
        single response on hard problems (246k), so without a per-request cap the
        low rungs would not produce a trajectory at all.
        """
        overrides: dict[str, Any] = {
            "agent": {
                "step_limit": budget.max_model_calls,
                "wall_time_limit_seconds": int(budget.wall_time_seconds),
                # litellm prices calls from its own registry and a local GGUF is
                # not in it. Cost here is always zero; a limit on it can only
                # produce spurious aborts.
                "cost_limit": 0,
            }
        }
        reasoning_budget = generation.reasoning_budget_tokens if generation is not None else None
        if reasoning_budget is not None:
            # extra_body, not a bare model kwarg: litellm forwards extra_body
            # verbatim into the request JSON, which is exactly how the
            # single-shot path sends this field (engines/openai_http.py). An
            # unrecognised top-level kwarg would instead risk litellm raising
            # UnsupportedParamsError, which mini treats as a fatal abort.
            overrides["model"] = {
                "model_kwargs": {"extra_body": {"reasoning_budget_tokens": reasoning_budget}}
            }
        return overrides

    def write_overrides(
        self, config_dir: Path, budget: AgentBudget, generation: GenerationSection | None
    ) -> Path:
        path = config_dir / "qeval_overrides.yaml"
        path.write_text(yaml.safe_dump(self.build_overrides(budget, generation), sort_keys=True))
        return path

    def launch_command(
        self, task: AgentTask, sandbox_root: Path, overrides_path: Path | None = None
    ) -> list[str]:
        """The exact command that would run mini-SWE-agent non-interactively in
        the prepared uv env. Returned (and logged) before it is executed so a
        run is reproducible. Exact flags must be re-confirmed against the pinned
        commit on the first validated run (see infra/mini_swe_agent/README.md)."""
        config_flags: list[str] = []
        if overrides_path is not None:
            # `mini.yaml` is named explicitly because passing -c at all drops
            # mini's default config — which carries every prompt template. The
            # bare name resolves against mini's builtin config directory, so
            # this restores the default and then layers our budgets on top.
            config_flags = ["-c", "mini.yaml", "-c", str(overrides_path)]
        return [
            "uv",
            "run",
            "--project",
            # Absolute: the subprocess runs with cwd set to the sandbox, so a
            # path relative to the repo root would not resolve there.
            str(self._infra_dir.resolve()),
            "mini",
            *config_flags,
            "--yolo",  # execute LM commands without confirmation
            # --yolo covers the per-command confirmations but NOT the final one:
            # when the agent decides it is finished, mini still prompts, which on
            # a non-tty prints "Input is not a terminal" and aborts — after the
            # agent has already completed the task. Both flags are needed for an
            # unattended run.
            "--exit-immediately",
            "--output",
            str(sandbox_root / "mini_swe_trajectory.json"),
            "--task",
            task.prompt,
        ]

    # -- AgentHarnessAdapter contract --------------------------------------- #
    def inspect(self) -> HarnessInspection:
        unavailable = []
        if not self._is_prepared():
            unavailable.append("launch_command")
        return HarnessInspection(
            harness_id=self.harness_id,
            version_or_commit=self._pinned_commit(),
            launch_command=None,
            unavailable_fields=unavailable,
        )

    def validate(self, task: AgentTask) -> ValidationResult:
        if not self._is_vendored():
            return ValidationResult(
                ok=False,
                detail=(
                    f"mini-SWE-agent not vendored at {self._vendor_dir}. Run "
                    "`qeval agent prepare --harness configs/harnesses/mini_swe_agent.yaml`."
                ),
            )
        if not self._is_installed():
            return ValidationResult(
                ok=False,
                detail=(
                    f"mini-SWE-agent env not synced at {self._infra_dir}/.venv. Run "
                    "`cd infra/mini_swe_agent && uv sync --locked`."
                ),
            )
        return ValidationResult(ok=True, detail="prepared (live launch not yet hardware-validated)")

    def _model_env(self, model_endpoint: EngineSection, config_dir: Path) -> dict[str, str]:
        # mini-SWE-agent is LiteLLM-based; point it at the OpenAI-compatible
        # endpoint via the standard env vars.
        return {
            "OPENAI_API_BASE": model_endpoint.endpoint,
            "OPENAI_API_KEY": "sk-qeval-local",  # local endpoint, value unused
            "MSWEA_MODEL_NAME": f"openai/{model_endpoint.api_model}",
            # Without this, 2.4.5 launches an interactive first-run setup wizard
            # (run/utilities/config.py gates on MSWEA_CONFIGURED), which aborts
            # immediately on a non-tty and returns harness_error in ~0.05s.
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "true",
            # litellm prices a call by looking the model up in its own registry.
            # A locally served GGUF is not in it, so _calculate_cost raises and
            # mini aborts AFTER the model has already done the work — the run
            # dies during post-call bookkeeping over a cost that is always zero
            # here. This is mini's documented escape hatch for local models.
            "MSWEA_COST_TRACKING": "ignore_errors",
            # Isolate from the user's ~/.config/mini-swe-agent/.env. That file is
            # untracked, machine-local, and silently alters model and cost
            # settings — exactly the kind of hidden input that makes a run
            # irreproducible. Point it at a per-run directory instead.
            "MSWEA_GLOBAL_CONFIG_DIR": str(config_dir),
        }

    @staticmethod
    def _derive_counters(native: dict[str, Any]) -> tuple[int, int, int]:
        """(model_calls, tool_calls, generated_tokens) from a mini-SWE-agent-1.1
        trajectory.

        These were previously hardcoded to 0 (and model_calls was the message
        count, which counts system and tool messages as model calls). Everything
        needed is in the trajectory the adapter already reads.
        """
        info = native.get("info") or {}
        model_stats = info.get("model_stats") or {}
        messages = native.get("messages") or []
        assistants = [m for m in messages if m.get("role") == "assistant"]
        model_calls = int(model_stats.get("api_calls") or 0) or len(assistants)
        tool_calls = sum(len(m.get("tool_calls") or []) for m in assistants)
        generated_tokens = 0
        for message in assistants:
            usage = ((message.get("extra") or {}).get("response") or {}).get("usage") or {}
            generated_tokens += int(usage.get("completion_tokens") or 0)
        return model_calls, tool_calls, generated_tokens

    @staticmethod
    def _termination_from(native: dict[str, Any], returncode: int) -> tuple[TerminationReason, str]:
        """Map mini's own exit status onto the shared vocabulary.

        Returns the reason and a limitation string (empty when the mapping was
        unambiguous). An unknown status is reported as harness_error rather than
        guessed at: a mis-mapped termination would silently turn an infrastructure
        failure into a model result.
        """
        exit_status = str(((native.get("info") or {}).get("exit_status")) or "")
        mapped = _EXIT_STATUS_TO_TERMINATION.get(exit_status)
        if mapped is not None:
            return mapped, ""
        if not native:
            return "harness_error", "no trajectory written by mini-SWE-agent"
        if exit_status:
            return "harness_error", f"unrecognised mini-SWE-agent exit_status {exit_status!r}"
        if returncode == 0:
            return "success", ""
        return "harness_error", "no exit_status in trajectory"

    def _map_trajectory(
        self, task_id: str, native: dict[str, Any], reason: TerminationReason
    ) -> AgentTrajectory:
        steps: list[TrajectoryStep] = []
        for i, msg in enumerate(native.get("messages", [])):
            steps.append(
                TrajectoryStep(
                    turn=i,
                    timestamp=utc_now_iso(),
                    role="model"
                    if msg.get("role") == "assistant"
                    else str(msg.get("role", "system")),
                    content=str(msg.get("content", "")),
                )
            )
        return AgentTrajectory(
            task_id=task_id,
            harness_id=self.harness_id,
            steps=steps,
            termination_reason=reason,
            native_trajectory=native,
            unavailable_fields=["valid_call", "tool_name", "tool_arguments"],
        )

    def run(
        self,
        task: AgentTask,
        model_endpoint: EngineSection,
        budget: AgentBudget,
        sandbox: Sandbox,
        generation: GenerationSection | None = None,
    ) -> tuple[AgentRunResult, AgentTrajectory]:
        if not self._is_prepared():
            raise ExternalToolUnavailable(
                "mini-SWE-agent is not prepared. Run `qeval agent prepare --harness "
                "configs/harnesses/mini_swe_agent.yaml` and `cd infra/mini_swe_agent && "
                "uv sync --locked` first (spec section 2: never triggered implicitly)."
            )
        import os

        sandbox_root = Path(sandbox.root) if hasattr(sandbox, "root") else Path.cwd()
        sandbox_root.mkdir(parents=True, exist_ok=True)
        artifacts_dir = sandbox_root / ARTIFACTS_DIRNAME
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        config_dir = sandbox_root / "mswea-config"
        config_dir.mkdir(parents=True, exist_ok=True)
        overrides_path = self.write_overrides(config_dir, budget, generation)
        # Archive the overrides: they carry eval-affecting settings (step limit,
        # wall clock, reasoning budget), so they belong in the run directory
        # rather than only in a temp dir that is about to be deleted.
        shutil.copy2(overrides_path, artifacts_dir / overrides_path.name)
        cmd = self.launch_command(task, sandbox_root, overrides_path)
        env = {**os.environ, **self._model_env(model_endpoint, config_dir)}
        limitations = [
            "live mini-SWE-agent launch is not yet validated on a real install; "
            "trajectory mapping and token/tool counts are best-effort",
        ]
        start = time.perf_counter()
        # cwd MUST be the sandbox root. mini-SWE-agent is launched with --yolo,
        # meaning it executes shell commands without confirmation, and it works in
        # its process's working directory — it does not use the Sandbox read/write
        # API, so FilesystemSandbox's escape guards do not constrain it at all.
        # Without this the agent runs arbitrary bash in the repository checkout,
        # next to the git tree, the model weights and every run artifact.
        timed_out = False
        try:
            proc = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=budget.wall_time_seconds + _OUTER_TIMEOUT_GRACE_SECONDS,
                env=env,
                cwd=str(sandbox_root),
                check=False,
            )
            returncode, stdout, stderr = proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            # Previously this propagated and failed the entire run — one wedged
            # task would discard every other task's result. It is an outcome for
            # this task, not an error for the run.
            timed_out = True
            returncode = -1
            stdout, stderr = _as_text(exc.stdout), _as_text(exc.stderr)
            limitations.append(
                f"outer wall-clock backstop fired at "
                f"{budget.wall_time_seconds + _OUTER_TIMEOUT_GRACE_SECONDS:.0f}s "
                "(mini's own wall_time_limit_seconds did not stop it); "
                "trajectory may be absent or partial"
            )
        wall = time.perf_counter() - start

        traj_path = sandbox_root / "mini_swe_trajectory.json"
        native: dict[str, Any] = {}
        if traj_path.exists():
            with contextlib.suppress(json.JSONDecodeError):
                native = json.loads(traj_path.read_text())
            shutil.copy2(traj_path, artifacts_dir / traj_path.name)

        # Persist the subprocess output unconditionally. Without it a
        # harness_error is an opaque exit code: the first live launch failed in
        # 0.06s and the reason (an interactive setup wizard) was only recoverable
        # by re-running the command by hand outside the harness. Keeping it only
        # on failure was still too late — a successful run's output is what
        # tells us the budgets were honoured.
        (artifacts_dir / "mini_swe_stdout.log").write_text(stdout)
        (artifacts_dir / "mini_swe_stderr.log").write_text(stderr)

        if timed_out:
            termination: TerminationReason = "budget_exhausted"
        else:
            termination, mapping_note = self._termination_from(native, returncode)
            if mapping_note:
                limitations.append(mapping_note)
        if returncode != 0 and not timed_out:
            tail = (stderr or stdout).strip().splitlines()[-3:]
            limitations.append(
                f"mini-SWE-agent exited {returncode}: {' | '.join(tail) or 'no output'}"
            )

        model_calls, tool_calls, generated_tokens = self._derive_counters(native)
        if generated_tokens > budget.max_generated_tokens:
            # mini has no native token budget, so this is observed after the
            # fact rather than enforced. Recorded, not rewritten into the
            # termination: the run did end the way the trajectory says it did.
            limitations.append(
                f"generated {generated_tokens} tokens against a budget of "
                f"{budget.max_generated_tokens}; the harness cannot enforce this limit"
            )
        trajectory = self._map_trajectory(task.id, native, termination)
        result = AgentRunResult(
            task_id=task.id,
            harness_id=self.harness_id,
            # Scoring is the validator's job (qeval.agents.validation); this
            # harness reports what happened, not whether it was correct.
            validator_score=None,
            passed=None,
            model_calls=model_calls,
            tool_calls=tool_calls,
            generated_tokens=generated_tokens,
            wall_time_seconds=wall,
            termination_reason=termination,
            trajectory_path=str(traj_path),
            observability_limitations=limitations,
        )
        return result, trajectory


def _as_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode(errors="replace")
    return str(raw)
