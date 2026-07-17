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

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from qeval.agents.base import AgentRunResult, AgentTask, HarnessInspection, ValidationResult
from qeval.agents.budgets import AgentBudget
from qeval.agents.sandbox import Sandbox
from qeval.agents.trajectory import AgentTrajectory, TrajectoryStep
from qeval.external.base import ExternalToolUnavailable, load_external_source_manifest
from qeval.run import utc_now_iso
from qeval.schemas import EngineSection

MANIFEST_SOURCE_ID = "mini-swe-agent"
VENDOR_DIR = Path(".vendor/mini-swe-agent")
INFRA_DIR = Path("infra/mini_swe_agent")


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
    def launch_command(self, task: AgentTask, sandbox_root: Path) -> list[str]:
        """The exact command that would run mini-SWE-agent non-interactively in
        the prepared uv env. Returned (and logged) before it is executed so a
        run is reproducible. Exact flags must be re-confirmed against the pinned
        commit on the first validated run (see infra/mini_swe_agent/README.md)."""
        return [
            "uv",
            "run",
            "--project",
            str(self._infra_dir),
            "mini",
            "--yolo",  # non-interactive: execute without confirmation prompts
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

    def _model_env(self, model_endpoint: EngineSection) -> dict[str, str]:
        # mini-SWE-agent is LiteLLM-based; point it at the OpenAI-compatible
        # endpoint via the standard env vars.
        return {
            "OPENAI_API_BASE": model_endpoint.endpoint,
            "OPENAI_API_KEY": "sk-qeval-local",  # local endpoint, value unused
            "MSWEA_MODEL_NAME": f"openai/{model_endpoint.api_model}",
        }

    def _map_trajectory(self, task_id: str, native: dict[str, Any], reason: str) -> AgentTrajectory:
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
    ) -> tuple[AgentRunResult, AgentTrajectory]:
        if not self._is_prepared():
            raise ExternalToolUnavailable(
                "mini-SWE-agent is not prepared. Run `qeval agent prepare --harness "
                "configs/harnesses/mini_swe_agent.yaml` and `cd infra/mini_swe_agent && "
                "uv sync --locked` first (spec section 2: never triggered implicitly)."
            )
        import os

        sandbox_root = Path(sandbox.root) if hasattr(sandbox, "root") else Path.cwd()
        cmd = self.launch_command(task, sandbox_root)
        env = {**os.environ, **self._model_env(model_endpoint)}
        start = time.perf_counter()
        proc = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            timeout=budget.wall_time_seconds,
            env=env,
            check=False,
        )
        wall = time.perf_counter() - start
        traj_path = sandbox_root / "mini_swe_trajectory.json"
        native: dict[str, Any] = {}
        if traj_path.exists():
            native = json.loads(traj_path.read_text())
        termination = "completed" if proc.returncode == 0 else "harness_error"
        trajectory = self._map_trajectory(task.id, native, termination)
        result = AgentRunResult(
            task_id=task.id,
            harness_id=self.harness_id,
            validator_score=None,
            passed=None,
            model_calls=len(native.get("messages", [])),
            tool_calls=0,
            generated_tokens=0,
            wall_time_seconds=wall,
            termination_reason=termination,
            trajectory_path=str(traj_path),
            observability_limitations=[
                "live mini-SWE-agent launch is not yet validated on a real install; "
                "trajectory mapping and token/tool counts are best-effort",
            ],
        )
        return result, trajectory
