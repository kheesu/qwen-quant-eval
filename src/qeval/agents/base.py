"""Agent harness abstraction (evaluation suite spec section 18).

Every harness adapter — the reference tool loop, mini-SWE-agent, OpenCode,
Hermes, Claude Code compatibility mode — implements this same interface, so
comparing trajectories across harnesses never requires harness-specific code
outside ``qeval/agents/``.
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from qeval.agents.budgets import AgentBudget
from qeval.agents.sandbox import Sandbox
from qeval.agents.trajectory import AgentTrajectory, TerminationReason
from qeval.schemas import EngineSection, GenerationSection

__all__ = [
    "AgentHarnessAdapter",
    "AgentRunResult",
    "AgentTask",
    "HarnessInspection",
    "TerminationReason",
    "ValidationResult",
]


class AgentTask(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    prompt: str
    validator_command: list[str] | None = None
    # Repo-relative directory copied into the sandbox root before the agent
    # starts. A task's starting state is a real directory tree under
    # datasets/fixtures/ rather than inline strings so it stays reviewable in
    # git and runnable by hand.
    workspace_dir: str | None = None
    validator_timeout_seconds: float = 120.0
    # Paths restored from workspace_dir before validation runs. Without this an
    # agent can "pass" by editing the tests it was asked to satisfy.
    validator_protected_paths: list[str] = Field(default_factory=list)
    expected: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class HarnessInspection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    harness_id: str
    version_or_commit: str | None
    launch_command: list[str] | None = None
    unavailable_fields: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool
    detail: str = ""


class AgentRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    harness_id: str
    # None means "not scored", never "failed". When the task carries a
    # validator_command the validator's outcome replaces whatever the harness
    # itself concluded — the harness observes, the validator decides.
    validator_score: float | None
    passed: bool | None
    validator_exit_code: int | None = None
    model_calls: int
    tool_calls: int
    generated_tokens: int
    wall_time_seconds: float
    termination_reason: TerminationReason
    final_artifact_path: str | None = None
    trajectory_path: str
    observability_limitations: list[str] = Field(default_factory=list)


class AgentHarnessAdapter(Protocol):
    harness_id: str

    def inspect(self) -> HarnessInspection: ...

    def validate(self, task: AgentTask) -> ValidationResult: ...

    def run(
        self,
        task: AgentTask,
        model_endpoint: EngineSection,
        budget: AgentBudget,
        sandbox: Sandbox,
        generation: GenerationSection | None = None,
    ) -> tuple[AgentRunResult, AgentTrajectory]: ...
