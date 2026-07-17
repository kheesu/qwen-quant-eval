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
from qeval.agents.trajectory import AgentTrajectory
from qeval.schemas import EngineSection


class AgentTask(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    prompt: str
    validator_command: list[str] | None = None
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
    validator_score: float | None
    passed: bool | None
    model_calls: int
    tool_calls: int
    generated_tokens: int
    wall_time_seconds: float
    termination_reason: str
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
    ) -> tuple[AgentRunResult, AgentTrajectory]: ...
