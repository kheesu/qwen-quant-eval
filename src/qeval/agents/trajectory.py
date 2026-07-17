"""Agent trajectory records — the harness-agnostic view of what happened,
turn by turn, so trajectories can be compared across harnesses (spec section
1: "Agent trajectories can be compared across mini-SWE-agent, OpenCode,
Hermes, and Claude Code compatibility mode").
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from qeval.io import atomic_write_json


class TrajectoryStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turn: int
    timestamp: str
    role: str  # "model" | "tool" | "system"
    content: str
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    tool_result: str | None = None
    valid_call: bool | None = None


class AgentTrajectory(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    harness_id: str
    steps: list[TrajectoryStep] = Field(default_factory=list)
    termination_reason: str
    native_trajectory: dict[str, Any] | None = None
    unavailable_fields: list[str] = Field(default_factory=list)


def write_trajectory(path: Any, trajectory: AgentTrajectory) -> None:
    atomic_write_json(path, trajectory.model_dump())
