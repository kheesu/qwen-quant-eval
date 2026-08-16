"""Agent trajectory records — the harness-agnostic view of what happened,
turn by turn, so trajectories can be compared across harnesses (spec section
1: "Agent trajectories can be compared across mini-SWE-agent, OpenCode,
Hermes, and Claude Code compatibility mode").
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from qeval.io import atomic_write_json

# One vocabulary for every harness. Before this existed the reference loop said
# "success" and mini-SWE-agent said "completed" for the same outcome, so a
# cross-harness comparison had to special-case each adapter. Typing it also
# makes the distinction the agent ladder depends on — a task that ran out of
# budget vs one that reasoned wrongly — impossible to express as a free string.
# Lives here rather than in base.py because base.py imports this module.
TerminationReason = Literal[
    "success",
    "budget_exhausted",
    "engine_error",
    "repeated_invalid_calls",
    "max_turns_exhausted",
    "harness_error",
]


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
    termination_reason: TerminationReason
    native_trajectory: dict[str, Any] | None = None
    unavailable_fields: list[str] = Field(default_factory=list)


def write_trajectory(path: Any, trajectory: AgentTrajectory) -> None:
    atomic_write_json(path, trajectory.model_dump())
