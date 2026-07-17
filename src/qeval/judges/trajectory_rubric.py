"""Agent-trajectory judging rubric (evaluation suite spec section 14.5).

Two distinct conditions are kept separate on purpose: a "blinded_process"
judge only sees the trajectory's actions/observations, never the objective
validator outcome; an "outcome_informed" judge also sees whether the task
ultimately passed. Mixing them silently would make it impossible to tell
whether the judge is evaluating the *process* or just rationalizing the
*result*.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class AgentTrajectoryVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    actions_follow_from_observations: bool
    tool_feedback_incorporated: bool
    earliest_consequential_error_step: int | None
    repeated_actions_justified: bool
    recognizes_completion: bool
    reasoning_matches_workspace_state: bool
    failure_attribution: Literal["model_induced", "harness_induced", "ambiguous", "no_failure"]
    confidence: float


def build_trajectory_judge_prompt(
    trajectory_text: str,
    condition: Literal["blinded_process", "outcome_informed"],
    validator_passed: bool | None = None,
) -> str:
    if condition == "outcome_informed" and validator_passed is None:
        raise ValueError("outcome_informed condition requires validator_passed")
    outcome_line = ""
    if condition == "outcome_informed":
        outcome_line = (
            f"\n\nThe task ultimately {'PASSED' if validator_passed else 'FAILED'} validation."
        )
    elif condition == "blinded_process":
        outcome_line = (
            "\n\nYou are NOT told whether the task ultimately passed — judge the process alone."
        )
    return (
        "Judge this agent trajectory. For each turn, consider whether the action follows "
        "from the prior observation, whether tool feedback was incorporated, whether any "
        "repeated action was justified, and whether the agent recognized task completion.\n\n"
        f"Trajectory:\n{trajectory_text}{outcome_line}\n\n"
        "Respond with JSON matching the AgentTrajectoryVerdict schema."
    )
